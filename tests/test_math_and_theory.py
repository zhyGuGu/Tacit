"""Offline numerical & PyTorch regression tests for Tacit."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from tacit.config import load_config
from tacit.metrics import (
    equal_weight_macro_average,
    exact_match,
    max_over_ground_truths,
    normalize_answer,
    summarize_panel_scores,
    token_f1,
)
from tacit.prompts import (
    load_benchmark_registry,
    load_prompt_templates,
    render_query,
    truncate_middle_token_ids,
)
from tacit.stats import holm_bonferroni, paired_clustered_test

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import transformers

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class TestConfigsAndPrompts(unittest.TestCase):
    def test_yaml_configs_match_paper_table7(self) -> None:
        g2 = load_config(REPO_ROOT / "configs" / "gemma2_2b_r128.yaml")
        self.assertEqual((g2.host.num_layers, g2.host.hidden_size, g2.host.intermediate_size), (26, 2304, 9216))
        self.assertEqual((g2.compiler.rank, g2.compiler.inner_steps), (128, 4))
        self.assertEqual(g2.host.logit_soft_cap, 30.0)
        self.assertTrue(g2.host.has_post_ffn_norm)
        self.assertIsNone(g2.compiler.step_size_cap)
        self.assertAlmostEqual(g2.compiler.step_size_init, 5.0e-5)
        self.assertAlmostEqual(g2.training.lr_main, 6.0e-6)
        self.assertAlmostEqual(g2.training.lr_eta, 6.0e-6)
        self.assertAlmostEqual(g2.training.phase2_lr_phi, 1.5e-2)

        q128 = load_config(REPO_ROOT / "configs" / "qwen3_8b_r128.yaml")
        q256 = load_config(REPO_ROOT / "configs" / "qwen3_8b_r256.yaml")
        for cfg, expected_rank in ((q128, 128), (q256, 256)):
            self.assertEqual((cfg.host.num_layers, cfg.host.hidden_size, cfg.host.intermediate_size), (36, 4096, 12288))
            self.assertEqual(cfg.compiler.rank, expected_rank)
            self.assertIsNone(cfg.host.logit_soft_cap)
            self.assertFalse(cfg.host.has_post_ffn_norm)
            self.assertAlmostEqual(cfg.compiler.step_size_init, 5.0e-4)
            self.assertAlmostEqual(cfg.compiler.step_size_cap, 0.12)
            self.assertAlmostEqual(cfg.training.multi_role_loss_weight, 0.5)
            self.assertEqual(
                cfg.training.phase2_role_weights,
                {"fact": 0.50, "natural": 0.25, "multi": 0.15, "packed": 0.10},
            )

        self.assertEqual(26 * 2304 * 128 * 2, 15_335_424)
        self.assertEqual(36 * 4096 * 128 * 2, 37_748_736)
        self.assertEqual(36 * 4096 * 256 * 2, 75_497_472)

    def test_frozen_prompt_fixed_character_lengths_and_registry(self) -> None:
        tpl = load_prompt_templates()
        self.assertEqual(len(render_query("gemma2", "", mode="qa_compiled", templates=tpl)), 162)
        self.assertEqual(len(render_query("qwen3", "", mode="qa_compiled", templates=tpl)), 169)
        self.assertEqual(len(render_query("gemma2", "", mode="longbench_compiled", templates=tpl)), 124)

        reg = load_benchmark_registry()
        self.assertEqual(reg["panels"]["in_domain_val"]["partition"]["role"], "val")
        self.assertEqual(reg["panels"]["in_domain_test"]["partition"]["role"], "test")
        self.assertEqual(reg["panels"]["longbench"]["sources"]["hotpotqa"]["max_new_tokens"], 32)

    def test_middle_drop_truncation(self) -> None:
        ids = list(range(10000))
        truncated = truncate_middle_token_ids(ids, max_input_tokens=7936)
        self.assertEqual(len(truncated), 7936)
        self.assertEqual(truncated[:3968], list(range(3968)))
        self.assertEqual(truncated[3968:], list(range(10000 - 3968, 10000)))


class TestDataPipelineStrictness(unittest.TestCase):
    def test_disjoint_val_test_partition_multitag_and_strict_donors(self) -> None:
        from prepare_data import (
            _load_source_records,
            apply_subset_selection,
            build_donor_pairs,
            partition_disjoint_groups,
            screen_training_against_eval,
            validate_panel_records,
        )

        records = [
            {"doc": f"s:{i}", "source": "NQ", "groups": [f"g{i}"], "body": f"doc text {i}", "questions": [{"id": str(i), "q": "q?", "a": ["a"]}]}
            for i in range(6)
        ]
        val = partition_disjoint_groups(records, role="val", val_fraction=0.357, seed=20261201)
        test = partition_disjoint_groups(records, role="test", val_fraction=0.357, seed=20261201)
        val_docs = {r["doc"] for r in val}
        test_docs = {r["doc"] for r in test}
        self.assertTrue(val_docs and test_docs)
        self.assertTrue(val_docs.isdisjoint(test_docs))
        self.assertEqual(val_docs | test_docs, {r["doc"] for r in records})

        shared_secondary = [
            {"doc": f"m:{i}", "source": "NQ", "groups": [f"a{i}", "shared_all"], "body": f"b{i}", "questions": []}
            for i in range(6)
        ]
        with self.assertRaises(ValueError):
            partition_disjoint_groups(shared_secondary, role="val")

        two_comp = [
            {"doc": f"c:{i}", "source": "NQ", "groups": [f"a{i}", "comp0" if i < 3 else "comp1"], "body": f"b{i}", "questions": []}
            for i in range(6)
        ]
        v_tags = {g for r in partition_disjoint_groups(two_comp, role="val") for g in r["groups"]}
        t_tags = {g for r in partition_disjoint_groups(two_comp, role="test") for g in r["groups"]}
        self.assertTrue(v_tags.isdisjoint(t_tags))

        same_grp = [
            {"doc": "d0", "source": "toy", "groups": ["same"], "body": "a", "questions": []},
            {"doc": "d1", "source": "toy", "groups": ["same"], "body": "b", "questions": []},
        ]
        with self.assertRaises(ValueError):
            build_donor_pairs(same_grp, seed=1, drop_unpairable=False)
        self.assertEqual(build_donor_pairs(same_grp, seed=1, drop_unpairable=True), {})

        kept, removed = screen_training_against_eval(records, val)
        self.assertEqual(removed, len(val))
        self.assertEqual(len(kept), len(test))

        reg = load_benchmark_registry()
        with self.assertRaises(RuntimeError):
            validate_panel_records("in_domain_val", reg["panels"]["in_domain_val"], records[:2], {"s:0": "s:1", "s:1": "s:0"})

        import types

        def _mock_ds(name, cfg=None, *, split):
            if "natural_questions" in name:
                return [
                    {
                        "id": str(i),
                        "document": {"title": f"t{i}", "tokens": {"token": ["Filed", f"item{i}", "in", "2020"], "is_html": [False, False, False, False]}},
                        "question": {"text": f"Year {i}?"},
                        "annotations": {"short_answers": [{"text": ["2020"]}], "yes_no_answer": [-1]},
                    }
                    for i in range(4)
                ]
            if "FairytaleQA" in name:
                return [
                    {"story_name": f"st{i}", "story_section": f"Story body {i}.", "question": f"Q{i}?", "answer1": "fox", "answer2": ""}
                    for i in range(4)
                ]
            return []

        fake_mod = types.ModuleType("datasets")
        fake_mod.load_dataset = _mock_ds
        with patch.dict(sys.modules, {"datasets": fake_mod}):
            nq_recs = _load_source_records("Natural Questions", reg["panels"]["in_domain_val"]["sources"]["Natural Questions"])
            with patch("prepare_data._story_rows", return_value=_mock_ds("FairytaleQA", split="train")):
                ft_recs = _load_source_records("FairytaleQA", reg["panels"]["cross_domain"]["sources"]["FairytaleQA"])
        self.assertEqual(len(nq_recs), 4)
        self.assertEqual(len(ft_recs), 4)

        with tempfile.TemporaryDirectory() as tmp:
            cuad_path = Path(tmp) / "CUAD_v1.json"
            cuad_payload = {
                "data": [
                    {
                        "title": f"Contract_{i}",
                        "paragraphs": [
                            {
                                "context": f"Effective January 3, 2022 for Contract {i}. Room 99.",
                                "qas": [
                                    {"id": f"c{i}", "question": "When does this contract take effect?", "answers": [{"text": "January 3, 2022"}], "is_impossible": False},
                                    {"id": f"imp{i}", "question": "Impossible?", "answers": [], "is_impossible": True},
                                ],
                            }
                        ],
                    }
                    for i in range(3)
                ]
            }
            cuad_path.write_text(json.dumps(cuad_payload), encoding="utf-8")
            cuad_recs = _load_source_records("CUAD", reg["panels"]["cross_domain"]["sources"]["CUAD"], cuad_json_path=cuad_path)
            self.assertEqual(len(cuad_recs), 3)
            self.assertEqual(sum(len(r["questions"]) for r in cuad_recs), 3)

        lb_rows = [
            {"doc": f"n:{i}", "source": "narrativeqa", "groups": [f"g{i}"], "body": f"doc {i}", "questions": [{"id": f"q{i}", "q": "Q?", "a": ["x"], "row_index": i}]}
            for i in range(200)
        ]
        lb_sub = apply_subset_selection(lb_rows, "narrativeqa", reg["panels"]["longbench"]["sources"]["narrativeqa"], subset_mode="paper")
        self.assertEqual(sum(len(r["questions"]) for r in lb_sub), 84)

    def test_counterfactual_dates_leapday_years_and_integers(self) -> None:
        import datetime as dt
        from build_counterfactual import build_counterfactual_pairs, parse_calendar_dates

        rows = [
            {
                "doc": f"d{i}",
                "source": "CUAD" if i in (0, 3) else "NQ",
                "body": f"Filed on {gold} at Room 99.",
                "questions": [
                    {
                        "id": f"q{i}",
                        "q": "When does this contract take effect?" if i in (0, 3) else "When/what?",
                        "a": [gold],
                    }
                ],
            }
            for i, gold in enumerate(["January 3, 2022", "2022", "12", "February 29, 2020"])
        ]
        pairs = build_counterfactual_pairs(rows, seed=7)
        self.assertEqual([p["kind"] for p in pairs], ["date", "year", "integer", "date"])
        for p in pairs:
            self.assertEqual(len(p["edited_body"]), len(p["original_body"]))
            self.assertEqual(len(p["irrelevant_body"]), len(p["original_body"]))
            self.assertIn(p["edited_answer"], p["edited_body"])
            self.assertNotIn(p["original_answer"], p["edited_body"])
        leap_edited = pairs[3]["edited_answer"]
        parsed_leap = parse_calendar_dates(leap_edited)
        self.assertEqual(len(parsed_leap), 1)
        self.assertIsInstance(parsed_leap[0][0], dt.date)
        self.assertEqual(parsed_leap[0][0].year, 2020)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for tacit.host.chunk_document_ids")
    def test_packed_data_strict_bounds_and_role_mixture(self) -> None:
        from collections import Counter
        import random
        from build_packed_data import build_packed_records
        from train import index_records_by_role, sample_role_weighted_record

        short_docs = [
            {"doc": f"d{i}", "source": "toy", "groups": [f"g{i}"], "body": f"short word {i}", "questions": [{"id": str(i), "q": "q?", "a": ["a"]}]}
            for i in range(8)
        ]
        packed_short = build_packed_records(short_docs, min_blocks=4, max_blocks=8, pack_fraction=1.0, seed=7)[0]
        self.assertFalse(packed_short["packed"])
        self.assertEqual(packed_short["num_blocks"], 1)

        oversized = [
            {"doc": "s0", "source": "toy", "groups": ["gs0"], "body": "a b c", "questions": [{"id": "0", "q": "q?", "a": ["a"]}]},
            {"doc": "big", "source": "toy", "groups": ["gb"], "body": " ".join(["w"] * 9800), "questions": [{"id": "1", "q": "q?", "a": ["a"]}]},
        ]
        packed_over = build_packed_records(oversized, min_blocks=4, max_blocks=8, pack_fraction=1.0, seed=7)
        self.assertTrue(all(not r["packed"] for r in packed_over))

        long_docs = [
            {"doc": f"l{i}", "source": "toy", "groups": [f"lg{i}"], "body": " ".join([f"w{i}"] * 1024), "questions": [{"id": str(i), "q": "q?", "a": ["a"]}]}
            for i in range(8)
        ]
        packed_long = build_packed_records(long_docs, min_blocks=4, max_blocks=8, pack_fraction=1.0, seed=7)[0]
        self.assertTrue(packed_long["packed"])
        self.assertEqual(packed_long["role"], "packed")
        self.assertTrue(4 <= packed_long["num_blocks"] <= 8)

        role_docs = [
            {"doc": f"r:{role}", "role": role, "body": role, "questions": [{"q": "?", "a": ["x"]}]}
            for role in ("natural", "packed", "multi", "fact")
        ]
        by_role = index_records_by_role(role_docs)
        weights = {"natural": 0.50, "packed": 0.20, "multi": 0.15, "fact": 0.15}
        rng = random.Random(0)
        draws = Counter(sample_role_weighted_record(role_docs, by_role, weights, rng, strict_roles=True)["role"] for _ in range(4000))
        self.assertAlmostEqual(draws["natural"] / 4000, 0.50, delta=0.03)
        self.assertAlmostEqual(draws["packed"] / 4000, 0.20, delta=0.03)
        self.assertAlmostEqual(draws["multi"] / 4000, 0.15, delta=0.03)
        self.assertAlmostEqual(draws["fact"] / 4000, 0.15, delta=0.03)


class TestEvaluationProtocols(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required for evaluate module imports")
    def test_bounded_adapter_cache_longbench_protection_multidoc_and_cf_empty(self) -> None:
        import evaluate as ev
        from tacit.host import AdapterState

        class _State:
            pass

        class _Sim:
            def __init__(self) -> None:
                self.cfg = SimpleNamespace(family="gemma2")
                self.host = self
                self.device = "cpu"
                self.writer = SimpleNamespace(read_key=torch.ones(1))
                self.live = weakref.WeakSet()
                self.queries: list[tuple[int, int, str]] = []
                self.compiles = 0

            def compile_document(self, text: str):
                self.compiles += 1
                st = _State()
                self.live.add(st)
                return st

            def generate_greedy(self, prompt: str, max_new_tokens: int, adapter):
                self.queries.append((len(self.live), max_new_tokens, prompt))
                return "sample"

        sim = _Sim()
        records = [
            {"doc": str(i), "source": "CUAD", "body": f"doc {i}", "questions": [{"id": f"q{i}", "q": "Q?", "a": ["sample"]}]}
            for i in range(1212)
        ]
        donors = {str(i): str((i + 1) % len(records)) for i in range(len(records))}
        prot_pool = [{"id": f"p{i}", "source": "SQuAD", "q": f"Prot {i}?", "a": ["sample"]} for i in range(4)]
        res = ev.eval_single_document(
            sim,
            records,
            donors,
            panel="cross_domain",
            protection_probes=prot_pool,
            protection_probes_per_doc=2,
            max_live_adapters=2,
        )
        self.assertEqual(sim.queries[0][0], 1)
        self.assertLessEqual(max(q[0] for q in sim.queries), 2)
        self.assertEqual(res["protection_queries"], 1212 * 2)
        self.assertAlmostEqual(res["macro"]["protection"], 100.0)

        class _TensorSim(_Sim):
            def compile_document(self, text: str):
                self.compiles += 1
                return AdapterState(key_a=self.writer.read_key.detach(), content_b=torch.tensor([float(text)]))

        with tempfile.TemporaryDirectory() as tmp:
            tsim = _TensorSim()
            c1 = ev._BoundedAdapterCache(tsim, {"same": {"body": "1"}}, cache_dir=Path(tmp), cache_scope="s1")
            v1 = c1.get("same").content_b.item()
            c2 = ev._BoundedAdapterCache(tsim, {"same": {"body": "2"}}, cache_dir=Path(tmp), cache_scope="s1")
            v2 = c2.get("same").content_b.item()
            self.assertEqual((v1, v2, tsim.compiles), (1.0, 2.0, 2))

        sim_lb = _Sim()
        lb_recs = []
        lb_donors = {}
        for src in ("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa"):
            for k in (0, 1):
                lb_recs.append({"doc": f"{src}:{k}", "source": src, "body": f"{src} {k}", "questions": [{"id": f"{src}{k}", "q": "Q?", "a": ["sample"]}]})
            lb_donors[f"{src}:0"] = f"{src}:1"
            lb_donors[f"{src}:1"] = f"{src}:0"
        with self.assertRaisesRegex(ValueError, "Invalid target or donor"):
            ev.eval_single_document(sim_lb, [dict(r, body="identical") for r in lb_recs], lb_donors)
        ev.eval_single_document(sim_lb, lb_recs, lb_donors, panel="longbench", protection_probes=prot_pool)
        self.assertEqual({q[1] for q in sim_lb.queries}, {128, 64, 32})
        self.assertTrue(all("Answer the question briefly." in q[2] for q in sim_lb.queries))

        sim_md = _Sim()
        md_recs = [
            {"doc": f"s1_{i}", "source": "s1", "body": f"b{i}", "questions": [{"id": f"a{i}", "q": "Q?", "a": ["sample"]}]}
            for i in range(8)
        ] + [
            {"doc": f"s2_{i}", "source": "s2", "body": f"b{i}", "questions": [{"id": f"b{i}", "q": "Q?", "a": ["other"]}]}
            for i in range(4)
        ]
        with patch.object(ev, "compile_multi_document", return_value=None):
            md_res = ev.eval_multi_document(
                sim_md,
                md_recs,
                num_docs=2,
                protection_probes=prot_pool,
                protection_probes_per_doc=2,
            )
        self.assertAlmostEqual(md_res["macro"]["correct_f1"], 50.0)
        self.assertAlmostEqual(md_res["macro"]["protection"], 100.0)
        self.assertEqual(set(md_res["binding_by_slot"].keys()), {"1", "2"})

        with self.assertRaises(ValueError):
            with patch.object(ev, "compile_multi_document", return_value=None):
                ev.eval_multi_document(sim_md, md_recs[:10], num_docs=2)

        val_776 = (
            [{"doc": f"nq_{i:03d}", "source": "Natural Questions", "body": f"b{i}", "questions": [{"id": f"n{i}", "q": "Q?", "a": ["sample"]}]} for i in range(320)]
            + [{"doc": f"tq_{i:03d}", "source": "TriviaQA RC", "body": f"b{i}", "questions": [{"id": f"t{i}", "q": "Q?", "a": ["sample"]}]} for i in range(300)]
            + [{"doc": f"qr_{i:03d}", "source": "Quoref", "body": f"b{i}", "questions": [{"id": f"r{i}", "q": "Q?", "a": ["sample"]}]} for i in range(156)]
        )
        cohort_cfg = load_benchmark_registry()["multidoc_cohort"]
        with patch.object(ev, "compile_multi_document", return_value=None):
            c656 = ev.eval_multi_document(
                _Sim(),
                val_776,
                num_docs=8,
                source_doc_limits=cohort_cfg["source_doc_limits"],
                align_multiple=cohort_cfg["max_capacity"],
            )
        self.assertEqual(c656["documents"], 656)
        self.assertEqual(c656["per_source_documents"], {"Natural Questions": 288, "Quoref": 80, "TriviaQA RC": 288})

        empty_cf = ev.eval_counterfactual(_Sim(), [])
        self.assertEqual(empty_cf["n_pairs"], 0)
        self.assertIsNone(empty_cf["orig_f1"])
        self.assertIsNone(empty_cf["strict_double_pass_pct"])
        self.assertIsNone(empty_cf["conditional_switch_pct"])


class TestWhiteningPropositionsAndMath(unittest.TestCase):
    def test_proposition_h1_variational_optimality_and_h2_monotonicity(self) -> None:
        rng = np.random.default_rng(1234)
        d, r, n = 12, 8, 24
        eps = 1.0e-6

        a = rng.standard_normal((r, n)) * np.geomspace(10.0, 0.1, r)[:, None]
        g_hat_tok = rng.standard_normal((d, n))
        w = np.log1p(np.exp(3.0 * rng.standard_normal(n))) / 3.0

        c_mat = (a * w[None, :]) @ a.T
        g_raw = ((g_hat_tok * w[None, :]) @ a.T) / n
        c_tilde = (r / (np.trace(c_mat) + eps)) * c_mat

        s = math.sqrt(r / (np.trace(c_mat) + eps))
        x_mat = a * (s * np.sqrt(w))[None, :]
        e_mat = g_hat_tok * (np.sqrt(w) / (n * s))[None, :]
        np.testing.assert_allclose(x_mat @ x_mat.T, c_tilde, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(e_mat @ x_mat.T, g_raw, rtol=1e-12, atol=1e-12)

        gamma = 3.5
        g_w = (1.0 + gamma) * np.linalg.solve(np.eye(r) + gamma * c_tilde, g_raw.T).T
        grad_f = 2.0 * (g_w - g_raw) + 2.0 * gamma * (g_w @ x_mat - e_mat) @ x_mat.T
        np.testing.assert_allclose(grad_f, 0.0, atol=1e-11)

        obj = lambda g: float(np.sum((g - g_raw) ** 2) + gamma * np.sum((g @ x_mat - e_mat) ** 2))
        pert = g_w + 1e-3 * rng.standard_normal(g_w.shape)
        self.assertGreater(obj(pert), obj(g_w))

        k_mat = x_mat.T @ x_mat
        lam, v_mat = np.linalg.eigh(k_mat)
        lam = np.maximum(lam, 0.0)
        ev_sq = np.sum((e_mat @ v_mat) ** 2, axis=0)

        errors = []
        for gm in (0.0, 0.5, 1.5, 3.5, 6.0, 50.0):
            gw_gm = (1.0 + gm) * np.linalg.solve(np.eye(r) + gm * c_tilde, g_raw.T).T
            direct_err = float(np.sum((e_mat - gw_gm @ x_mat) ** 2))
            spec_err = float(np.sum(((1.0 - lam) / (1.0 + gm * lam)) ** 2 * ev_sq))
            np.testing.assert_allclose(direct_err, spec_err, rtol=1e-10, atol=1e-10)
            errors.append(direct_err)

        for e_prev, e_next in zip(errors, errors[1:]):
            self.assertLessEqual(e_next, e_prev + 1e-12)
        self.assertLess(errors[-1], errors[0])

    def test_rmsnorm_vjp_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.standard_normal(16)
        v = rng.standard_normal(16)
        w = rng.standard_normal(16)
        eps = 1.0e-6

        for unit_offset in (False, True):
            g = (1.0 + w) if unit_offset else w

            def fwd(vec: np.ndarray) -> np.ndarray:
                inv = 1.0 / math.sqrt(float(np.mean(vec * vec)) + eps)
                return vec * inv * g

            inv_rms = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
            v_scaled = v * g
            analytic = inv_rms * v_scaled - x * float(np.mean(x * v_scaled)) * (inv_rms ** 3)

            h = 1e-6
            numeric = np.zeros_like(x)
            for i in range(len(x)):
                xp = x.copy()
                xm = x.copy()
                xp[i] += h
                xm[i] -= h
                numeric[i] = (float(np.dot(v, fwd(xp))) - float(np.dot(v, fwd(xm)))) / (2.0 * h)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-6)

    def test_rms_damped_multidoc_norm_preservation(self) -> None:
        rng = np.random.default_rng(2026)
        alpha = 0.80
        beta = math.sqrt(1.0 - alpha * alpha)
        self.assertAlmostEqual(beta, 0.60, places=12)

        q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        delta = q[:, 0].copy()
        for j in range(1, 16):
            delta = alpha * delta + beta * q[:, j]
            self.assertAlmostEqual(float(np.linalg.norm(delta)), 1.0, places=10)


class TestMetricsAndStats(unittest.TestCase):
    def test_squad_f1_and_panel_summary(self) -> None:
        self.assertEqual(normalize_answer("The Lumen Bridge, 1932!"), "lumen bridge 1932")
        self.assertEqual(token_f1("1932", "1932"), 100.0)
        self.assertAlmostEqual(token_f1("Clara Okafor", "Clara"), 200.0 / 3.0, places=6)
        self.assertEqual(max_over_ground_truths("2840", ["2,840", "2840"]), 100.0)
        self.assertEqual(exact_match("The 1932", ["1932"]), 100.0)

        summary = summarize_panel_scores([80.0, 40.0], [20.0, 10.0], [12.0, 14.0])
        self.assertAlmostEqual(summary["correct_f1"], 60.0)
        self.assertAlmostEqual(summary["binding"], 45.0)
        self.assertAlmostEqual(summary["protection"], 13.0)

        macro = equal_weight_macro_average(
            [summary, {"correct_f1": 40.0, "mismatched_f1": 10.0, "binding": 30.0, "protection": None}]
        )
        self.assertAlmostEqual(macro["correct_f1"], 50.0)
        self.assertAlmostEqual(macro["protection"], 13.0)

    def test_clustered_bootstrap_and_holm(self) -> None:
        deltas = [5.0, 6.0, 4.0, 7.0, 5.5, 6.5, 4.5, 5.0]
        clusters = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
        res = paired_clustered_test(deltas, clusters=clusters, n_resamples=1000, seed=11)
        self.assertGreater(res["ci_low"], 0.0)
        self.assertEqual(holm_bonferroni([0.001, 0.04, 0.02]), [0.003, 0.04, 0.04])


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchModules(unittest.TestCase):
    def test_torch_whitening_and_adam_and_multidoc(self) -> None:
        from tacit.adam import closed_form_adam_step
        from tacit.multidoc import rms_damped_merge
        from tacit.rmsnorm import rmsnorm_forward, rmsnorm_vjp
        from tacit.whitening import damped_whiten

        torch.manual_seed(0)
        x = torch.randn(4, 16, requires_grad=True)
        w = torch.randn(16)
        v = torch.randn(4, 16)
        y = rmsnorm_forward(x, w, eps=1e-6, unit_offset=True)
        (auto_grad,) = torch.autograd.grad((y * v).sum(), x)
        closed_grad = rmsnorm_vjp(x.detach(), v, w, eps=1e-6, unit_offset=True)
        torch.testing.assert_close(closed_grad, auto_grad, rtol=1e-5, atol=1e-5)

        a = torch.randn(2, 16, 8)
        g = torch.randn(2, 12, 8)
        c = a.transpose(-1, -2) @ a
        gw = damped_whiten(g, c, torch.tensor([-1.0, 1.0]))
        self.assertTrue(torch.isfinite(gw).all())

        b0 = torch.zeros_like(gw)
        b1, m1, v1 = closed_form_adam_step(b0, b0, b0, gw, torch.tensor([1e-3, -1e-3]), step_index=1)
        self.assertTrue(torch.isfinite(b1).all())

        d1 = torch.ones(2, 4, 4)
        d2 = torch.ones(2, 4, 4) * 2.0
        merged = rms_damped_merge(rms_damped_merge(None, d1, alpha=0.8), d2, alpha=0.8)
        torch.testing.assert_close(merged, 0.8 * d1 + 0.6 * d2)

    def test_export_config_roundtrip_and_mismatch(self) -> None:
        from tacit.config import CompilerConfig, HostConfig
        from tacit.writer import TacitWriter

        host = HostConfig("toy", "qwen3", 2, 16, 32)
        cfg = CompilerConfig(rank=4, inner_steps=2, token_weight_hidden=8)
        writer = TacitWriter(host, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            writer.save_pretrained(tmp)
            parsed = load_config(Path(tmp) / "tacit_config.json")
            self.assertEqual((parsed.host, parsed.compiler), (host, cfg))
            TacitWriter.from_pretrained(tmp, parsed.host, parsed.compiler)
            wrong = replace(cfg, token_weight_softplus_beta=1.0)
            with self.assertRaisesRegex(ValueError, "configuration"):
                TacitWriter.from_pretrained(tmp, host, wrong)

    def test_nonfinite_writer_checkpoint_rejected(self) -> None:
        from tacit.config import CompilerConfig, HostConfig
        from tacit.writer import TacitWriter

        host = HostConfig("toy", "qwen3", 2, 16, 32)
        cfg = CompilerConfig(rank=4, inner_steps=2, token_weight_hidden=8)
        writer = TacitWriter(host, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            with torch.no_grad():
                writer.step_sizes[0, 0] = float("nan")
            writer.save_pretrained(tmp)
            with self.assertRaisesRegex(ValueError, "step_sizes"):
                TacitWriter.from_pretrained(tmp, host, cfg)

    def test_writer_safetensors_save_and_load_pretrained(self) -> None:
        from tacit.config import CompilerConfig, HostConfig
        from tacit.writer import TacitWriter

        hcfg = HostConfig(model_name_or_path="toy", family="gemma2", num_layers=2, hidden_size=16, intermediate_size=32, dtype="float32")
        ccfg = CompilerConfig(rank=4, inner_steps=2, token_weight_hidden=8)
        w1 = TacitWriter(hcfg, ccfg, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            weight_file = w1.save_pretrained(tmp, dtype=torch.float32)
            self.assertTrue(weight_file.is_file())
            self.assertTrue((Path(tmp) / "tacit_config.json").is_file())
            w2 = TacitWriter.from_pretrained(tmp, hcfg, ccfg, device="cpu")
            for k, v in w1.state_dict().items():
                torch.testing.assert_close(w2.state_dict()[k], v)

    def test_step_size_cap_folding_and_legacy_config_compat(self) -> None:
        from tacit.config import CompilerConfig, HostConfig
        from tacit.writer import TacitWriter

        hcfg = HostConfig("toy", "qwen3", 2, 16, 32, dtype="float32")
        ccfg = CompilerConfig(
            rank=4,
            inner_steps=2,
            token_weight_hidden=8,
            step_size_init=5.0e-4,
            step_size_cap=0.12,
        )
        writer = TacitWriter(hcfg, ccfg, seed=5)
        self.assertFalse(writer.step_sizes_folded)
        torch.testing.assert_close(
            writer.effective_step_sizes(),
            torch.full((2, 2), 5.0e-4),
            rtol=1e-6,
            atol=1e-7,
        )
        with torch.no_grad():
            writer.step_sizes.fill_(0.24)
        expected_eff = 0.12 * math.tanh(0.24 / 0.12)
        torch.testing.assert_close(
            writer.effective_step_sizes(),
            torch.full((2, 2), expected_eff),
            rtol=1e-6,
            atol=1e-7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            writer.save_pretrained(tmp, dtype=torch.float32)
            reloaded = TacitWriter.from_pretrained(tmp, hcfg, ccfg, device="cpu")
            self.assertTrue(reloaded.step_sizes_folded)
            torch.testing.assert_close(
                reloaded.effective_step_sizes(),
                torch.full((2, 2), expected_eff),
                rtol=1e-6,
                atol=1e-7,
            )
            # Legacy published HF sidecars omit step_size_cap and carry step_size_init=5e-5.
            sidecar = Path(tmp) / "tacit_config.json"
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            meta["compiler"].pop("step_size_cap", None)
            meta["compiler"]["step_size_init"] = 5.0e-5
            sidecar.write_text(json.dumps(meta), encoding="utf-8")
            legacy = TacitWriter.from_pretrained(tmp, hcfg, ccfg, device="cpu")
            self.assertTrue(legacy.step_sizes_folded)
            torch.testing.assert_close(
                legacy.effective_step_sizes(),
                torch.full((2, 2), expected_eff),
                rtol=1e-6,
                atol=1e-7,
            )

    def test_outer_stabilization_relative_and_group_clipping(self) -> None:
        from tacit.config import CompilerConfig, HostConfig
        from tacit.stabilization import PerLayerRelativeGradClipper, clip_writer_gradient_groups
        from tacit.writer import TacitWriter

        hcfg = HostConfig("toy", "qwen3", 4, 8, 16, dtype="float32")
        ccfg = CompilerConfig(rank=4, inner_steps=2, token_weight_hidden=8)
        writer = TacitWriter(hcfg, ccfg, seed=3)

        clipper = PerLayerRelativeGradClipper(multiplier=10.0, window=2)
        for _ in range(2):
            writer.keys_a.grad = torch.ones_like(writer.keys_a)
            writer.init_content_b0.grad = torch.ones_like(writer.init_content_b0)
            writer.step_sizes.grad = torch.ones_like(writer.step_sizes)
            clipper.apply(writer)

        writer.keys_a.grad = torch.ones_like(writer.keys_a)
        writer.keys_a.grad[0, 2].mul_(50.0)
        writer.init_content_b0.grad = torch.ones_like(writer.init_content_b0)
        writer.step_sizes.grad = torch.ones_like(writer.step_sizes)
        stats = clipper.apply(writer)
        self.assertEqual(stats["clipped_slices"], 1)
        base_norm = float(torch.linalg.vector_norm(torch.ones_like(writer.keys_a[0, 0])).item())
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(writer.keys_a.grad[0, 2]).item()),
            10.0 * base_norm,
            places=4,
        )

        # Verify state_dict roundtrip and 5-group 1/sqrt(5) clipping.
        saved_state = clipper.state_dict()
        restored = PerLayerRelativeGradClipper(multiplier=10.0, window=2)
        restored.load_state_dict(saved_state)
        self.assertEqual(restored.state_dict()["history"], saved_state["history"])

        writer.whitening_phi.grad = torch.full_like(writer.whitening_phi, 10.0)
        for p in writer.token_weight_mlp.parameters():
            p.grad = torch.full_like(p, 10.0)
        clip_writer_gradient_groups(writer, total_max_norm=1.0)
        limit = 1.0 / math.sqrt(5.0)
        for p in (writer.keys_a, writer.init_content_b0, writer.step_sizes, writer.whitening_phi):
            self.assertLessEqual(float(torch.linalg.vector_norm(p.grad).item()), limit + 1e-5)
        tw_norm = math.sqrt(sum(float(p.grad.square().sum().item()) for p in writer.token_weight_mlp.parameters()))
        self.assertLessEqual(tw_norm, limit + 1e-5)

    @unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed in this environment")
    def test_one_step_training_gemma2_and_qwen3(self) -> None:
        from transformers import Gemma2Config, Gemma2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
        import train

        class _ToyTokenizer:
            bos_token_id = 2
            eos_token_id = 1

            def encode(self, text: str, **kwargs):
                return [2, 4, 6, 8, 10, 12, 14]

            def __call__(self, text: str, **kwargs):
                return {"input_ids": torch.tensor([self.encode(text)], dtype=torch.long)}

        for cfg_name, model_cls, cfg_cls in (
            ("gemma2_2b_r128", Gemma2ForCausalLM, Gemma2Config),
            ("qwen3_8b_r256", Qwen3ForCausalLM, Qwen3Config),
        ):
            torch.manual_seed(123)
            cfg = load_config(REPO_ROOT / "configs" / f"{cfg_name}.yaml")
            tiny_cfg = replace(
                cfg,
                host=replace(cfg.host, num_layers=2, hidden_size=16, intermediate_size=32, dtype="float32"),
                compiler=replace(cfg.compiler, rank=4, token_weight_hidden=8, block_size=16, block_stride=15, logit_window_size=8),
                training=replace(cfg.training, max_teacher_tokens=2),
            )
            model = model_cls(
                cfg_cls(
                    vocab_size=48,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    max_position_embeddings=256,
                    attn_implementation="eager",
                    use_cache=False,
                )
            )
            tok = _ToyTokenizer()
            with tempfile.TemporaryDirectory() as tmp:
                prot_path = Path(tmp) / "prot.jsonl"
                prot_path.write_text(json.dumps({"id": "p1", "q": "Closed-book?", "a": ["ok"]}) + "\n", encoding="utf-8")
                argv = [
                    "train.py",
                    "--config",
                    "mock",
                    "--train-data",
                    str(REPO_ROOT / "data" / "toy_documents.jsonl"),
                    "--protection-data",
                    str(prot_path),
                    "--device",
                    "cpu",
                    "--output-dir",
                    tmp,
                    "--max-steps",
                    "1",
                    "--grad-accum-docs",
                    "1",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(train, "load_config", return_value=tiny_cfg),
                    patch.object(train.AutoTokenizer, "from_pretrained", return_value=tok),
                    patch.object(train.AutoModelForCausalLM, "from_pretrained", return_value=model),
                ):
                    train.main()
                ckpt = torch.load(Path(tmp) / "tacit_writer_step_00001.pt", map_location="cpu", weights_only=True)
                self.assertEqual(ckpt["step"], 1)
                self.assertFalse(ckpt["step_sizes_folded"])
                self.assertIn("relative_clip_history", ckpt)
                exp_avgs = [v["exp_avg"] for v in ckpt["optimizer_state_dict"]["state"].values()]
                self.assertEqual(len(exp_avgs), 8)
                self.assertTrue(all(torch.isfinite(t).all() for t in exp_avgs))
                self.assertTrue(all(t.abs().max() > 0 for t in exp_avgs))

    @unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed in this environment")
    def test_block_checkpointing_matches_uncheckpointed_gradients(self) -> None:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from tacit.compiler import TacitCompiler
        from tacit.config import CompilerConfig, HostConfig
        from tacit.host import FrozenHost
        from tacit.writer import TacitWriter

        torch.manual_seed(7)
        hcfg = HostConfig("toy", "qwen3", 2, 16, 32, prepend_bos=False, dtype="float32")
        ccfg = CompilerConfig(
            rank=4,
            inner_steps=4,
            block_size=6,
            block_stride=5,
            logit_window_size=4,
            step_size_init=5.0e-4,
            step_size_cap=0.12,
            token_weight_hidden=8,
        )
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=64,
                attn_implementation="eager",
                use_cache=False,
            )
        )
        blocks = [[3, 5, 7, 9, 11, 13], [13, 15, 17, 19, 21, 23]]
        grads_by_mode = {}
        outputs_by_mode = {}
        for ckpt in (False, True):
            host = FrozenHost(model, None, hcfg)
            writer = TacitWriter(hcfg, ccfg, seed=19)
            compiler = TacitCompiler(host, writer)
            try:
                adapter = compiler.compile_for_meta_training(
                    blocks,
                    truncated_full_steps=2,
                    checkpoint_blocks=ckpt,
                    b_step_grad_cap=1.0,
                )
                loss = adapter.content_b.square().sum()
                loss.backward()
                outputs_by_mode[ckpt] = adapter.content_b.detach().clone()
                grads_by_mode[ckpt] = {
                    name: p.grad.detach().clone()
                    for name, p in writer.named_parameters()
                    if p.grad is not None
                }
            finally:
                host.close()
        torch.testing.assert_close(outputs_by_mode[True], outputs_by_mode[False], rtol=1e-5, atol=1e-6)
        self.assertEqual(set(grads_by_mode[True]), set(grads_by_mode[False]))
        for name in grads_by_mode[False]:
            torch.testing.assert_close(grads_by_mode[True][name], grads_by_mode[False][name], rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
