"""Offline tests for selection, scoring and evidence controls."""

from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile
import unittest
from unittest.mock import patch

from scripts import build_counterfactual as cf
from scripts import prepare_data as prep
from tacit.cohorts import validate_panel_records

if find_spec("torch") and find_spec("transformers"):
    from scripts import evaluate as ev
else:
    ev = None


def row(i, n=1):
    return {
        "doc": str(i), "source": "s", "groups": [f"g{i}"], "body": f"body {i}",
        "questions": [
            {"id": f"{i}.{j}", "q": "Which?", "a": ["yes" if i == 0 else "no"], "row_index": 10*i+j}
            for j in range(n)
        ],
    }


class Host:
    cfg = SimpleNamespace(family="gemma2")

    def __init__(self):
        self.host = self

    def generate_greedy(self, *args, **kwargs):
        return "yes"

    def compile_document(self, body):
        return body


class TestProtocol(unittest.TestCase):
    def test_qa_word_boundaries(self):
        from tacit.metrics import qa_word_f1, max_over_ground_truths
        self.assertEqual(qa_word_f1("New-York", ["New York"]), 100)
        self.assertEqual(qa_word_f1("The New—York", ["New York"]), 100)
        self.assertEqual(qa_word_f1("New" + chr(0x200B) + "ton", ["Newton"]), 100)
        self.assertEqual(qa_word_f1("", ["", "the"]), 0)
        self.assertEqual(qa_word_f1("2,840", ["2840"]), 0)
        self.assertEqual(max_over_ground_truths("2,840", ["2840"]), 100)

    def test_qa_prompt_boundaries(self):
        from tacit.prompts import render_val_query as render
        for family in ("gemma2", "qwen3"):
            self.assertEqual(render(family, "Who? "), render(family, "Who?"))
            same = render(family, "Who? ", mode="protection") == render(family, "Who?", mode="protection")
            self.assertEqual(same, family == "gemma2")

    def test_pinned_rows_are_not_resampled(self):
        cfg = {"panels": {"v": {"sources": {"s": {}}, "partition": {"role": "val"}}}}
        data = [row(i) for i in range(8)]
        manifest = {"v": {"s": {"row_indices": [30, 10, 20, 0]}}}
        with patch.object(prep, "_load_source_records", return_value=data):
            selected = prep.load_public_panel("v", cfg, manifest=manifest)
            self.assertEqual([r["doc"] for r in selected], ["3", "1", "2", "0"])
            for bad in ([0, 999], [0, 0], [], [False]):
                manifest["v"]["s"]["row_indices"] = bad
                with self.assertRaises(ValueError):
                    prep.load_public_panel("v", cfg, manifest=manifest)

    def test_removed_bridge_does_not_create_a_donor(self):
        rows = [row(i) for i in range(4)]
        rows[1]["groups"] = ["g0", "g2"]
        cfg = {"panels": {"v": {"sources": {"s": {}}}}}
        with patch.object(prep, "_load_source_records", return_value=rows):
            data = prep.load_public_panel("v", cfg, manifest={"v": {"s": {"row_indices": [0, 20, 30]}}})
        donors = prep.build_donor_pairs(data)
        self.assertEqual((donors["0"], donors["2"]), ("3", "3"))
        donors["0"] = "2"
        with self.assertRaises(RuntimeError):
            validate_panel_records("v", cfg["panels"]["v"], data, donors)
        if ev is not None:
            with self.assertRaisesRegex(ValueError, "Invalid target or donor"):
                ev.eval_single_document(Host(), data, donors)

    def test_nq_token_span_and_cuad_core(self):
        tokens = [{"token": t, "is_html": t.startswith("<")} for t in ("<p>", "June", "2020")]
        example = {"document": {"tokens": tokens}, "question": {"text": "When?"},
                   "annotations": [{"short_answers": [{"start_token": 1, "end_token": 3}]}]}
        self.assertEqual(prep._extract_nq_fields(example, 0)[3], ["June 2020"])
        qas = [{"question": f'Highlight parts related to "{topic}" for review.',
                "answers": [{"text": "June 2020"}]} for topic in ("Effective Date", "Other")]
        data = {"data": [{"paragraphs": [{"context": "June 2020", "qas": qas}]}]}
        rows = list(prep._iter_cuad_squad_rows(data))
        self.assertEqual([r[2] for r in rows], ["When does this contract take effect?"])

    @unittest.skipIf(ev is None, "Evaluation requires torch and transformers")
    def test_qa_weight_and_protection_units(self):
        data = [row(0, 3), row(1)]
        probes = [{"q": str(i), "a": ["yes"]} for i in range(32)]
        for panel, expected in (("in_domain_val", 64), ("longbench", 0), ("cross_domain", 8)):
            result = ev.eval_single_document(Host(), data, {"0": "1", "1": "0"},
                                             panel=panel, protection_probes=probes)
            self.assertEqual(result["macro"]["correct_f1"], 75.)
            self.assertEqual(result["protection_queries"], expected)
        opt_in = ev.eval_single_document(Host(), data, {"0": "1", "1": "0"}, panel="longbench",
                                         protection_probes=probes, protection_probes_per_doc=32)
        self.assertEqual(opt_in["protection_queries"], 128)

    @unittest.skipIf(ev is None, "Evaluation requires torch and transformers")
    def test_panel_scoring_rules_match_protocol(self):
        class _HyphenHost(Host):
            def generate_greedy(self, *args, **kwargs):
                return "New-York"

        data = [
            {"doc": "0", "source": "s", "groups": ["g0"], "body": "b0",
             "questions": [{"id": "0.0", "q": "Where? ", "a": ["New York"]}]},
            {"doc": "1", "source": "s", "groups": ["g1"], "body": "b1",
             "questions": [{"id": "1.0", "q": "Where? ", "a": ["Other"]}]},
        ]
        for panel in ("in_domain_val", "in_domain_test", "cross_domain"):
            res = ev.eval_single_document(_HyphenHost(), data, {"0": "1", "1": "0"}, panel=panel)
            self.assertEqual(res["macro"]["correct_f1"], 50.0)
        lb = ev.eval_single_document(_HyphenHost(), data, {"0": "1", "1": "0"}, panel="longbench")
        self.assertEqual(lb["macro"]["correct_f1"], 0.0)

    @unittest.skipIf(ev is None, "Evaluation requires torch and transformers")
    def test_multi_probes_count_documents(self):
        data = [row(i) for i in range(8)]
        probes = [{"q": str(i), "a": ["yes"]} for i in range(32)]
        with patch.object(ev, "compile_multi_document", return_value=None):
            result = ev.eval_multi_document(Host(), data, num_docs=4, protection_probes=probes)
            self.assertEqual(result["protection_queries"], 256)
            with self.assertRaises(ValueError):
                ev.eval_multi_document(Host(), data, num_docs=4, source_question_limits={"s": 9})

    @unittest.skipIf(ev is None, "Evaluation requires torch and transformers")
    def test_irrelevant_miss_is_not_a_switch(self):
        pairs = [dict(question="When?", original_body="one", edited_body="two", irrelevant_body="three",
                      original_answer="April 1", edited_answer="April 2")]
        with patch.object(Host, "generate_greedy", side_effect=["April 1", "April 2", "March 3"]):
            result = ev.eval_counterfactual(Host(), pairs)
        self.assertEqual(result["conditional_irrel_false_switch_count"], 0)
        self.assertEqual(result["conditional_control_miss_count"], 1)
        self.assertEqual(result["strict_double_pass_count"], 1)

    def test_visibility_and_token_lengths(self):
        tok = SimpleNamespace(encode=lambda text, **kw: list(text), decode=lambda ids, **kw: "".join(ids))
        check = lambda x: cf.visible_edits(tok, "gemma2", "When?", x)
        self.assertTrue(check(["11", "12", "13"]))
        self.assertFalse(check(["11", "122", "13"]))
        self.assertFalse(check([d * 8000 for d in "123"]))
        self.assertFalse(check(["11", "11", "13"]))
        tok.decode = lambda ids, **kw: "truncated"
        self.assertFalse(check(["11", "12", "13"]))

    def test_file_based_benchmarks(self):
        panels = prep.load_benchmark_registry()["panels"]
        with TemporaryDirectory() as tmp, patch.object(prep, "_snapshot", return_value=Path(tmp)):
            root = Path(tmp)
            with zipfile.ZipFile(root / "data.zip", "w") as z:
                z.writestr("data/qasper.jsonl", json.dumps(dict(context="Paper", input="Q?", answers=["A"])))
                z.writestr("data/other.jsonl", "invalid")
            spec = panels["longbench"]["sources"]["qasper"]
            self.assertEqual(prep._load_source_records("qasper", spec)[0]["body"], "Paper")
            with self.assertRaisesRegex(ValueError, "member"):
                list(prep._public_rows({**spec, "hf_config": "missing"}))
            for n in ("train", "valid", "test"):
                (root / (n + ".csv")).write_text(
                    "story_name,story_section,question,answer1,answer2,local-or-sum\n"
                    f"{n},body {n},Why?,yes,,local\n{n},never,Who?,no,,summary\n"
                )
            ft = panels["cross_domain"]["sources"]["FairytaleQA"]
            self.assertEqual(len(prep._load_source_records("FairytaleQA", ft)), 3)
            (root / "CUAD_v1").mkdir()
            qa = dict(question="Which?", answers=[dict(text="June")])
            payload = dict(data=[dict(title="contract", paragraphs=[dict(context="June", qas=[qa])])])
            (root / "CUAD_v1/CUAD_v1.json").write_text(json.dumps(payload))
            item = prep._load_source_records("CUAD", panels["cross_domain"]["sources"]["CUAD"])
            self.assertEqual(item[0]["questions"][0]["a"], ["June"])

    @unittest.skipUnless(find_spec("pyarrow"), "Parquet test requires pyarrow")
    def test_quoref_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as tmp, patch.object(prep, "_snapshot", return_value=Path(tmp)):
            folder = Path(tmp) / "default/train"
            folder.mkdir(parents=True)
            data = [dict(id="q", title="toy", context="Sky", question="What?", answers=[dict(text="Sky")])]
            pq.write_table(pa.Table.from_pylist(data), folder / "0000.parquet")
            spec = prep.load_benchmark_registry()["training"]["sources"]["Quoref"]
            records = prep._load_source_records("Quoref", spec)
            self.assertEqual(records[0]["questions"][0]["a"], ["Sky"])

    def test_partial_panel_screening_and_atomic_output(self):
        reg = {"panels": {k: {"sources": {"s": {}}} for k in ("longbench", "cross_domain")},
               **{k: {"sources": {"s": {}}} for k in ("training", "protection_train", "protection_eval")}}
        hidden = " ".join(str(i) for i in range(13))
        panels = {"longbench": [row(0), row(1)],
                  "cross_domain": [dict(row(2), body=hidden + " tail"), row(3)]}
        def probes(_registry, pool_key):
            docs = [row(4)] if pool_key == "protection_eval" else [row(8), row(3)]
            return ([dict(source="s", passage_norm=d["body"], q=d["doc"], a=["yes"])
                     for d in docs], docs)
        training = [row(4), dict(row(5), body="prefix " + hidden), row(6)]
        with TemporaryDirectory() as tmp, patch.object(prep, "load_benchmark_registry", return_value=reg), \
                patch.object(prep, "load_public_panel", side_effect=lambda key, *a, **k: panels[key]), \
                patch.object(prep, "load_protection_probes", side_effect=probes), \
                patch.object(prep, "load_training_pool", return_value=training):
            dst = Path(tmp) / "out"
            cmd = ["prepare", "--panels", "longbench", "--include-train", "--output-dir", str(dst)]
            with patch.object(sys, "argv", cmd):
                prep.main()
                self.assertFalse((dst / "cross_domain.jsonl").exists())
                self.assertFalse((dst / "protection_eval.jsonl").exists())
                self.assertEqual(json.loads((dst / "train_unpacked.jsonl").read_text())["doc"], "6")
                with self.assertRaises(FileExistsError):
                    prep.main()
            dest = Path(tmp) / "both"
            with patch.object(sys, "argv", cmd[:-1] + [str(dest), "--include-protection"]):
                reg["protection_train"]["sources"]["missing"] = {}
                with self.assertRaisesRegex(RuntimeError, "Protection source empty"):
                    prep.main()
                self.assertFalse(dest.exists())
                del reg["protection_train"]["sources"]["missing"]
                dest.mkdir()
                prep.main()
                self.assertEqual(json.loads((dest / "protection_train.jsonl").read_text())["q"], "8")
                self.assertTrue(json.loads((dest / "screening.json").read_text())["excluded_protection_eval"])

    @unittest.skipIf(ev is None, "Evaluation requires torch and transformers")
    def test_strict_cohort_fails_before_model_loading(self):
        with TemporaryDirectory() as tmp, patch.object(ev.AutoTokenizer, "from_pretrained") as loader:
            data = Path(tmp) / "rows"
            data.write_text(json.dumps(row(0)) + "\n")
            cmd = ["evaluate", "--mode", "multidoc", "--config", "missing", "--writer-checkpoint", "missing",
                   "--paper-cohort", "--data", str(data)]
            with patch.object(sys, "argv", cmd), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                ev.main()
            self.assertIn("--cohort-manifest", errors.getvalue())
            data.write_text("null")
            with patch.object(sys, "argv", cmd + ["--cohort-manifest", str(data)]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                ev.main()
            loader.assert_not_called()

    @unittest.skipIf(ev is None, "Benchmark requires torch and transformers")
    def test_benchmark_retokenization(self):
        from scripts.benchmark_cost import make_synthetic_document
        tok = SimpleNamespace(encode=lambda text, **kw: list(text), decode=lambda ids, **kw: "".join(ids))
        self.assertEqual(len(make_synthetic_document(tok, 512)), 512)
        tok.decode = lambda ids, **kw: "short"
        with self.assertRaisesRegex(ValueError, "re-tokenization"):
            make_synthetic_document(tok, 512)

    @unittest.skipIf(ev is None, "Hook test requires torch")
    def test_write_precision_and_read_isolation(self):
        import torch
        from torch import nn
        from tacit.config import HostConfig
        from tacit.host import AdapterState, FrozenHost

        model = nn.Module()
        model.model = nn.Module()
        model.model.norm = nn.Identity()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.down_proj = nn.Linear(16, 8, bias=False, dtype=torch.bfloat16)
        model.model.layers = nn.ModuleList([layer])
        x = torch.linspace(-1, 1, 32).reshape(2, 16).bfloat16()
        a = torch.linspace(-0.9, 0.9, 64).reshape(4, 16)
        b = torch.linspace(0.2, 0.7, 32).reshape(8, 4)
        proj = layer.mlp.down_proj
        base = proj(x).float()
        for family, dtype in (("gemma2", torch.float32), ("qwen3", torch.bfloat16)):
            host = FrozenHost(model, None, HostConfig("toy", family, 1, 8, 16))
            self.addCleanup(host.close)
            with host.mount(AdapterState(a[None], b[None])):
                with host.capture() as saved:
                    actual = proj(x)
                addr = nn.functional.linear(x.to(dtype), a.to(dtype))
                self.assertEqual(saved["addresses"][0].dtype, dtype)
                self.assertTrue(torch.equal(actual, (base + nn.functional.linear(addr, b.to(dtype))).bfloat16()))
                read = nn.functional.linear(nn.functional.linear(x.float(), a), b)
                self.assertTrue(torch.equal(proj(x), (base + read).bfloat16()))
            host.close()

    @unittest.skipIf(ev is None, "Monitoring requires the benchmark dependencies")
    def test_memory_monitor_rejects_mismatch_and_invalid_samples(self):
        from scripts import benchmark_cost as cost
        from unittest.mock import Mock
        driver = Mock()
        driver.nvmlDeviceGetUUID.return_value = b"GPU-wrong"
        with patch.dict(sys.modules, {"pynvml": driver}), patch.object(
                cost.torch.cuda, "get_device_properties", return_value=SimpleNamespace(uuid=b"GPU-right")):
            self.assertEqual(cost.resolve_nvml_handle(), (None, None))
            driver.nvmlDeviceGetUUID.return_value = b"GPU-right"
            driver.nvmlDeviceGetMemoryInfo.side_effect = [
                SimpleNamespace(used=2**30, total=2**31), SimpleNamespace(used=0, total=2**31)]
            mon = cost._NVMLPeakMonitor()
            mon._sample()
            self.assertEqual(mon.peak_gib, 1)
            mon._sample()
            self.assertIsNone(mon.peak_gib)
            mon.__exit__()

    @unittest.skipIf(ev is None, "Writer requires torch")
    def test_local_and_snapshot_contract(self):
        from tacit.config import CompilerConfig, HostConfig
        from tacit.writer import TacitWriter

        writer = TacitWriter(HostConfig("toy", "qwen3", 2, 16, 32),
                             CompilerConfig(rank=4, inner_steps=2, token_weight_hidden=8))
        with TemporaryDirectory() as tmp, patch("huggingface_hub.snapshot_download", return_value=tmp) as hub:
            with self.assertRaises(FileNotFoundError):
                writer.load_checkpoint("weights/no-such-model")
            hub.assert_not_called()
            writer.save_pretrained(tmp)
            writer.load_checkpoint("hf://example/toy", revision="v1")
            hub.assert_called_once_with(repo_id="example/toy", revision="v1",
                                        allow_patterns=["model.safetensors", "config.json", "tacit_config.json"])
            sidecar = Path(tmp) / "tacit_config.json"
            canonical = Path(tmp) / "config.json"
            original = sidecar.read_text()
            canonical.write_text(original)
            sidecar.write_text("{}")
            writer.load_checkpoint("hf://example/toy")
            writer.load_checkpoint(tmp)
            sidecar.unlink()
            writer.load_checkpoint("hf://example/toy")
            sidecar.write_text(original)
            canonical.write_text("{}")
            with self.assertRaisesRegex(ValueError, "format"):
                writer.load_checkpoint("hf://example/toy")
            canonical.unlink()
            writer.load_checkpoint(tmp)
            meta = json.loads(sidecar.read_text())
            for k, v in (("format", "unknown"), ("dtype", "float32"), ("host", {})):
                sidecar.write_text(json.dumps({**meta, k: v}))
                with self.assertRaises(ValueError):
                    writer.load_checkpoint("hf://example/toy")
            sidecar.unlink()
            with self.assertRaises(FileNotFoundError):
                writer.load_checkpoint("hf://example/toy")
