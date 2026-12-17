#!/usr/bin/env python3
"""Evaluate Tacit on single-document QA, LongBench, multi-document writing, or counterfactuals."""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import json
from pathlib import Path
import random
import re
import secrets
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tacit.compiler import TacitCompiler
from tacit.cohorts import connected_groups, validate_panel_records
from tacit.config import load_config
from tacit.host import AdapterState, FrozenHost
from tacit.metrics import max_over_ground_truths, qa_word_f1, summarize_panel_scores
from tacit.multidoc import compile_multi_document
from tacit.prompts import load_benchmark_registry, render_query, render_val_query
from tacit.writer import TacitWriter


def assign_protection_probes(
    doc_ids: list[str],
    protection_probes: list[dict[str, Any]] | None,
    *,
    probes_per_doc: int = 32,
    seed: int = 20261128,
) -> dict[str, list[dict[str, Any]]]:
    if not protection_probes or probes_per_doc <= 0:
        return {}
    rng = random.Random(seed)
    pool = list(protection_probes)
    rng.shuffle(pool)
    n_pool = len(pool)
    assigned: dict[str, list[dict[str, Any]]] = {}
    for idx, doc_id in enumerate(sorted(doc_ids)):
        start = (idx * probes_per_doc) % n_pool
        probes = [pool[(start + j) % n_pool] for j in range(min(probes_per_doc, n_pool))]
        assigned[doc_id] = probes
    return assigned


def _default_cache_scope(compiler: TacitCompiler, scope_tag: str | None = None) -> str:
    host_cfg = getattr(compiler.host, "cfg", None)
    comp_cfg = getattr(compiler, "cfg", None)
    parts = [
        str(getattr(host_cfg, "family", "unknown")),
        str(getattr(host_cfg, "model_name_or_path", "unknown")),
        str(getattr(host_cfg, "num_layers", 0)),
        str(getattr(host_cfg, "hidden_size", 0)),
        str(getattr(comp_cfg, "rank", 0)),
        str(getattr(comp_cfg, "inner_steps", 0)),
    ]
    if scope_tag:
        parts.append(scope_tag)
    return "|".join(parts)


class _BoundedAdapterCache:

    def __init__(
        self,
        compiler: TacitCompiler,
        by_doc: dict[str, dict[str, Any]],
        *,
        max_live: int = 2,
        cache_dir: Path | None = None,
        cache_scope: str | None = None,
    ) -> None:
        self.compiler = compiler
        self.by_doc = by_doc
        self.max_live = max(1, max_live)
        self.cache_dir = cache_dir
        self.cache_scope = cache_scope or secrets.token_urlsafe(18)
        self._lru: OrderedDict[str, AdapterState] = OrderedDict()
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _disk_path(self, doc_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in doc_id)
        return self.cache_dir / f"{safe}.pt"

    def _evict_if_needed(self) -> None:
        while len(self._lru) >= self.max_live:
            self._lru.popitem(last=False)

    def get(self, doc_id: str) -> AdapterState:
        body = self.by_doc[doc_id]["body"]
        if doc_id in self._lru:
            self._lru.move_to_end(doc_id)
            return self._lru[doc_id]

        self._evict_if_needed()

        if self.cache_dir is not None:
            disk_file = self._disk_path(doc_id)
            if disk_file.is_file():
                try:
                    payload = torch.load(disk_file, map_location=self.compiler.host.device, weights_only=True)
                except Exception:
                    payload = None
                if (
                    isinstance(payload, dict)
                    and payload.get("scope") == self.cache_scope
                    and payload.get("body") == body
                    and "content_b" in payload
                ):
                    adapter = AdapterState(
                        key_a=self.compiler.writer.read_key.detach(),
                        content_b=payload["content_b"].to(self.compiler.host.device),
                    )
                    self._lru[doc_id] = adapter
                    return adapter

        adapter = self.compiler.compile_document(body)
        if self.cache_dir is not None and hasattr(adapter, "content_b"):
            torch.save(
                {
                    "scope": self.cache_scope,
                    "body": body,
                    "content_b": adapter.content_b.detach().cpu(),
                },
                self._disk_path(doc_id),
            )
        self._lru[doc_id] = adapter
        return adapter

    def clear(self) -> None:
        self._lru.clear()


def eval_single_document(
    compiler: TacitCompiler,
    records: list[dict[str, Any]],
    donor_pairs: dict[str, str],
    *,
    panel: str | None = None,
    prompt_mode: str | None = None,
    max_new_tokens: int = 256,
    source_max_new_tokens: dict[str, int] | None = None,
    protection_probes: list[dict[str, Any]] | None = None,
    protection_probes_per_doc: int | None = None,
    max_live_adapters: int = 2,
    adapter_cache_dir: Path | None = None,
    cache_scope: str | None = None,
    strict_panel_counts: bool = False,
) -> dict[str, Any]:
    registry = load_benchmark_registry()
    panel_cfg = registry["panels"].get(panel) if panel and panel != "custom" else None

    if panel_cfg is not None:
        if prompt_mode is None:
            prompt_mode = panel_cfg.get("prompt_mode", "qa_compiled")
        if source_max_new_tokens is None:
            source_max_new_tokens = {
                src: int(spec["max_new_tokens"])
                for src, spec in panel_cfg["sources"].items()
                if "max_new_tokens" in spec
            }
        if strict_panel_counts:
            validate_panel_records(panel, panel_cfg, records, donor_pairs, strict_paper_counts=True)
    if not records or len({r["doc"] for r in records}) != len(records):
        raise ValueError("Expected unique non-empty document rows")
    if protection_probes_per_doc is None:
        protection_probes_per_doc = (panel_cfg or {}).get("protection_probes_per_doc", 32)
    per_question = (panel_cfg or {}).get("protection_unit") == "question"

    qa_protocol_panels = {"in_domain_val", "in_domain_test", "cross_domain"}
    score_answer = qa_word_f1 if panel in qa_protocol_panels else max_over_ground_truths
    format_query = render_val_query if panel in qa_protocol_panels else render_query
    effective_mode = prompt_mode or "qa_compiled"
    budget_map = source_max_new_tokens or {}
    by_doc = {r["doc"]: r for r in records}
    cache = _BoundedAdapterCache(
        compiler,
        by_doc,
        max_live=max_live_adapters,
        cache_dir=adapter_cache_dir,
        cache_scope=cache_scope,
    )

    if set(donor_pairs) != set(by_doc):
        raise ValueError("Donor coverage mismatch")
    sources = defaultdict(list)
    for rec in records:
        sources[rec["source"]].append(rec)
    components = {r["doc"]: i for rows in sources.values()
                  for i, group in enumerate(connected_groups(rows)) for r in group}
    for doc, rec in by_doc.items():
        donor = by_doc.get(donor_pairs[doc])
        if (not rec["questions"] or not donor or doc == donor_pairs[doc]
                or donor["source"] != rec["source"]
                or components[doc] == components[donor_pairs[doc]]):
            raise ValueError(f"Invalid target or donor for {doc}")

    def probe_ids(rec):
        return [f"{rec['doc']}:{i}" for i in range(len(rec["questions"]))] if per_question else [rec["doc"]]

    prot_map = assign_protection_probes(
        [key for rec in records for key in probe_ids(rec)],
        protection_probes,
        probes_per_doc=protection_probes_per_doc,
    )
    family = compiler.host.cfg.family

    by_source: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"c": [], "m": [], "p": []}
    )
    total_prot_queries = 0

    for rec in records:
        doc_id = rec["doc"]
        donor_id = donor_pairs[doc_id]
        src = rec["source"]
        doc_budget = int(budget_map.get(src, max_new_tokens))

        correct_adapter = cache.get(doc_id)
        doc_c: list[float] = []
        for q in rec["questions"]:
            prompt = format_query(family, q["q"], mode=effective_mode)
            pred_c = compiler.host.generate_greedy(
                prompt, max_new_tokens=doc_budget, adapter=correct_adapter
            )
            doc_c.append(score_answer(pred_c, q["a"]))

        doc_probes = [p for key in probe_ids(rec) for p in prot_map.get(key, [])]
        doc_p: list[float] = []
        for p_item in doc_probes:
            p_prompt = format_query(family, p_item["q"], mode="protection")
            pred_p = compiler.host.generate_greedy(
                p_prompt, max_new_tokens=max_new_tokens, adapter=correct_adapter
            )
            doc_p.append(score_answer(pred_p, p_item["a"]))
        total_prot_queries += len(doc_p)

        del correct_adapter

        donor_adapter = cache.get(donor_id)
        doc_m: list[float] = []
        for q in rec["questions"]:
            prompt = format_query(family, q["q"], mode=effective_mode)
            pred_m = compiler.host.generate_greedy(
                prompt, max_new_tokens=doc_budget, adapter=donor_adapter
            )
            doc_m.append(score_answer(pred_m, q["a"]))

        del donor_adapter

        by_source[src]["c"].extend(doc_c)
        by_source[src]["m"].extend(doc_m)
        if doc_p:
            by_source[src]["p"].extend(doc_p)

    cache.clear()

    per_source = {
        src: summarize_panel_scores(
            vals["c"],
            vals["m"],
            vals["p"] if vals["p"] else None,
        )
        for src, vals in sorted(by_source.items())
    }
    macro_c = float(np.mean([v["correct_f1"] for v in per_source.values()]))
    macro_m = float(np.mean([v["mismatched_f1"] for v in per_source.values()]))
    prot_vals = [v["protection"] for v in per_source.values() if v["protection"] is not None]
    macro_p = float(np.mean(prot_vals)) if len(prot_vals) == len(per_source) and prot_vals else None

    return {
        "panel": panel or "custom",
        "prompt_mode": effective_mode,
        "documents": len(records),
        "questions": sum(len(r["questions"]) for r in records),
        "protection_queries": total_prot_queries,
        "macro": {
            "correct_f1": macro_c,
            "mismatched_f1": macro_m,
            "binding": macro_c - macro_m,
            "protection": macro_p,
        },
        "per_source": per_source,
    }


def _cohort_groups(records, *, num_docs, align_multiple, cohort_manifest,
                   source_doc_limits, source_question_limits, cohort_seed):
    by_source_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_doc = {r["doc"]: r for r in records}
    for rec in records:
        by_source_recs[rec["source"]].append(rec)

    if num_docs <= 0 or not records or len(by_doc) != len(records) or any(not r["questions"] for r in records):
        raise ValueError("Invalid cohort or capacity")
    if cohort_manifest is not None and not isinstance(cohort_manifest, dict):
        raise ValueError("Expected a source -> document groups mapping")
    for limits in (source_doc_limits, source_question_limits, cohort_manifest):
        if limits is not None and set(limits) != set(by_source_recs):
            raise ValueError("Cohort sources do not match the input")
    step_mult = max(num_docs, align_multiple or num_docs)
    if step_mult % num_docs != 0:
        raise ValueError(f"align_multiple={step_mult} must be a multiple of num_docs={num_docs}.")

    groups_by_source: dict[str, list[list[dict[str, Any]]]] = {}
    for source, src_recs in sorted(by_source_recs.items()):
        components = connected_groups(src_recs)
        owner = {r["doc"]: i for i, c in enumerate(components) for r in c}
        if cohort_manifest is not None:
            listed = cohort_manifest[source]
            if not isinstance(listed, list) or not listed or any(
                not isinstance(ids, list) or not ids or len(ids) % step_mult for ids in listed
            ):
                raise ValueError(f"Manifest widths must be multiples of {step_mult}")
            if source_doc_limits and align_multiple and any(len(block) != step_mult for block in listed):
                raise ValueError(f"Paper groups must contain exactly {step_mult} documents")
            ids = [doc for block in listed for doc in block]
            if any(not isinstance(doc, str) or doc not in owner for doc in ids) or len(set(ids)) != len(ids):
                raise ValueError("Unknown, repeated or cross-source cohort member")
            ordered = [by_doc[doc] for doc in ids]
        else:
            rng = random.Random(f"{cohort_seed}:{source}")
            components.sort(key=lambda c: min(str(g) for r in c for g in (r.get("groups") or [r["doc"]])))
            ordered = [rng.choice(c) for c in components]
            rng.shuffle(ordered)
            if source_doc_limits is not None and source in source_doc_limits:
                cap = int(source_doc_limits[source])
                if len(ordered) < cap:
                    raise ValueError(
                        f"Source '{source}' has {len(ordered)} docs, fewer than paper cohort limit {cap}."
                    )
                ordered = ordered[:cap]
            usable = (len(ordered) // step_mult) * step_mult
            ordered = ordered[:usable]
        if len({owner[r["doc"]] for r in ordered}) != len(ordered):
            raise ValueError("Cohort members share a connected group")
        if source_doc_limits and len(ordered) != source_doc_limits[source]:
            raise ValueError(f"{source}: unexpected cohort document count")
        n_q = sum(len(r["questions"]) for r in ordered)
        if source_question_limits and n_q != source_question_limits[source]:
            raise ValueError(f"{source}: expected {source_question_limits[source]} cohort questions, got {n_q}. "
                             "Use the reference group order with --cohort-manifest.")
        groups = [ordered[i : i + num_docs] for i in range(0, len(ordered), num_docs)]

        if len(groups) < 2:
            raise ValueError(
                f"Source '{source}' formed only {len(groups)} group(s) of {num_docs} docs; "
                f"need at least {2 * num_docs} docs per source for strict same-source donor pairing."
            )
        groups_by_source[source] = groups

    return groups_by_source


def eval_multi_document(
    compiler: TacitCompiler,
    records: list[dict[str, Any]],
    *,
    num_docs: int = 4,
    mode: str = "rms_damped",
    alpha: float = 0.8,
    max_new_tokens: int = 256,
    protection_probes: list[dict[str, Any]] | None = None,
    protection_probes_per_doc: int = 32,
    source_doc_limits: dict[str, int] | None = None,
    align_multiple: int | None = None,
    cohort_manifest: dict[str, list[list[str]]] | None = None,
    source_question_limits: dict[str, int] | None = None,
    cohort_seed: int = 20261201,
) -> dict[str, Any]:
    groups_by_source = _cohort_groups(
        records, num_docs=num_docs, align_multiple=align_multiple, cohort_manifest=cohort_manifest,
        source_doc_limits=source_doc_limits, source_question_limits=source_question_limits,
        cohort_seed=cohort_seed,
    )
    per_source_summary: dict[str, dict[str, float | None]] = {}
    per_source_docs: dict[str, int] = {}
    slot_bindings_by_source: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    total_prot_queries = 0
    total_docs_eval = 0
    total_qs_eval = 0

    prot_map = assign_protection_probes(
        [r["doc"] for groups in groups_by_source.values() for grp in groups for r in grp],
        protection_probes,
        probes_per_doc=protection_probes_per_doc,
    )
    for source, groups in sorted(groups_by_source.items()):
        doc_correct_means: list[float] = []
        doc_mismatched_means: list[float] = []
        group_prot_means: list[float] = []

        for g_idx, grp in enumerate(groups):
            donor_grp = groups[(g_idx + 1) % len(groups)]
            if any(r["source"] != source for r in donor_grp):
                raise RuntimeError(f"Cross-source donor forbidden in multi-document eval for '{source}'.")
            if not {r["doc"] for r in grp}.isdisjoint({r["doc"] for r in donor_grp}):
                raise RuntimeError(f"Overlapping documents between target and donor groups in '{source}'.")

            correct_adapter = compile_multi_document(
                compiler,
                [r["body"] for r in grp],
                mode=mode,
                alpha=alpha,
            )

            grp_doc_c: list[float] = []
            for rec in grp:
                q_scores = []
                for q in rec["questions"]:
                    prompt = render_val_query(compiler.host.cfg.family, q["q"], mode="qa_compiled")
                    pred_c = compiler.host.generate_greedy(
                        prompt, max_new_tokens=max_new_tokens, adapter=correct_adapter
                    )
                    q_scores.append(qa_word_f1(pred_c, q["a"]))
                grp_doc_c.append(float(np.mean(q_scores)) if q_scores else 0.0)
                total_qs_eval += len(rec["questions"])
            total_docs_eval += len(grp)

            g_probes = [probe for r in grp for probe in prot_map.get(r["doc"], [])]
            if g_probes:
                p_scores = []
                for p_item in g_probes:
                    p_prompt = render_val_query(compiler.host.cfg.family, p_item["q"], mode="protection")
                    pred_p = compiler.host.generate_greedy(
                        p_prompt, max_new_tokens=max_new_tokens, adapter=correct_adapter
                    )
                    p_scores.append(qa_word_f1(pred_p, p_item["a"]))
                group_prot_means.append(float(np.mean(p_scores)))
                total_prot_queries += len(p_scores)

            del correct_adapter

            donor_adapter = compile_multi_document(
                compiler,
                [r["body"] for r in donor_grp],
                mode=mode,
                alpha=alpha,
            )
            for slot_idx, rec in enumerate(grp):
                q_scores_m = []
                for q in rec["questions"]:
                    prompt = render_val_query(compiler.host.cfg.family, q["q"], mode="qa_compiled")
                    pred_m = compiler.host.generate_greedy(
                        prompt, max_new_tokens=max_new_tokens, adapter=donor_adapter
                    )
                    q_scores_m.append(qa_word_f1(pred_m, q["a"]))
                c_val = grp_doc_c[slot_idx]
                m_val = float(np.mean(q_scores_m)) if q_scores_m else 0.0
                doc_correct_means.append(c_val)
                doc_mismatched_means.append(m_val)
                slot_bindings_by_source[source][slot_idx + 1].append(c_val - m_val)
            del donor_adapter

        per_source_docs[source] = len(doc_correct_means)
        per_source_summary[source] = summarize_panel_scores(
            doc_correct_means,
            doc_mismatched_means,
            group_prot_means if group_prot_means else None,
        )

    macro_c = float(np.mean([v["correct_f1"] for v in per_source_summary.values()]))
    macro_m = float(np.mean([v["mismatched_f1"] for v in per_source_summary.values()]))
    prot_vals = [v["protection"] for v in per_source_summary.values() if v["protection"] is not None]
    macro_p = (
        float(np.mean(prot_vals))
        if len(prot_vals) == len(per_source_summary) and prot_vals
        else None
    )

    slot_macro: dict[str, float] = {}
    for slot in range(1, num_docs + 1):
        per_src_slot = [
            float(np.mean(slot_bindings_by_source[src][slot]))
            for src in sorted(per_source_summary)
            if slot_bindings_by_source[src][slot]
        ]
        slot_macro[str(slot)] = float(np.mean(per_src_slot)) if per_src_slot else 0.0

    quartiles: dict[str, float] = {}
    if num_docs >= 4 and num_docs % 4 == 0:
        q_size = num_docs // 4
        for q_idx in range(4):
            slots = [str(q_idx * q_size + j + 1) for j in range(q_size)]
            quartiles[f"Q{q_idx + 1}"] = float(np.mean([slot_macro[s] for s in slots]))

    return {
        "mode": mode,
        "alpha": alpha,
        "num_docs": num_docs,
        "documents": total_docs_eval,
        "questions": total_qs_eval,
        "per_source_documents": per_source_docs,
        "protection_queries": total_prot_queries,
        "macro": {
            "correct_f1": macro_c,
            "mismatched_f1": macro_m,
            "binding": macro_c - macro_m,
            "protection": macro_p,
        },
        "per_source": per_source_summary,
        "binding_by_slot": slot_macro,
        "binding_by_quartile": quartiles,
    }


def _fact(text):
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", words).split())


def eval_counterfactual(
    compiler: TacitCompiler,
    pairs: list[dict[str, Any]],
    *,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    n = len(pairs)
    orig_f1s, edit_f1s, irrel_f1s = [], [], []
    orig_right = 0
    both_right = 0
    cond_switch = 0
    cond_persist = 0
    cond_irrel_false_switch = 0
    control_misses = 0

    for row in pairs:
        prompt = render_val_query(compiler.host.cfg.family, row["question"], mode="qa_compiled")
        old_a = [row["original_answer"]]
        new_a = [row["edited_answer"]]

        ad_orig = compiler.compile_document(row["original_body"])
        p_orig = compiler.host.generate_greedy(prompt, max_new_tokens=max_new_tokens, adapter=ad_orig)
        del ad_orig

        ad_edit = compiler.compile_document(row["edited_body"])
        p_edit = compiler.host.generate_greedy(prompt, max_new_tokens=max_new_tokens, adapter=ad_edit)
        del ad_edit

        ad_irrel = compiler.compile_document(row["irrelevant_body"])
        p_irrel = compiler.host.generate_greedy(prompt, max_new_tokens=max_new_tokens, adapter=ad_irrel)
        del ad_irrel

        f1_o = qa_word_f1(p_orig, old_a)
        f1_e_new = qa_word_f1(p_edit, new_a)
        f1_i_old = qa_word_f1(p_irrel, old_a)

        orig_f1s.append(f1_o)
        edit_f1s.append(f1_e_new)
        irrel_f1s.append(f1_i_old)

        old, new = _fact(old_a[0]), _fact(new_a[0])
        if not old or not new or old == new:
            raise ValueError("Indistinguishable counterfactual answers")
        if _fact(p_orig) == old:
            orig_right += 1
            both_right += int(_fact(p_edit) == new)
            cond_switch += int(_fact(p_edit) == new)
            cond_persist += int(_fact(p_edit) == old)
            control_misses += int(_fact(p_irrel) != old)
            cond_irrel_false_switch += int(_fact(p_irrel) == new)

    return {
        "n_pairs": n,
        "orig_f1": float(np.mean(orig_f1s)) if n else None,
        "edited_f1": float(np.mean(edit_f1s)) if n else None,
        "irrelevant_f1": float(np.mean(irrel_f1s)) if n else None,
        "strict_double_pass_count": both_right,
        "strict_double_pass_pct": (100.0 * both_right / n) if n else None,
        "orig_right_count": orig_right,
        "conditional_switch_count": cond_switch,
        "conditional_switch_pct": (100.0 * cond_switch / orig_right) if orig_right else None,
        "conditional_old_persist_count": cond_persist,
        "conditional_irrel_false_switch_count": cond_irrel_false_switch,
        "conditional_irrel_false_switch_pct": 100 * cond_irrel_false_switch / orig_right if orig_right else None,
        "conditional_control_miss_count": control_misses,
        "conditional_old_persist_pct": 100 * cond_persist / orig_right if orig_right else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Tacit checkpoints.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--writer-checkpoint", type=str, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--donors", type=Path, default=None)
    parser.add_argument("--protection-data", type=Path, default=None)
    parser.add_argument("--protection-probes-per-doc", type=int, default=None)
    parser.add_argument(
        "--panel",
        choices=["custom", "in_domain_val", "in_domain_test", "longbench", "cross_domain"],
        default="custom",
    )
    parser.add_argument("--strict-panel-counts", action="store_true")
    parser.add_argument("--mode", choices=["single", "multidoc", "counterfactual"], default="single")
    parser.add_argument("--multidoc-mode", choices=["rms_damped", "sequential", "average"], default="rms_damped")
    parser.add_argument("--multidoc-n", type=int, default=4)
    parser.add_argument("--multidoc-alpha", type=float, default=0.80)
    parser.add_argument(
        "--paper-cohort",
        action="store_true",
        help="Validate the 656-document cohort. Requires --cohort-manifest with original groups of 16.",
    )
    parser.add_argument("--cohort-manifest", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-live-adapters", type=int, default=2)
    parser.add_argument("--adapter-cache-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if (args.paper_cohort or args.cohort_manifest) and args.mode != "multidoc":
        parser.error("Cohort selection requires --mode multidoc")
    if args.paper_cohort and not args.cohort_manifest:
        parser.error("--paper-cohort requires --cohort-manifest with the original ordered groups")
    if args.mode == "single" and args.donors is None:
        parser.error("--donors is required for single-document evaluation")
    with args.data.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    prot_probes = None
    if args.protection_data is not None:
        with args.protection_data.open(encoding="utf-8") as stream:
            prot_probes = [json.loads(line) for line in stream if line.strip()]

    if args.mode == "multidoc":
        cohort_cfg = load_benchmark_registry()["multidoc_cohort"]
        if args.paper_cohort and args.multidoc_n not in cohort_cfg["capacities"]:
            parser.error("Unsupported paper cohort capacity")
        manifest = None
        if args.cohort_manifest is not None:
            manifest = json.loads(args.cohort_manifest.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or not manifest:
                parser.error("Empty or invalid --cohort-manifest")
        cohort_args = dict(
            align_multiple=cohort_cfg["max_capacity"] if args.paper_cohort else None,
            source_doc_limits=cohort_cfg["source_doc_limits"] if args.paper_cohort else None,
            source_question_limits=cohort_cfg["source_question_limits"] if args.paper_cohort else None,
            cohort_seed=cohort_cfg["seed"], cohort_manifest=manifest,
        )
        _cohort_groups(rows, num_docs=args.multidoc_n, **cohort_args)
    elif args.mode == "single":
        donors = json.loads(args.donors.read_text(encoding="utf-8"))["pairs"]
        if args.strict_panel_counts:
            if args.panel == "custom":
                parser.error("--strict-panel-counts requires a registered panel")
            validate_panel_records(args.panel, load_benchmark_registry()["panels"][args.panel],
                                   rows, donors, strict_paper_counts=True)

    cfg = load_config(args.config)
    dtype = torch.bfloat16 if cfg.host.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg.host.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(cfg.host.model_name_or_path, torch_dtype=dtype).to(args.device)

    host = FrozenHost(model, tokenizer, cfg.host)
    writer = TacitWriter(cfg.host, cfg.compiler, seed=cfg.training.seed).to(args.device)
    writer.load_checkpoint(args.writer_checkpoint, device=args.device)
    compiler = TacitCompiler(host, writer)

    cache_scope = _default_cache_scope(compiler, scope_tag=secrets.token_urlsafe(18))

    try:
        if args.mode == "single":
            report = eval_single_document(
                compiler,
                rows,
                donors,
                panel=args.panel,
                max_new_tokens=args.max_new_tokens,
                protection_probes=prot_probes,
                protection_probes_per_doc=args.protection_probes_per_doc,
                max_live_adapters=args.max_live_adapters,
                adapter_cache_dir=args.adapter_cache_dir,
                cache_scope=cache_scope,
                strict_panel_counts=args.strict_panel_counts,
            )
        elif args.mode == "multidoc":
            report = eval_multi_document(
                compiler,
                rows,
                num_docs=args.multidoc_n,
                mode=args.multidoc_mode,
                alpha=args.multidoc_alpha,
                max_new_tokens=args.max_new_tokens,
                protection_probes=prot_probes,
                protection_probes_per_doc=32 if args.protection_probes_per_doc is None else args.protection_probes_per_doc,
                **cohort_args,
            )
        else:
            report = eval_counterfactual(compiler, rows, max_new_tokens=args.max_new_tokens)
    finally:
        host.close()

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
