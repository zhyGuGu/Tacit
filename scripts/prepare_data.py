#!/usr/bin/env python3
"""Prepare public benchmark, training, and disjoint protection JSONL files from HuggingFace."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import tempfile
from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any
import zipfile

from tacit.cohorts import connected_groups, validate_panel_records
from tacit.prompts import load_benchmark_registry


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _dedupe_answers(raw_answers: list[str], *, max_words: int | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for a in raw_answers:
        if not isinstance(a, str):
            continue
        cleaned = a.strip()
        if not cleaned:
            continue
        if max_words is not None and _word_count(cleaned) > max_words:
            continue
        norm = normalize_text(cleaned)
        if norm not in seen:
            seen.add(norm)
            out.append(cleaned)
    return out


def partition_disjoint_groups(
    records: list[dict[str, Any]],
    *,
    role: str,
    val_fraction: float = 0.357,
    seed: int = 20261201,
) -> list[dict[str, Any]]:
    if role not in {"val", "test"}:
        raise ValueError(f"Unsupported partition role: {role!r}")

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_source[rec["source"]].append(rec)

    selected: list[dict[str, Any]] = []
    for source, src_recs in sorted(by_source.items()):
        ordered = sorted(src_recs, key=lambda r: r["doc"])
        components = connected_groups(ordered)
        if len(components) < 2:
            raise ValueError(
                f"Source '{source}' collapsed into {len(components)} connected group component(s); "
                "need at least 2 independent group components for disjoint val/test partitioning."
            )

        rng = random.Random(f"{seed}:{source}")
        perm = list(range(len(components)))
        rng.shuffle(perm)
        n_val = max(1, min(len(components) - 1, round(len(components) * val_fraction)))
        val_comp_ids = set(perm[:n_val])

        val_docs = [r for ci, comp in enumerate(components) if ci in val_comp_ids for r in comp]
        test_docs = [r for ci, comp in enumerate(components) if ci not in val_comp_ids for r in comp]
        val_tags = {str(g) for r in val_docs for g in r.get("groups", [])}
        test_tags = {str(g) for r in test_docs for g in r.get("groups", [])}
        if not val_tags.isdisjoint(test_tags):
            raise RuntimeError(f"Group tag leakage detected in source '{source}': {val_tags & test_tags}")

        selected.extend(val_docs if role == "val" else test_docs)

    return selected


def build_donor_pairs(
    records: list[dict[str, Any]],
    *,
    seed: int = 20261128,
    drop_unpairable: bool = False,
) -> dict[str, str]:
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_source[rec["source"]].append(rec)

    donors: dict[str, str] = {}
    for source, src_recs in sorted(by_source.items()):
        docs = sorted(src_recs, key=lambda r: r["doc"])
        owner = {r["doc"]: i for i, group in enumerate(connected_groups(docs)) for r in group}
        doc_ids = [r["doc"] for r in docs]
        perm = list(doc_ids)
        rng.shuffle(perm)

        used: set[str] = set()
        for target in doc_ids:
            candidates = [
                cand
                for cand in perm
                if owner[cand] != owner[target]
            ]
            if not candidates:
                if drop_unpairable:
                    continue
                raise ValueError(
                    f"No disjoint-group donor available for doc '{target}' in source '{source}' "
                    f"(component={owner[target]})."
                )
            chosen = next((cand for cand in candidates if cand not in used), candidates[0])
            donors[target] = chosen
            used.add(chosen)
    return donors


def screen_training_against_eval(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    *,
    ngram_size: int = 13,
) -> tuple[list[dict[str, Any]], int]:
    eval_bodies: set[str] = set()
    eval_ngrams: set[tuple[str, ...]] = set()
    for rec in eval_records:
        norm = normalize_text(rec.get("body", ""))
        if not norm:
            continue
        eval_bodies.add(norm)
        words = norm.split()
        for i in range(max(0, len(words) - ngram_size + 1)):
            eval_ngrams.add(tuple(words[i : i + ngram_size]))

    kept: list[dict[str, Any]] = []
    removed = 0
    for rec in train_records:
        norm = normalize_text(rec.get("body", ""))
        if norm in eval_bodies:
            removed += 1
            continue
        words = norm.split()
        overlaps = any(
            tuple(words[i : i + ngram_size]) in eval_ngrams
            for i in range(max(0, len(words) - ngram_size + 1))
        )
        if overlaps:
            removed += 1
            continue
        kept.append(rec)
    return kept, removed


def _extract_nq_fields(
    row: dict[str, Any],
    idx: int,
    *,
    include_yes_no: bool = False,
) -> tuple[str, str, str, list[str], str]:
    doc_obj = row.get("document")
    tokens: list[str] = []
    is_html: list[bool] = []
    if isinstance(doc_obj, dict):
        tok_obj = doc_obj.get("tokens")
        if isinstance(tok_obj, dict):
            tokens = [str(t) for t in tok_obj.get("token", [])]
            is_html = [bool(h) for h in tok_obj.get("is_html", [False] * len(tokens))]
            body = " ".join(t for t, html in zip(tokens, is_html) if not html and t)
        elif isinstance(tok_obj, list):
            tokens = [str(t.get("token", "")) for t in tok_obj]
            is_html = [bool(t.get("is_html")) for t in tok_obj]
            body = " ".join(t for t, html in zip(tokens, is_html) if not html and t)
        else:
            body = str(doc_obj.get("text") or doc_obj.get("html") or "")
        group = str(doc_obj.get("title") or row.get("title") or row.get("id") or idx)
    else:
        body = str(row.get("context") or row.get("document_text") or "")
        group = str(row.get("title") or row.get("document_id") or row.get("id") or idx)

    q_obj = row.get("question")
    question = str(q_obj.get("text", "")) if isinstance(q_obj, dict) else str(q_obj or "")

    raw_answers: list[str] = []
    def collect(value):
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            text = value.get("text")
            if text:
                collect(text)
                return
            starts, ends = value.get("start_token"), value.get("end_token")
            if isinstance(starts, int):
                starts, ends = [starts], [ends]
            for start, end in zip(starts or [], ends or []):
                if 0 <= start < end <= len(tokens):
                    raw_answers.append(" ".join(
                        t for t, h in zip(tokens[start:end], is_html[start:end]) if not h
                    ))
        elif isinstance(value, str):
            raw_answers.append(value)

    ann = row.get("annotations")
    if not ann:
        collect(row.get("answers"))
    for entry in ann if isinstance(ann, list) else [ann]:
        if not isinstance(entry, dict):
            continue
        collect(entry.get("short_answers"))
        if include_yes_no:
            labels = entry.get("yes_no_answer", [])
            for label in labels if isinstance(labels, list) else [labels]:
                if label in (1, "YES", "yes"):
                    raw_answers.append("yes")
                elif label in (0, "NO", "no"):
                    raw_answers.append("no")

    qid = str(row.get("id", idx))
    return body, question, group, _dedupe_answers(raw_answers), qid


CUAD_CORE = {
    "Effective Date": "When does this contract take effect?",
    "Agreement Date": "What date is given as the date of this agreement?",
    "Parties": "Which entities are identified as the parties to this contract?",
    "Document Name": "What is the title of this contract?",
}


def _iter_cuad_squad_rows(payload: dict[str, Any], *, max_answer_words: int | None = 10):
    idx = 0
    for art_i, article in enumerate(payload.get("data", [])):
        group = str(article.get("title") or f"contract_{art_i}")
        for para in article.get("paragraphs", []):
            body = str(para.get("context", ""))
            for qa in para.get("qas", []):
                row = idx
                idx += 1
                question = str(qa.get("question", ""))
                category = re.search(r'related to "([^"]+)"', question)
                if category:
                    question = CUAD_CORE.get(category[1], "")
                if not question or qa.get("is_impossible"):
                    continue
                raw_ans = [
                    str(a["text"])
                    for a in qa.get("answers", [])
                    if isinstance(a, dict) and a.get("text")
                ]
                answers = _dedupe_answers(raw_ans, max_words=max_answer_words)
                qid = str(qa.get("id", row))
                yield row, body, question, group, answers, qid


def _load_cuad_records(
    source_name: str,
    spec: dict[str, Any],
    *,
    cuad_json_path: Path | None = None,
) -> list[dict[str, Any]]:
    max_words = spec.get("max_answer_words", 10)
    payload: dict[str, Any] | None = None

    if cuad_json_path is not None:
        if cuad_json_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(cuad_json_path) as zf:
                target = next(
                    (
                        m
                        for m in zf.namelist()
                        if m.endswith(("CUAD_v1.json", "CUADv1.json")) and not m.startswith("__MACOSX")
                    ),
                    None,
                )
                if target is None:
                    raise FileNotFoundError(f"CUAD_v1.json not found inside {cuad_json_path}")
                payload = json.loads(zf.read(target).decode("utf-8"))
        else:
            payload = json.loads(cuad_json_path.read_text(encoding="utf-8"))
    else:
        try:
            hub_file = _dataset_file(spec, spec["hf_file"])
        except OSError as exc:
            raise RuntimeError("Cannot fetch CUAD. Supply --cuad-json with the local JSON or ZIP.") from exc
        payload = json.loads(hub_file.read_text(encoding="utf-8"))

    return _merge_flat_rows(
        source_name,
        list(_iter_cuad_squad_rows(payload, max_answer_words=max_words)),
    )


def _merge_flat_rows(
    source_name: str,
    extracted: list[tuple[int, str, str, str, list[str], str]],
    *,
    default_role: str | None = None,
) -> list[dict[str, Any]]:
    by_body: dict[str, dict[str, Any]] = {}
    for row_idx, body, q_text, group, answers, qid in extracted:
        if not body or not body.strip() or not q_text.strip() or not answers:
            continue
        body_key = normalize_text(body)
        if body_key not in by_body:
            rec: dict[str, Any] = {
                "doc": f"{source_name}:{len(by_body):06d}",
                "source": source_name,
                "body": body.strip(),
                "groups": [group],
                "row_indices": [row_idx],
                "questions": [],
            }
            if default_role is not None:
                rec["role"] = default_role
            by_body[body_key] = rec
        else:
            if group not in by_body[body_key]["groups"]:
                by_body[body_key]["groups"].append(group)
            by_body[body_key]["row_indices"].append(row_idx)
        by_body[body_key]["questions"].append(
            {
                "id": f"{source_name}_{qid}",
                "q": q_text.strip(),
                "a": answers,
                "row_index": row_idx,
            }
        )
    return list(by_body.values())


@lru_cache(maxsize=None)
def _snapshot(repo: str, revision: str | None, files: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=revision,
                                  allow_patterns=list(files)))


def _dataset_file(spec: dict, filename: str) -> Path:
    return _snapshot(spec["hf_dataset"], spec.get("hf_revision"), (filename,)) / filename


def _story_rows(spec: dict):
    names = {"train": "train.csv", "validation": "valid.csv", "test": "test.csv"}
    files = tuple(names[split] for split in spec["hf_split"].split("+"))
    root = _snapshot(spec["hf_dataset"], spec.get("hf_revision"), files)
    for name in files:
        with (root / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            headings = next(reader, [])
            if len(headings) < 6:
                raise ValueError(f"Missing FairytaleQA columns in {name}")
            for row in reader:
                if not row:
                    continue
                if len(row) < 6:
                    raise ValueError(f"Invalid FairytaleQA row in {name} at line {reader.line_num}")
                yield dict(zip(("story_name", "story_section", "question",
                                "answer1", "answer2", "local-or-sum"), row))


def _public_rows(spec: dict):
    fmt = spec.get("format")
    if fmt == "longbench_jsonl":
        member = f"data/{spec['hf_config']}.jsonl"
        with zipfile.ZipFile(_dataset_file(spec, spec["hf_file"])) as archive:
            if archive.namelist().count(member) != 1:
                raise ValueError(f"Expected exactly one LongBench member {member}")
            with archive.open(member) as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
    elif fmt == "fairytaleqa_story_section":
        yield from _story_rows(spec)
    elif fmt == "quoref_parquet":
        import pyarrow.parquet as pq

        folder = f"default/{spec['hf_split']}"
        root = _snapshot(spec["hf_dataset"], spec["hf_revision"], (folder + "/*.parquet",))
        files = sorted((root / folder).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing Quoref Parquet data under {folder}")
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
                yield from batch.to_pylist()
    else:
        from datasets import load_dataset

        yield from load_dataset(spec["hf_dataset"], spec.get("hf_config"), split=spec["hf_split"])


def _load_source_records(
    source_name: str,
    spec: dict[str, Any],
    *,
    cuad_json_path: Path | None = None,
) -> list[dict[str, Any]]:
    fmt = spec.get("format")
    if fmt == "cuad_v1_json" or source_name == "CUAD":
        return _load_cuad_records(source_name, spec, cuad_json_path=cuad_json_path)

    ds_name = spec["hf_dataset"]
    ds = _public_rows(spec)

    extracted: list[tuple[int, str, str, str, list[str], str]] = []
    include_yes_no = bool(spec.get("include_yes_no", False))
    local_only = bool(spec.get("local_only", True))

    for idx, row in enumerate(ds):
        if fmt == "nq_nested" or "natural_questions" in ds_name:
            body, q_text, group, answers, qid = _extract_nq_fields(
                row, idx, include_yes_no=include_yes_no
            )
            extracted.append((idx, body, q_text, group, answers, qid))
        elif "trivia_qa" in ds_name:
            sr = row.get("search_results")
            if isinstance(sr, dict):
                contexts = sr.get("search_context") or []
                body = contexts[0] if contexts else ""
            elif isinstance(sr, list):
                body = next((x["search_context"] for x in sr if x.get("search_context")), "")
            else:
                body = str(row.get("context") or "")
            if not body:
                pages = row.get("entity_pages") or {}
                pages = pages.get("wiki_context", []) if isinstance(pages, dict) else [
                    x.get("wiki_context") for x in pages
                ]
                body = next((x for x in pages if x), "")
            ans_obj = row.get("answer") or {}
            raw_ans = list(ans_obj.get("aliases", [])) if isinstance(ans_obj, dict) else []
            if isinstance(ans_obj, dict) and ans_obj.get("value"):
                raw_ans.append(str(ans_obj["value"]))
            q_text = str(row.get("question", ""))
            group = str(row.get("question_id") or idx)
            extracted.append((idx, body, q_text, group, _dedupe_answers(raw_ans), group))
        elif fmt == "fairytaleqa_story_section" or "FairytaleQA" in ds_name:
            loc_flag = row.get("local_or_sum") if "local_or_sum" in row else row.get("local-or-sum")
            if local_only and isinstance(loc_flag, str) and loc_flag.strip().lower() != "local":
                continue
            body = str(
                row.get("story_section")
                or row.get("content")
                or row.get("context")
                or row.get("text")
                or ""
            )
            q_text = str(row.get("question", ""))
            raw_ans = [row.get(f"answer{i}") for i in range(1, 7)]
            group = str(row.get("story_name") or idx)
            qid = str(row.get("question_id") or idx)
            extracted.append((idx, body, q_text, group, _dedupe_answers(raw_ans), qid))
        elif "LongBench" in ds_name:
            body = str(row.get("context", ""))
            q_text = str(row.get("input", ""))
            ans = row.get("answers", [])
            raw_ans = list(ans) if isinstance(ans, list) else [str(ans)]
            group = str(row.get("_id") or idx)
            extracted.append((idx, body, q_text, group, _dedupe_answers(raw_ans), group))
        elif "drop" in ds_name:
            body = str(row.get("passage") or row.get("context") or "")
            q_text = str(row.get("question", ""))
            spans = row.get("answers_spans") or {}
            raw_ans = list(spans.get("spans", [])) if isinstance(spans, dict) else []
            group = str(row.get("section_id") or idx)
            qid = str(row.get("query_id") or idx)
            extracted.append((idx, body, q_text, group, _dedupe_answers(raw_ans), qid))
        else:
            body = str(row.get("context", ""))
            q_text = str(row.get("question", ""))
            ans = row.get("answers", {})
            raw_ans = ans.get("text", []) if isinstance(ans, dict) else [
                a.get("text", "") if isinstance(a, dict) else a for a in (ans or [])
            ]
            group = str(row.get("title") or row.get("document_id") or row.get("id") or idx)
            qid = str(row.get("id") or idx)
            extracted.append((idx, body, q_text, group, _dedupe_answers(raw_ans), qid))

    return _merge_flat_rows(source_name, extracted, default_role=spec.get("default_role"))


def apply_subset_selection(
    records: list[dict[str, Any]],
    source_name: str,
    spec: dict[str, Any],
    *,
    subset_mode: str = "paper",
    seed: int = 20261128,
    source_manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if source_manifest is not None:
        fields = set(source_manifest)
        if fields not in ({"row_indices"}, {"question_ids"}):
            raise ValueError(f"{source_name}: supply exactly one selector")
        field = next(iter(fields))
        values = source_manifest[field]
        expected_type = int if field == "row_indices" else str
        if (not isinstance(values, list) or not values or any(type(v) is not expected_type for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{source_name}: empty, invalid or repeated selectors")
        wanted = set(values)
        key = "row_index" if field == "row_indices" else "id"
        filtered: list[dict[str, Any]] = []
        for rec in records:
            q_list = [q for q in rec["questions"] if q.get(key) in wanted]
            if q_list:
                filtered.append({**rec, "questions": q_list, "row_indices": [q["row_index"] for q in q_list]})
        found = [q[key] for r in filtered for q in r["questions"]]
        if len(found) != len(wanted) or set(found) != wanted:
            raise ValueError(f"{source_name}: missing or ambiguous {field}")
        position = {v: i for i, v in enumerate(values)}
        for rec in filtered:
            rec["questions"].sort(key=lambda q: position[q[key]])
            rec["row_indices"] = [q["row_index"] for q in rec["questions"]]
        return sorted(filtered, key=lambda rec: position[rec["questions"][0][key]])

    if subset_mode != "paper":
        return records

    rng = random.Random(f"{seed}:{source_name}")
    working = [{**r, "questions": list(r["questions"])} for r in records]

    cap_per_doc = spec.get("max_questions_per_doc")
    if isinstance(cap_per_doc, int) and cap_per_doc > 0:
        for rec in working:
            if len(rec["questions"]) > cap_per_doc:
                rec["questions"] = rng.sample(rec["questions"], cap_per_doc)

    target_q = spec.get("paper_questions")
    target_docs = spec.get("paper_documents")
    if isinstance(target_docs, int) and len(working) > target_docs:
        rng.shuffle(working)
        # Keep the document budget if it can supply all requested questions.
        selected = working[:target_docs]
        if sum(len(r["questions"]) for r in selected) < (target_q or 0):
            selected = sorted(working, key=lambda r: -len(r["questions"]))[:target_docs]
        if sum(len(r["questions"]) for r in selected) >= (target_q or 0):
            working = selected
    total_q = sum(len(r["questions"]) for r in working)
    if not isinstance(target_q, int) or target_q <= 0 or total_q <= target_q:
        return working

    sampling = spec.get("sampling", "balanced_by_doc")
    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    by_doc = {r["doc"]: r for r in working}
    for rec in working:
        key = rec["groups"][0] if (sampling == "balanced_by_group" and rec.get("groups")) else rec["doc"]
        for q in rec["questions"]:
            buckets[key].append((rec["doc"], q))

    keys = sorted(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])

    chosen: list[tuple[str, dict[str, Any]]] = []
    if len(working) == target_docs and target_q >= len(working):
        # Keep at least one question per retained document, even for grouped sampling.
        seen = set()
        for key in keys:
            remaining = []
            for doc, q in buckets[key]:
                if doc in seen:
                    remaining.append((doc, q))
                else:
                    chosen.append((doc, q))
                    seen.add(doc)
            buckets[key] = remaining
    while keys and len(chosen) < target_q:
        next_keys: list[str] = []
        for k in keys:
            if buckets[k] and len(chosen) < target_q:
                chosen.append(buckets[k].pop())
            if buckets[k]:
                next_keys.append(k)
        keys = next_keys

    per_doc_qs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc_id, q in chosen:
        per_doc_qs[doc_id].append(q)

    return [
        {**by_doc[doc_id], "questions": q_list, "row_indices": [q["row_index"] for q in q_list]}
        for doc_id, q_list in sorted(per_doc_qs.items())
        if q_list
    ]


def load_public_panel(
    panel_name: str,
    registry: dict[str, Any],
    *,
    subset_mode: str = "paper",
    manifest: dict[str, Any] | None = None,
    cuad_json_path: Path | None = None,
) -> list[dict[str, Any]]:
    panel_cfg = registry["panels"][panel_name]
    panel_manifest = (manifest or {}).get(panel_name, {})
    if manifest is not None and panel_name in manifest and set(panel_manifest) != set(panel_cfg["sources"]):
        raise ValueError(f"{panel_name}: manifest must cover every configured source exactly once")
    subset_seed = int(panel_cfg.get("subset_seed", 20261128))
    records: list[dict[str, Any]] = []

    for source_name, spec in panel_cfg["sources"].items():
        src_records = _load_source_records(source_name, spec, cuad_json_path=cuad_json_path)
        if not src_records:
            raise RuntimeError(
                f"Panel '{panel_name}' source '{source_name}' yielded 0 valid records. "
                "Check dataset schema or local file path."
            )
        # Preserve links through rows removed by the subset selector.
        for group in connected_groups(src_records):
            for row in group:
                row["component"] = group[0]["doc"]
        src_records = apply_subset_selection(
            src_records,
            source_name,
            spec,
            subset_mode=subset_mode if "partition" not in panel_cfg else "full",
            seed=subset_seed,
            source_manifest=panel_manifest.get(source_name),
        )
        records.extend(src_records)

    part = panel_cfg.get("partition")
    if part is not None and not panel_manifest:
        records = partition_disjoint_groups(
            records,
            role=part["role"],
            val_fraction=float(part.get("val_fraction", 0.357)),
            seed=int(part.get("seed", 20261201)),
        )
        if subset_mode == "paper" and not panel_manifest:
            post: list[dict[str, Any]] = []
            by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in records:
                by_src[rec["source"]].append(rec)
            for source_name, spec in panel_cfg["sources"].items():
                post.extend(
                    apply_subset_selection(
                        by_src.get(source_name, []),
                        source_name,
                        spec,
                        subset_mode="paper",
                        seed=int(part.get("seed", 20261201)) + (1 if part["role"] == "test" else 0),
                    )
                )
            records = post
    return records


def load_training_pool(registry: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source_name, spec in registry["training"]["sources"].items():
        src_records = _load_source_records(source_name, spec)
        if not src_records:
            raise RuntimeError(f"Training source '{source_name}' yielded 0 valid records.")
        records.extend(src_records)
    return records


def load_protection_probes(
    registry: dict[str, Any],
    *,
    pool_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    probes: list[dict[str, Any]] = []
    raw_docs: list[dict[str, Any]] = []
    for source_name, spec in registry[pool_key]["sources"].items():
        src_records = _load_source_records(source_name, spec)
        if not src_records:
            raise RuntimeError(f"Protection pool '{pool_key}' source '{source_name}' yielded 0 records.")
        raw_docs.extend(src_records)
        for rec in src_records:
            for q in rec["questions"]:
                probes.append(
                    {
                        "id": q["id"],
                        "source": source_name,
                        "q": q["q"],
                        "a": q["a"],
                        "passage_norm": normalize_text(rec["body"]),
                    }
                )
    return probes, raw_docs


def screen_protection_train_against_eval(
    train_probes: list[dict[str, Any]],
    eval_probes: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    blocked_q = {normalize_text(p["q"]) for p in eval_probes}
    blocked_q.update(normalize_text(q["q"]) for r in eval_records for q in r.get("questions", []))
    blocked_p = {p.get("passage_norm", "") for p in eval_probes if p.get("passage_norm")}
    blocked_p.update(normalize_text(r.get("body", "")) for r in eval_records if r.get("body"))

    kept: list[dict[str, Any]] = []
    removed = 0
    for item in train_probes:
        q_norm = normalize_text(item["q"])
        p_norm = item.get("passage_norm", "")
        if q_norm in blocked_q or (p_norm and p_norm in blocked_p):
            removed += 1
            continue
        kept.append({k: v for k, v in item.items() if k != "passage_norm"})
    return kept, removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public Tacit benchmarks and training pools.")
    parser.add_argument(
        "--panels",
        nargs="+",
        default=["all"],
        choices=["all", "in_domain_val", "in_domain_test", "longbench", "cross_domain"],
        help="Evaluation panels to build.",
    )
    parser.add_argument("--include-train", action="store_true", help="Also build train_unpacked.jsonl.")
    parser.add_argument(
        "--include-protection",
        action="store_true",
        help="Also build disjoint protection_train.jsonl and protection_eval.jsonl.",
    )
    parser.add_argument(
        "--subset-mode",
        choices=["paper", "full"],
        default="paper",
        help="Apply deterministic paper question targets ('paper') or keep full public splits ('full').",
    )
    parser.add_argument(
        "--subset-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest mapping panel -> source -> row_indices/question_ids.",
    )
    parser.add_argument(
        "--cuad-json",
        type=Path,
        default=None,
        help="Optional local path to CUAD_v1.json or CUAD_v1.zip.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"),
                        help="New or empty directory for a validated batch.")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--drop-unpairable",
        action="store_true",
        help="Explicitly drop documents with no disjoint-group donor instead of raising an error.",
    )
    parser.add_argument(
        "--strict-paper-counts",
        action="store_true",
        help="Assert exact per-source and total paper document/question counts.",
    )
    args = parser.parse_args()

    registry = load_benchmark_registry()
    manifest = (
        json.loads(args.subset_manifest.read_text(encoding="utf-8"))
        if args.subset_manifest is not None
        else None
    )
    if manifest is not None:
        if not isinstance(manifest, dict) or not manifest or set(manifest) - set(registry["panels"]):
            raise ValueError("Unknown or empty subset manifest")
    build_all = "all" in args.panels
    want_training = build_all or args.include_train
    want_protection = build_all or args.include_protection
    selected_panels = list(registry["panels"]) if build_all else list(dict.fromkeys(args.panels))
    panel_names = list(registry["panels"]) if want_training or want_protection else selected_panels
    if args.output_dir.is_symlink() or (args.output_dir.exists() and
            (not args.output_dir.is_dir() or any(args.output_dir.iterdir()))):
        raise FileExistsError(f"Use a new or empty output directory: {args.output_dir}")

    if manifest is not None and any(name not in manifest for name in panel_names):
        raise ValueError("Supply a complete manifest for all output and exclusion panels")
    pending_files = {}
    built_panels: dict[str, list[dict[str, Any]]] = {}
    all_eval_records: list[dict[str, Any]] = []

    for panel_name in panel_names:
        panel_cfg = registry["panels"][panel_name]
        records = load_public_panel(
            panel_name,
            registry,
            subset_mode=args.subset_mode,
            manifest=manifest,
            cuad_json_path=args.cuad_json,
        )
        donors = build_donor_pairs(records, seed=args.seed, drop_unpairable=args.drop_unpairable)
        kept_records = [r for r in records if r["doc"] in donors]
        dropped = len(records) - len(kept_records)

        validate_panel_records(
            panel_name,
            panel_cfg,
            kept_records,
            donors,
            strict_paper_counts=args.strict_paper_counts,
        )
        built_panels[panel_name] = kept_records
        all_eval_records.extend(records)

        if "in_domain_val" in built_panels and "in_domain_test" in built_panels:
            val_docs = {r["doc"] for r in built_panels["in_domain_val"]}
            test_docs = {r["doc"] for r in built_panels["in_domain_test"]}
            val_tags = {g for r in built_panels["in_domain_val"] for g in r.get("groups", [])}
            test_tags = {g for r in built_panels["in_domain_test"] for g in r.get("groups", [])}
            bodies = lambda name: {normalize_text(r["body"]) for r in built_panels[name]}
            components = lambda name: {r["component"] for r in built_panels[name]}
            if (not val_docs.isdisjoint(test_docs) or not val_tags.isdisjoint(test_tags)
                    or components("in_domain_val") & components("in_domain_test")
                    or bodies("in_domain_val") & bodies("in_domain_test")):
                raise RuntimeError("In-Domain Val and In-Domain Test share documents or group tags!")

        if panel_name in selected_panels:
            pending_files[panel_name] = (kept_records, donors)
        n_q = sum(len(r["questions"]) for r in kept_records)
        print(
            f"[prepare_data] {panel_name}: {len(kept_records)} docs, {n_q} questions "
            f"(dropped_unpairable={dropped}, output={panel_name in selected_panels})"
        )

    selected = {
        name: {
            source: {"row_indices": [q["row_index"] for row in rows
                                     if row["source"] == source for q in row["questions"]]}
            for source in sorted({row["source"] for row in rows})
        }
        for name, (rows, _) in pending_files.items()
    }
    pools = {}
    screening = {"output_panels": selected_panels, "subset_mode": args.subset_mode,
                 "exclusion_panels": [], "excluded_protection_eval": False}
    if want_training or want_protection:
        probes, eval_docs = load_protection_probes(registry, pool_key="protection_eval")
        if not eval_docs or {q["source"] for q in probes} != set(registry["protection_eval"]["sources"]):
            raise RuntimeError("Incomplete protection evaluation pool")
        excluded = all_eval_records + eval_docs
        screening.update(exclusion_panels=panel_names, excluded_protection_eval=True,
                         excluded_documents=len(excluded), ngram_words=13)
        if want_training:
            clean, removed = screen_training_against_eval(load_training_pool(registry), excluded)
            if {row["source"] for row in clean} != set(registry["training"]["sources"]):
                raise RuntimeError("Training source empty after overlap screening")
            pools["train_unpacked"] = clean
            screening["removed_train_documents"] = removed

        if want_protection:
            train_probes, train_docs = load_protection_probes(registry, pool_key="protection_train")
            clean_docs, _ = screen_training_against_eval(train_docs, excluded)
            keep = {normalize_text(doc["body"]) for doc in clean_docs}
            eligible = [q for q in train_probes if q["passage_norm"] in keep]
            clean_probes, _ = screen_protection_train_against_eval(eligible, probes, all_eval_records)
            if {q["source"] for q in clean_probes} != set(registry["protection_train"]["sources"]):
                raise RuntimeError("Protection source empty after overlap screening")
            pools["protection_train"] = clean_probes
            pools["protection_eval"] = [
                {k: v for k, v in item.items() if k != "passage_norm"} for item in probes
            ]
            screening["removed_train_probes"] = len(train_probes) - len(clean_probes)

    def write_jsonl(path, rows):
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent, prefix=".prepare-") as tmp:
        stage = Path(tmp)
        for name, (rows, pairs) in pending_files.items():
            write_jsonl(stage / f"{name}.jsonl", rows)
            (stage / f"{name}_donors.json").write_text(
                json.dumps({"seed": args.seed, "pairs": pairs}, indent=2) + "\n", encoding="utf-8"
            )
        for name, rows in pools.items():
            write_jsonl(stage / f"{name}.jsonl", rows)
        for name, payload in (("selection", selected), ("screening", screening)):
            (stage / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        stage.replace(args.output_dir)
    print(f"[prepare_data] Wrote validated batch to {args.output_dir}")


if __name__ == "__main__":
    main()
