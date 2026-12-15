"""Connected documents share a group tag or normalized body."""

from collections import defaultdict
from typing import Any


def connected_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(records, key=lambda r: r["doc"])
    n = len(ordered)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tag_owner: dict[tuple[str, str], int] = {}
    for idx, rec in enumerate(ordered):
        tags = [("tag", str(g)) for g in rec.get("groups", []) if str(g)]
        if rec.get("component"):
            tags.append(("component", str(rec["component"])))
        if rec.get("body"):
            tags.append(("body", " ".join(rec["body"].lower().split())))
        for tag in tags:
            prev = tag_owner.get(tag)
            if prev is None:
                tag_owner[tag] = idx
            else:
                union(prev, idx)

    comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(ordered):
        comp_map[find(idx)].append(rec)

    components = [
        comp_map[root]
        for root in sorted(comp_map, key=lambda r: min(item["doc"] for item in comp_map[r]))
    ]
    return components


def validate_panel_records(
    panel_name: str,
    panel_cfg: dict[str, Any],
    records: list[dict[str, Any]],
    donors: dict[str, str],
    *,
    strict_paper_counts: bool = False,
) -> None:
    expected_sources = set(panel_cfg["sources"].keys())
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_source[rec["source"]].append(rec)

    if set(by_source) - expected_sources:
        raise RuntimeError(f"Unexpected source in {panel_name}")
    if len({r["doc"] for r in records}) != len(records) or any(not r.get("questions") for r in records):
        raise RuntimeError(f"Duplicate or questionless document in {panel_name}")
    missing_sources = sorted(expected_sources - set(by_source.keys()))
    if missing_sources:
        raise RuntimeError(
            f"Panel '{panel_name}' is missing required source(s) with 0 retained records: "
            f"{missing_sources}. Refusing to write an incomplete benchmark file."
        )

    for src in sorted(expected_sources):
        src_recs = by_source[src]
        src_qs = sum(len(r.get("questions", [])) for r in src_recs)
        if not src_recs or src_qs == 0:
            raise RuntimeError(
                f"Panel '{panel_name}' source '{src}' has {len(src_recs)} docs / {src_qs} questions."
            )

    by_doc = {r["doc"]: r for r in records}
    if set(donors.keys()) != set(by_doc.keys()):
        raise RuntimeError(
            f"Panel '{panel_name}' donor coverage incomplete: "
            f"{len(donors)} donors for {len(by_doc)} documents."
        )
    components = {
        r["doc"]: i
        for rows in by_source.values()
        for i, group in enumerate(connected_groups(rows))
        for r in group
    }
    for tgt, don in donors.items():
        if tgt == don or don not in by_doc:
            raise RuntimeError(f"Panel '{panel_name}' donor '{don}' missing from panel records.")
        if by_doc[tgt]["source"] != by_doc[don]["source"]:
            raise RuntimeError(
                f"Panel '{panel_name}' cross-source donor detected: {tgt} -> {don}."
            )
        if components[tgt] == components[don]:
            raise RuntimeError(
                f"Panel '{panel_name}' overlapping group tags between {tgt} and donor {don}."
            )

    if strict_paper_counts:
        for src, spec in panel_cfg["sources"].items():
            src_recs = by_source[src]
            src_docs = len(src_recs)
            src_qs = sum(len(r["questions"]) for r in src_recs)
            exp_q = spec.get("paper_questions")
            exp_d = spec.get("paper_documents")
            if isinstance(exp_q, int) and src_qs != exp_q:
                raise AssertionError(
                    f"Panel '{panel_name}' source '{src}' question count mismatch: "
                    f"got {src_qs}, expected {exp_q}."
                )
            if isinstance(exp_d, int) and src_docs != exp_d:
                raise AssertionError(
                    f"Panel '{panel_name}' source '{src}' document count mismatch: "
                    f"got {src_docs}, expected {exp_d}."
                )
        expected = panel_cfg.get("paper_totals", {})
        got_docs = len(records)
        got_qs = sum(len(r["questions"]) for r in records)
        if (got_docs, got_qs) != (expected.get("documents"), expected.get("questions")):
            raise AssertionError(
                f"Panel '{panel_name}' total count mismatch: got {got_docs} docs / {got_qs} questions, "
                f"expected {expected.get('documents')} / {expected.get('questions')}."
            )
