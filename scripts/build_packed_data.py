#!/usr/bin/env python3
"""Build Phase-2 continuation training records with verified 4-to-8-block packing and role tags."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Callable

from tacit.host import chunk_document_ids

SEPARATOR = "\n\n---\n\n"


def _make_block_counter(
    *,
    tokenizer=None,
    prepend_bos: bool = True,
    block_size: int = 1024,
    block_stride: int = 1023,
) -> Callable[[str], int]:
    if tokenizer is not None:
        bos_id = tokenizer.bos_token_id

        def _count_hf(text: str) -> int:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 2 and not (prepend_bos and bos_id is not None):
                return 0
            return len(
                chunk_document_ids(
                    ids,
                    bos_token_id=bos_id,
                    prepend_bos=prepend_bos,
                    block_size=block_size,
                    block_stride=block_stride,
                )
            )

        return _count_hf

    def _count_ws(text: str) -> int:
        toks = text.split()
        if not toks:
            return 0
        ids = list(range(len(toks)))
        return len(
            chunk_document_ids(
                ids,
                bos_token_id=1,
                prepend_bos=prepend_bos,
                block_size=block_size,
                block_stride=block_stride,
            )
        )

    return _count_ws


def _infer_unpacked_role(rec: dict[str, Any], num_blocks: int) -> str:
    if num_blocks >= 2:
        return "natural"
    existing = rec.get("role")
    if existing in {"fact", "multi", "natural"}:
        return existing
    if rec.get("source") == "Quoref" or len(rec.get("questions", [])) > 1:
        return "multi"
    return "fact"


def shuffled_candidates(pool, rng):
    # Sample without allocating a full permutation for each passage.
    swapped = {}
    for last in range(len(pool) - 1, -1, -1):
        index = rng.randrange(last + 1)
        yield pool[swapped.get(index, index)]
        swapped[index] = swapped.get(last, last)


def build_packed_records(
    records: list[dict[str, Any]],
    *,
    distractors: list[dict[str, Any]] | None = None,
    min_blocks: int = 4,
    max_blocks: int = 8,
    pack_fraction: float = 0.20,
    seed: int = 42,
    tokenizer=None,
    prepend_bos: bool = True,
    block_size: int = 1024,
    block_stride: int = 1023,
) -> list[dict[str, Any]]:
    if min_blocks < 1 or max_blocks < min_blocks:
        raise ValueError(f"Invalid block range: [{min_blocks}, {max_blocks}]")

    rng = random.Random(seed)
    pool = distractors if distractors else records
    count_blocks = _make_block_counter(
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
        block_size=block_size,
        block_stride=block_stride,
    )
    out: list[dict[str, Any]] = []

    for rec in records:
        base_blocks = count_blocks(rec["body"])
        wants_pack = (
            rng.random() < pack_fraction
            and len(pool) >= 2
            and base_blocks <= max_blocks
        )
        if not wants_pack:
            out.append(
                {
                    **rec,
                    "role": _infer_unpacked_role(rec, base_blocks),
                    "packed": False,
                    "num_docs": 1,
                    "num_blocks": base_blocks,
                }
            )
            continue

        target_blocks = rng.randint(min_blocks, max_blocks)

        chosen_bodies: list[str] = [rec["body"]]
        measured = base_blocks

        for cand in shuffled_candidates(pool, rng):
            if cand.get("doc") == rec.get("doc"):
                continue
            if measured >= target_blocks:
                break
            trial_bodies = chosen_bodies + [cand["body"]]
            trial_blocks = count_blocks(SEPARATOR.join(trial_bodies))
            if trial_blocks > max_blocks:
                continue
            chosen_bodies = trial_bodies
            measured = trial_blocks

        if min_blocks <= measured <= max_blocks and len(chosen_bodies) >= 2:
            target_body = chosen_bodies[0]
            other_bodies = chosen_bodies[1:]
            insert_pos = rng.randint(0, len(other_bodies))
            slots = other_bodies[:insert_pos] + [target_body] + other_bodies[insert_pos:]
            joined = SEPARATOR.join(slots)
            final_blocks = count_blocks(joined)
            if min_blocks <= final_blocks <= max_blocks:
                out.append(
                    {
                        "doc": f"{rec['doc']}:pack_{final_blocks}b_{insert_pos}",
                        "source": rec["source"],
                        "role": "packed",
                        "groups": list(rec.get("groups", [])),
                        "body": joined,
                        "questions": rec["questions"],
                        "packed": True,
                        "num_docs": len(slots),
                        "num_blocks": final_blocks,
                        "target_slot": insert_pos,
                    }
                )
                continue

        out.append(
            {
                **rec,
                "role": _infer_unpacked_role(rec, base_blocks),
                "packed": False,
                "num_docs": 1,
                "num_blocks": base_blocks,
            }
        )

    for item in out:
        if item["packed"]:
            assert min_blocks <= item["num_blocks"] <= max_blocks, (
                f"Packed invariant violated: num_blocks={item['num_blocks']} "
                f"outside [{min_blocks}, {max_blocks}]"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build role-labeled Phase-2 continuation data with strictly verified packed blocks."
    )
    parser.add_argument("--input", type=Path, required=True, help="Unpacked training JSONL.")
    parser.add_argument("--distractors", type=Path, default=None, help="Optional separate distractor pool JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Output Phase-2 JSONL.")
    parser.add_argument("--min-blocks", type=int, default=4)
    parser.add_argument("--max-blocks", type=int, default=8)
    parser.add_argument("--pack-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer name/path for exact token-chunk block counts.",
    )
    parser.add_argument(
        "--no-prepend-bos",
        action="store_true",
        help="Disable BOS prepending (use for Qwen3 hosts; default prepends BOS for Gemma-2).",
    )
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--block-stride", type=int, default=1023)
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    with args.input.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    distractors = None
    if args.distractors is not None:
        with args.distractors.open(encoding="utf-8") as stream:
            distractors = [json.loads(line) for line in stream if line.strip()]

    packed = build_packed_records(
        records,
        distractors=distractors,
        min_blocks=args.min_blocks,
        max_blocks=args.max_blocks,
        pack_fraction=args.pack_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        prepend_bos=not args.no_prepend_bos,
        block_size=args.block_size,
        block_stride=args.block_stride,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in packed:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    role_counts = dict(sorted(Counter(r.get("role", "untyped") for r in packed).items()))
    n_packed = sum(1 for r in packed if r["packed"])
    print(
        f"[build_packed_data] Wrote {len(packed)} records ({n_packed} verified packed in "
        f"[{args.min_blocks}, {args.max_blocks}] blocks; roles={role_counts}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
