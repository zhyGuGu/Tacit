#!/usr/bin/env python3
"""Construct blind counterfactual document pairs (Section 5.3 / Appendix E)."""

from __future__ import annotations

import argparse
import calendar
from collections import defaultdict
import datetime as dt
import json
from pathlib import Path
import random
import re
from typing import Any

from tacit.cohorts import connected_groups
from tacit.prompts import render_query

MONTH_MAP = {
    name.lower(): idx
    for idx in range(1, 13)
    for name in (calendar.month_name[idx], calendar.month_abbr[idx])
}
MONTH_MAP["sept"] = 9

_MON = r"(?P<mon>" + "|".join(sorted(MONTH_MAP, key=len, reverse=True)) + r")\.?"
_DAY = r"(?P<day>0?[1-9]|[12]\d|3[01])(?P<suffix>st|nd|rd|th)?"
_YR = r"(?P<year>(?:1[5-9]|20)\d{2})"
_SEP = r"(?:\s*,\s*|\s+)"

DATE_PATTERNS = [
    re.compile(r"(?<!\w)" + pat + r"(?!\w)", re.IGNORECASE)
    for pat in [
        _MON + r"\s+" + _DAY + _SEP + _YR,
        _DAY + r"\s+(?:day\s+of\s+|of\s+)?" + _MON + _SEP + _YR,
        _YR + r"[-/](?P<mm>\d{1,2})[-/](?P<day>\d{1,2})",
        r"(?P<aa>\d{1,2})(?P<sep>[-/.])(?P<bb>\d{1,2})(?P=sep)(?P<yy>\d{2}(?:\d{2})?)",
    ]
]

BAD_QUESTION_RE = re.compile(
    r"how (?:long|old|many more|much more|many years)|difference|combined|earlier|later|"
    r"average|sum of|how far|total of|percent|between .* and |ratio|frequency|rate of|"
    r"what age|how often|duration",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<!\w)(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,6})(?!\w|[.,]\d)")
STOP_WORDS = set(
    "that this whom many when which from their what were until have about does been into "
    "where date time year years than they there happened how often number first last found "
    "used these cases".split()
)


def _ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower())) - STOP_WORDS


def _in_numeric_range(text: str, start: int, end: int) -> bool:
    left = text[max(0, start - 15) : start]
    right = text[end : end + 15]
    return bool(
        re.search(r"(?:\d\s*[-–—/:.,]|\b(?:to|through|between)|[\[(#£$+−-])\s*$", left, re.I)
        or re.match(r"\s*(?:[-–—/:.,]\s*\d|to\s+\d|%|\]|\))", right, re.I)
    )


def parse_calendar_dates(text: str) -> list[tuple[dt.date, int, int, int, int, str, bool]]:
    out: list[tuple[dt.date, int, int, int, int, str, bool]] = []
    for pat_idx, pattern in enumerate(DATE_PATTERNS):
        for m in pattern.finditer(text):
            gd = m.groupdict()
            ambiguous = False
            if pat_idx == 3:
                a, b = int(gd["aa"]), int(gd["bb"])
                year = int(gd["yy"])
                if year < 100:
                    year += 2000 if year < 40 else 1900
                ambiguous = a <= 12 and b <= 12
                month, day_num, day_key = (a, b, "bb") if a <= 12 else (b, a, "aa")
            else:
                year = int(gd["year"])
                day_num = int(gd["day"])
                day_key = "day"
                month = MONTH_MAP[gd["mon"].lower()] if pat_idx < 2 else int(gd["mm"])
            try:
                parsed = dt.date(year, month, day_num)
            except ValueError:
                continue
            suf = gd.get("suffix") or ""
            if suf and suf.lower() != _ordinal_suffix(day_num):
                continue
            out.append((parsed, m.start(), m.end(), m.start(day_key), m.end(day_key), suf, ambiguous))
    return sorted(out, key=lambda x: x[1])


def _parse_single_full_date(answer: str):
    cleaned = answer.strip(" .,;:\n()\t")
    parsed = parse_calendar_dates(cleaned)
    if len(parsed) != 1 or parsed[0][1:3] != (0, len(cleaned)) or parsed[0][-1]:
        return None
    return parsed[0]


def _apply_span_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    out = text
    for start, end, repl in sorted(edits, reverse=True):
        if end - start != len(repl) or out[start:end] == repl:
            raise ValueError("Invalid counterfactual span edit.")
        out = out[:start] + repl + out[end:]
    return out


def _shift_calendar_date_day(
    body: str,
    question: str,
    gold: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    target = _parse_single_full_date(gold)
    if target is None:
        return None
    d = target[0]
    all_dates = parse_calendar_dates(body)
    seen = [e for e in all_dates if e[0] == d]
    if not seen or any(e[-1] for e in seen) or any(e[0] == d for e in parse_calendar_dates(question)):
        return None

    for alias in re.finditer(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b", body):
        if (
            int(alias[3]) in (d.year, d.year % 100)
            and {int(alias[1]), int(alias[2])} == {d.month, d.day}
            and max(d.month, d.day) <= 12
        ):
            return None
    month_names = [m for m, num in MONTH_MAP.items() if num == d.month]
    pat_md = r"\b(?:" + "|".join(month_names) + r")\.?\s+0?" + str(d.day) + r"(?:st|nd|rd|th)?\b"
    if any(
        not any(e[1] <= s.start() < e[2] for e in seen) for s in re.finditer(pat_md, body, re.I)
    ):
        return None
    pat_dm = (
        r"\b0?"
        + str(d.day)
        + r"(?:st|nd|rd|th)?\s+(?:(?:day )?of )?(?:"
        + "|".join(month_names)
        + r")\b"
    )
    if any(
        not any(e[1] <= s.start() < e[2] for e in seen) for s in re.finditer(pat_dm, body, re.I)
    ):
        return None
    if any(
        re.search(r"(?:mon|tue|wed|thu|fri|sat|sun)\w*day\s*,?\s*$", body[max(0, e[1] - 20) : e[1]], re.I)
        for e in seen
    ):
        return None

    other_dates = {e[0] for e in all_dates + parse_calendar_dates(question) if e[0] != d}
    for e in all_dates + parse_calendar_dates(question):
        if e[-1]:
            try:
                other_dates.add(dt.date(e[0].year, e[0].day, e[0].month))
            except ValueError:
                pass
    if d in other_dates:
        return None

    max_day = calendar.monthrange(d.year, d.month)[1]
    candidates = [day for day in range(1, max_day + 1) if day != d.day and abs(day - d.day) <= 6]
    candidates.sort(key=lambda day: (abs(day - d.day), rng.random()))

    for new_day in candidates:
        nd = dt.date(d.year, d.month, new_day)
        if any(min(nd, d) <= other <= max(nd, d) for other in other_dates):
            continue
        if new_day <= 12 and any(
            re.fullmatch(r"[0-9./-]+", body[e[1] : e[2]]) and not re.match(r"\d{4}[-/]", body[e[1] : e[2]])
            for e in seen
        ):
            continue

        def _make_edit(text: str, entry):
            a, b = entry[3], entry[4]
            new_str = str(new_day).zfill(b - a)
            if len(new_str) != b - a:
                return None
            if sum(c1 != c2 for c1, c2 in zip(text[a:b], new_str)) != 1:
                return None
            if entry[5] and _ordinal_suffix(new_day) != entry[5].lower():
                return None
            return (a, b, new_str)

        body_edits = [_make_edit(body, e) for e in seen]
        ans_edit = _make_edit(gold, target)
        if ans_edit is None or any(e is None for e in body_edits):
            continue
        return {
            "kind": "date",
            "edits": body_edits,
            "old": gold,
            "new": _apply_span_edits(gold, [ans_edit]),
            "spans": [(e[1], e[2]) for e in seen],
        }
    return None


def _shift_number_same_length(old: str, rng: random.Random, avoid: set[int]) -> str | None:
    n = int(old.replace(",", ""))
    base = n - (n % 10)
    cands = [v for v in range(base, base + 10) if v >= 2 and v != n and v not in avoid]
    cands.sort(key=lambda v: (abs(v - n), rng.random()))
    for repl in cands:
        alt = format(repl, "," if "," in old else "")
        if len(alt) == len(old):
            return alt
    return None


def _shift_auxiliary_digits(old: str, n_digits: int, rng: random.Random, avoid: set[int]) -> str | None:
    if n_digits == 1:
        return _shift_number_same_length(old, rng, avoid)
    if not old.isdigit() or n_digits >= len(old):
        return None
    for delta in range(1, 10):
        cand = old[:-n_digits] + "".join(str((int(ch) + delta) % 10) for ch in old[-n_digits:])
        if len(cand) == len(old) and int(cand) not in avoid:
            return cand
    return None


def _find_irrelevant_control(
    body: str,
    question: str,
    target: dict[str, Any],
    source: str,
    rng: random.Random,
    *,
    strict_screen: bool,
) -> list[tuple[int, int, str]] | None:
    by_val: dict[int, list[re.Match[str]]] = defaultdict(list)
    for m in NUMBER_RE.finditer(body):
        by_val[int(m[0].replace(",", ""))].append(m)

    avoid = set(by_val) | {
        int(m[0].replace(",", ""))
        for m in NUMBER_RE.finditer(f"{question} {target['old']} {target['new']}")
    }
    all_dates = parse_calendar_dates(body)
    min_dist = 75 if strict_screen else 0
    options: list[tuple[int, float, list[tuple[int, int, str]]]] = []

    for num_val, occs in by_val.items():
        if len(target["edits"]) % len(occs) != 0 or num_val < 2:
            continue
        val_str = occs[0][0]
        if str(num_val) in question or val_str in (target["old"], target["new"]):
            continue
        k_digits = len(target["edits"]) // len(occs)
        alt = _shift_auxiliary_digits(val_str, k_digits, rng, avoid)
        if not alt:
            continue

        valid = True
        priority = 5
        for m in occs:
            a, b = m.span()
            left = body[max(0, a - 65) : a]
            right = body[b : b + 45]
            if m[0] != val_str:
                valid = False
                break
            if any(x - min_dist <= a <= y + min_dist for x, y in target["spans"]):
                valid = False
                break
            if any(e[1] <= a < e[2] for e in all_dates):
                valid = False
                break
            if re.search(r"(?:\d[.,]|\(\s*)$", left) or re.match(r"\s*(?:%|\)|\]|[.,]\d)", right):
                valid = False
                break
            if strict_screen and source == "CUAD":
                if re.search(
                    r"\b(?:Agreement Date|Effective Date|entered into|effective as of|date hereof)\b",
                    left[-48:] + right[:24],
                    re.I,
                ):
                    valid = False
                    break
                if re.search(r"\b(?:suite|floor|unit|p\.?o\.? box|room|building)\s*#?\s*$", left, re.I):
                    priority = min(priority, 1)
                elif re.match(r"\s+(?:business |calendar )?(?:days|hours|weeks|months|years|copies|shares|dollars)\b", right, re.I):
                    priority = min(priority, 3)
                else:
                    valid = False
                    break
            elif strict_screen:
                if _in_numeric_range(body, a, b) or (_content_words(question) & _content_words(body[max(0, a - 42) : b + 42])):
                    valid = False
                    break
        if valid:
            options.append((priority + 10 * (k_digits - 1), rng.random(), [(*m.span(), alt) for m in occs]))

    if not options:
        return None
    options.sort(key=lambda x: (x[0], x[1]))
    return options[0][2]


def visible_edits(tokenizer, family, question, bodies):
    ids = [
        tokenizer.encode(render_query(family, question, mode="qa_open_book", document=body),
                         add_special_tokens=False)
        for body in bodies
    ]
    if (not 0 < len(ids[0]) <= 8192 - 256 or len({len(row) for row in ids}) != 1
            or len({tuple(row) for row in ids}) != 3):
        return False
    for body, row in zip(bodies, ids):
        text = tokenizer.decode(row, skip_special_tokens=True)
        if "".join(body.split()) not in "".join(text.split()):
            return False
    return True


def build_counterfactual_pairs(
    records: list[dict[str, Any]],
    *,
    seed: int = 20261212,
    max_pairs: int | None = None,
    strict_screen: bool = False,
    tokenizer=None,
    family: str = "gemma2",
) -> list[dict[str, Any]]:
    if strict_screen and tokenizer is None:
        raise ValueError("Strict screening requires a tokenizer for 8K visibility checks")
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    by_source = defaultdict(list)
    for rec in records:
        by_source[rec.get("source", "")].append(rec)
    owner = {r["doc"]: group[0]["doc"] for rows in by_source.values()
             for group in connected_groups(rows) for r in group}
    seen = set()
    for rec in records:
        component = owner[rec["doc"]]
        if component in seen:
            continue
        body = rec["body"]
        source = str(rec.get("source", ""))
        for q in rec.get("questions", []):
            q_text = str(q.get("q", ""))
            if BAD_QUESTION_RE.search(q_text):
                continue
            answers = q.get("a", [])
            uniq = sorted({str(a).strip(" \t\n.,;:") for a in answers if str(a).strip()})
            if len(uniq) != 1:
                continue
            gold = uniq[0].strip(" ()")
            if not gold:
                continue

            target: dict[str, Any] | None = None
            if _parse_single_full_date(gold) is not None:
                if source == "CUAD" and not q_text.startswith(
                    ("When does this contract take effect", "What date is given as the date")
                ):
                    continue
                target = _shift_calendar_date_day(body, q_text, gold, rng)
            else:
                if source == "CUAD":
                    continue
                if not NUMBER_RE.fullmatch(gold):
                    continue
                num_val = int(gold.replace(",", ""))
                refs = [m for m in NUMBER_RE.finditer(body) if int(m[0].replace(",", "")) == num_val]
                if len(refs) != 1 or refs[0][0] != gold:
                    continue
                if num_val in {int(m[0].replace(",", "")) for m in NUMBER_RE.finditer(q_text)}:
                    continue
                a, b = refs[0].span()
                if _in_numeric_range(body, a, b):
                    continue
                if any(e[1] <= a < e[2] for e in parse_calendar_dates(body)) or re.match(r"['’]s", body[b:]):
                    continue
                is_year = bool(
                    1000 <= num_val <= 2099
                    and (
                        not strict_screen
                        or re.search(r"\b(?:year|when|date|born)\b", q_text, re.I)
                        or re.search(r"\b(?:in|since|by|from)\s*$", body[max(0, a - 9) : a], re.I)
                    )
                )
                if strict_screen:
                    if not (_content_words(q_text) & _content_words(body[max(0, a - 100) : b + 100])):
                        continue
                    if not is_year and (num_val <= 1 or not re.search(r"how many|number of|count of", q_text, re.I)):
                        continue
                elif not is_year and num_val <= 1:
                    continue

                avoid = {int(m[0].replace(",", "")) for m in NUMBER_RE.finditer(f"{body} {q_text}")}
                alt = _shift_number_same_length(gold, rng, avoid)
                if alt is None:
                    continue
                target = {
                    "kind": "year" if is_year else "integer",
                    "edits": [(a, b, alt)],
                    "old": gold,
                    "new": alt,
                    "spans": [(a, b)],
                }

            if target is None:
                continue

            ctrl_edits = _find_irrelevant_control(
                body, q_text, target, source, rng, strict_screen=strict_screen
            )
            if ctrl_edits is None:
                continue

            edited_body = _apply_span_edits(body, target["edits"])
            irrelevant_body = _apply_span_edits(body, ctrl_edits)
            if strict_screen:
                bodies = [body, edited_body, irrelevant_body]
                changes = [sum(a != b for a, b in zip(body, other)) for other in bodies[1:]]
                if (len({len(b) for b in bodies}) != 1 or changes[0] != changes[1]
                        or not visible_edits(tokenizer, family, q_text, bodies)):
                    continue
            seen.add(component)
            pairs.append(
                {
                    "doc": rec["doc"],
                    "source": source,
                    "question_id": q["id"],
                    "question": q_text,
                    "kind": target["kind"],
                    "original_answer": target["old"],
                    "edited_answer": target["new"],
                    "original_body": body,
                    "edited_body": edited_body,
                    "irrelevant_body": irrelevant_body,
                }
            )
            break
        if max_pairs is not None and len(pairs) >= max_pairs:
            break

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct blind counterfactual evaluation pairs.")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more input public JSONL files (e.g. cross_domain.jsonl in_domain_val.jsonl).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output counterfactual JSONL.")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument(
        "--strict-paper-screen",
        action="store_true",
        help="Enable full corpus strict lexical/distance/CUAD-category screening rules.",
    )
    parser.add_argument("--tokenizer", help="Host tokenizer for strict 8K visibility checks.")
    parser.add_argument("--family", choices=("gemma2", "qwen3"), default="gemma2")
    args = parser.parse_args()
    tokenizer = None
    if args.strict_paper_screen:
        if not args.tokenizer:
            parser.error("--strict-paper-screen requires --tokenizer")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    records: list[dict[str, Any]] = []
    for path in args.input:
        with path.open(encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())

    pairs = build_counterfactual_pairs(
        records,
        seed=args.seed,
        max_pairs=args.max_pairs,
        strict_screen=args.strict_paper_screen,
        tokenizer=tokenizer,
        family=args.family,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in pairs:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[build_counterfactual] Generated {len(pairs)} counterfactual pairs -> {args.output}")


if __name__ == "__main__":
    main()
