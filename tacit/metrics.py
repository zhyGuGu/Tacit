"""Evaluation metrics: SQuAD F1, LongBench F1, Binding, and Protection (Section 4.1 & App. D)."""

from __future__ import annotations

from collections import Counter
import re
import string
from typing import Iterable, Sequence

import numpy as np

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    s = text.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    return _overlap_f1(normalize_answer(prediction).split(), normalize_answer(ground_truth).split(), 100.0)


def _overlap_f1(pred_tokens: list[str], gold_tokens: list[str], empty: float) -> float:
    if not pred_tokens and not gold_tokens:
        return empty
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 100.0 * (2.0 * precision * recall) / (precision + recall)


def max_over_ground_truths(prediction: str, ground_truths: Sequence[str]) -> float:
    if not ground_truths:
        return 0.0
    return max(token_f1(prediction, gt) for gt in ground_truths)


def exact_match(prediction: str, ground_truths: Sequence[str]) -> float:
    norm_pred = normalize_answer(prediction)
    return 100.0 if any(norm_pred == normalize_answer(gt) for gt in ground_truths) else 0.0


def summarize_panel_scores(
    correct_scores: Sequence[float],
    mismatched_scores: Sequence[float],
    protection_scores: Sequence[float] | None = None,
) -> dict[str, float | None]:
    if len(correct_scores) != len(mismatched_scores):
        raise ValueError("correct_scores and mismatched_scores must have equal length.")
    c = np.asarray(correct_scores, dtype=np.float64)
    m = np.asarray(mismatched_scores, dtype=np.float64)
    correct_mean = float(c.mean()) if len(c) else 0.0
    mismatched_mean = float(m.mean()) if len(m) else 0.0
    binding_mean = float((c - m).mean()) if len(c) else 0.0
    prot_mean = (
        float(np.asarray(protection_scores, dtype=np.float64).mean())
        if protection_scores is not None and len(protection_scores) > 0
        else None
    )
    return {
        "correct_f1": correct_mean,
        "mismatched_f1": mismatched_mean,
        "binding": binding_mean,
        "protection": prot_mean,
    }


def equal_weight_macro_average(source_metrics: Iterable[dict[str, float | None]]) -> dict[str, float | None]:
    rows = list(source_metrics)
    if not rows:
        raise ValueError("source_metrics must be non-empty.")
    out: dict[str, float | None] = {}
    for key in ("correct_f1", "mismatched_f1", "binding", "protection"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else None
    return out


_QA_INVISIBLE = re.compile(r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_QA_SEPARATORS = str.maketrans({c: " " for c in string.punctuation + "–—“”«»„‘’ʼ…"})


def _qa_words(text: str) -> list[str]:
    text = _QA_INVISIBLE.sub("", text).lower().translate(_QA_SEPARATORS)
    return _ARTICLES_RE.sub(" ", text).split()


def qa_word_f1(prediction: str, ground_truths: Sequence[str]) -> float:
    """Word F1 for the frozen QA protocol. Punctuation separates words."""
    pred = _qa_words(prediction)
    return max((_overlap_f1(pred, _qa_words(gold), 0.0) for gold in ground_truths), default=0.0)
