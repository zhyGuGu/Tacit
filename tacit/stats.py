"""Paired statistical testing: document-clustered bootstrap, sign-flip permutation, Holm-Bonferroni."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence
import numpy as np


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_clustered_test(
    deltas: Sequence[float],
    clusters: Sequence[str] | None = None,
    *,
    n_resamples: int = 10000,
    seed: int = 20261201,
) -> dict[str, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("deltas must be a non-empty 1D sequence.")

    if clusters is None:
        totals = arr.copy()
        counts = np.ones(len(arr), dtype=np.float64)
    else:
        if len(clusters) != len(arr):
            raise ValueError("clusters and deltas must have equal length.")
        grouped: dict[str, list[float]] = defaultdict(list)
        for cid, val in zip(clusters, arr):
            grouped[str(cid)].append(float(val))
        totals = np.array([sum(v) for v in grouped.values()], dtype=np.float64)
        counts = np.array([len(v) for v in grouped.values()], dtype=np.float64)

    n_units = len(totals)
    observed = float(totals.sum() / counts.sum())
    rng = np.random.default_rng(seed)

    boot = np.empty(n_resamples, dtype=np.float64)
    chunk = 256
    for left in range(0, n_resamples, chunk):
        right = min(left + chunk, n_resamples)
        idx = rng.integers(0, n_units, size=(right - left, n_units))
        boot[left:right] = totals[idx].sum(axis=1) / counts[idx].sum(axis=1)

    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    extreme = 0
    total_count = float(counts.sum())
    abs_obs = abs(observed)
    for left in range(0, n_resamples, chunk):
        right = min(left + chunk, n_resamples)
        signs = rng.choice([-1.0, 1.0], size=(right - left, n_units))
        perm_means = (signs * totals[None, :]).sum(axis=1) / total_count
        extreme += int(np.sum(np.abs(perm_means) >= abs_obs - 1.0e-12))

    p_value = (extreme + 1.0) / (n_resamples + 1.0)
    return {
        "mean": observed,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
    }
