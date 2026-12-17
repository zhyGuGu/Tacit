"""Outer-loop gradient stabilization for Tacit meta-training."""

from __future__ import annotations

from collections import deque
import math
import statistics
from typing import Any

import torch

from tacit.writer import TacitWriter


class PerLayerRelativeGradClipper:
    """Per-layer rolling-median relative gradient cap for A, B0, and eta."""

    def __init__(self, *, multiplier: float = 10.0, window: int = 200) -> None:
        if not math.isfinite(multiplier) or multiplier <= 0.0:
            raise ValueError(f"multiplier must be positive and finite, got {multiplier}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.multiplier = float(multiplier)
        self.window = int(window)
        self._history: deque[list[list[float]]] = deque(maxlen=self.window)

    def _measure_groups(self, writer: TacitWriter) -> tuple[list[list[torch.Tensor]], list[list[float]]]:
        steps = writer.keys_a.shape[0]
        layers = writer.keys_a.shape[1]
        grad_rows: list[list[torch.Tensor]] = []

        if writer.keys_a.grad is not None:
            for k in range(steps):
                grad_rows.append([writer.keys_a.grad[k, l] for l in range(layers)])
        if writer.init_content_b0.grad is not None:
            grad_rows.append([writer.init_content_b0.grad[l] for l in range(layers)])
        if writer.step_sizes.grad is not None:
            grad_rows.append([writer.step_sizes.grad[l] for l in range(layers)])

        norms: list[list[float]] = []
        for row in grad_rows:
            row_norms = [float(torch.linalg.vector_norm(g.detach().float()).item()) for g in row]
            if not all(math.isfinite(v) and v >= 0.0 for v in row_norms):
                raise ValueError("Non-finite outer gradient encountered before relative clipping")
            norms.append(row_norms)
        return grad_rows, norms

    def _compute_bounds(self, current: list[list[float]]) -> list[list[float]]:
        if len(self._history) < self.window:
            return [[self.multiplier * statistics.median(row)] * len(row) for row in current]
        return [
            [
                self.multiplier * statistics.median(prev[g][l] for prev in self._history)
                for l in range(len(row))
            ]
            for g, row in enumerate(current)
        ]

    @torch.no_grad()
    def apply(self, writer: TacitWriter) -> dict[str, Any]:
        grad_rows, current = self._measure_groups(writer)
        if not grad_rows:
            return {"clipped_slices": 0, "history_len": len(self._history)}
        if self._history and (
            len(self._history[0]) != len(current)
            or any(len(a) != len(b) for a, b in zip(self._history[0], current))
        ):
            self._history.clear()

        caps = self._compute_bounds(current)
        clipped = 0
        for row, limits, values in zip(grad_rows, caps, current):
            for grad, cap, norm in zip(row, limits, values):
                if cap > 0.0 and norm > cap:
                    grad.mul_(cap / norm)
                    clipped += 1
        self._history.append(current)
        return {"clipped_slices": clipped, "history_len": len(self._history)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "multiplier": self.multiplier,
            "window": self.window,
            "history": [[[float(v) for v in row] for row in snap] for snap in self._history],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._history = deque(
            [[[float(v) for v in row] for row in snap] for snap in state.get("history", [])],
            maxlen=self.window,
        )


def writer_gradient_groups(writer: TacitWriter) -> dict[str, list[torch.nn.Parameter]]:
    return {
        "A": [writer.keys_a],
        "B0": [writer.init_content_b0],
        "eta": [writer.step_sizes],
        "phi": [writer.whitening_phi],
        "token_weight": list(writer.token_weight_mlp.parameters()),
    }


def clip_writer_gradient_groups(
    writer: TacitWriter,
    *,
    total_max_norm: float = 1.0,
) -> dict[str, float]:
    """Clip each of the five writer parameter groups independently to total_max_norm / sqrt(5)."""
    if not math.isfinite(total_max_norm) or total_max_norm <= 0.0:
        raise ValueError(f"total_max_norm must be positive and finite, got {total_max_norm}")
    groups = writer_gradient_groups(writer)
    per_group_limit = float(total_max_norm) / math.sqrt(len(groups))
    pre_norms: dict[str, float] = {}
    for name, params in groups.items():
        with_grads = [p for p in params if p.grad is not None]
        if not with_grads:
            pre_norms[name] = 0.0
            continue
        norm = torch.nn.utils.clip_grad_norm_(
            with_grads,
            max_norm=per_group_limit,
            error_if_nonfinite=True,
        )
        pre_norms[name] = float(norm)
    return pre_norms
