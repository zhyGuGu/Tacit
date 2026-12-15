"""Sequential multi-document writing with zero-retraining RMS damping (Section 5.5, App. F)."""

from __future__ import annotations

import math
from typing import Sequence
import torch

from tacit.compiler import TacitCompiler
from tacit.host import AdapterState


def rms_damped_merge(
    accumulated_delta: torch.Tensor | None,
    new_increment: torch.Tensor,
    alpha: float = 0.80,
) -> torch.Tensor:
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
    if accumulated_delta is None:
        return new_increment.clone()
    beta = math.sqrt(1.0 - alpha * alpha)
    return alpha * accumulated_delta + beta * new_increment


@torch.no_grad()
def compile_multi_document(
    compiler: TacitCompiler,
    documents: Sequence[str],
    *,
    mode: str = "rms_damped",
    alpha: float = 0.80,
) -> AdapterState:
    if not documents:
        raise ValueError("documents must be non-empty.")
    if mode not in ("rms_damped", "sequential", "average"):
        raise ValueError(f"Unsupported multi-document mode: {mode}")

    b0 = compiler.writer.init_content_b0.detach()
    read_key = compiler.writer.read_key.detach()

    if mode == "average":
        increments = []
        for doc in documents:
            state = compiler.compile_document(doc)
            increments.append(state.content_b - b0)
        mean_delta = torch.stack(increments, dim=0).mean(dim=0)
        return AdapterState(key_a=read_key, content_b=b0 + mean_delta)

    delta_acc: torch.Tensor | None = None
    for doc in documents:
        state = compiler.compile_document(doc, prior_delta_b=delta_acc)
        increment = state.content_b - b0
        if mode == "rms_damped":
            delta_acc = rms_damped_merge(delta_acc, increment, alpha=alpha)
        else:
            delta_acc = increment if delta_acc is None else (delta_acc + increment)

    assert delta_acc is not None
    return AdapterState(key_a=read_key, content_b=b0 + delta_acc)
