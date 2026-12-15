"""Closed-form bias-corrected Adam with relative stability constant (Eq. 8 & App. A.2)."""

from __future__ import annotations

import math
import torch


def closed_form_adam_step(
    content: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    step_size: torch.Tensor,
    step_index: int,
    *,
    beta1: float = 0.9,
    beta2: float = 0.95,
    weight_decay: float = 0.01,
    rel_eps: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if step_index < 1:
        raise ValueError(f"step_index must be >= 1, got {step_index}")

    g = grad.float()
    new_m = beta1 * m.float() + (1.0 - beta1) * g
    new_v = beta2 * v.float() + (1.0 - beta2) * g.square()

    pos = new_v > 0
    safe_v = torch.where(pos, new_v, torch.ones_like(new_v))
    root_v = torch.where(pos, torch.sqrt(safe_v), torch.zeros_like(new_v))

    bias_c1 = 1.0 - (beta1 ** step_index)
    bias_c2 = math.sqrt(1.0 - (beta2 ** step_index))

    rms = g.detach().square().mean(dim=(-2, -1), keepdim=True).sqrt()
    eps = rel_eps * rms
    denom = root_v / bias_c2 + eps
    denom = torch.where(denom > 0, denom, torch.ones_like(denom))

    eta = step_size.float()
    while eta.ndim < content.ndim:
        eta = eta.unsqueeze(-1)

    m_hat = new_m / bias_c1
    new_content = content.float() * (1.0 - eta * weight_decay) - eta * (m_hat / denom)
    return new_content, new_m, new_v
