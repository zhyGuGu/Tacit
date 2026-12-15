"""Closed-form O(d) RMSNorm vector-Jacobian product and logit soft-capping."""

from __future__ import annotations

from typing import Optional
import torch


def rmsnorm_scale(weight: torch.Tensor, unit_offset: bool) -> torch.Tensor:
    w = weight.float()
    return (1.0 + w) if unit_offset else w


def rmsnorm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    unit_offset: bool = False,
) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    g = rmsnorm_scale(weight, unit_offset)
    return (xf * inv_rms * g).to(x.dtype)


def rmsnorm_vjp(
    x: torch.Tensor,
    v: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    unit_offset: bool = False,
) -> torch.Tensor:
    xf = x.float()
    g = rmsnorm_scale(weight, unit_offset)
    v_scaled = v.float() * g
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    dot_mean = (xf * v_scaled).mean(dim=-1, keepdim=True)
    return inv_rms * v_scaled - xf * dot_mean * inv_rms.pow(3)


def softcap_error_factor(
    raw_logits: torch.Tensor,
    cap: Optional[float],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if cap is None:
        return raw_logits, None
    t = torch.tanh(raw_logits.float() / cap)
    capped = t * cap
    deriv = 1.0 - t.square()
    return capped, deriv
