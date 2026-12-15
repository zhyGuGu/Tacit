"""FP32 trace-normalized damped key-space whitening and spectral diagnostics."""

from __future__ import annotations

import numpy as np
import torch


def whitening_strength(phi: torch.Tensor, gamma_max: float = 6.0) -> torch.Tensor:
    return gamma_max * torch.sigmoid(phi.float())


def normalize_gram(gram: torch.Tensor, trace_eps: float = 1.0e-6) -> torch.Tensor:
    c = gram.float()
    sym = 0.5 * (c + c.transpose(-1, -2))
    rank = sym.shape[-1]
    trace = sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    return sym * (rank / (trace + trace_eps))


def damped_whiten(
    raw_grad: torch.Tensor,
    gram: torch.Tensor,
    phi: torch.Tensor,
    *,
    gamma_max: float = 6.0,
    trace_eps: float = 1.0e-6,
) -> torch.Tensor:
    with torch.autocast(device_type=raw_grad.device.type, enabled=False):
        g = raw_grad.float()
        c_tilde = normalize_gram(gram, trace_eps=trace_eps)
        gamma = whitening_strength(phi, gamma_max=gamma_max)
        while gamma.ndim < c_tilde.ndim:
            gamma = gamma.unsqueeze(-1)
        rank = c_tilde.shape[-1]
        eye = torch.eye(rank, device=g.device, dtype=torch.float32)
        system = eye + gamma * c_tilde
        solved = torch.linalg.solve(system, g.transpose(-1, -2)).transpose(-1, -2)
        return (1.0 + gamma) * solved


def spectrum_diagnostics(
    gram_np: np.ndarray,
    gamma: float,
    trace_eps: float = 1.0e-6,
) -> dict[str, float | int | None]:
    c = np.asarray(gram_np, dtype=np.float64)
    sym = 0.5 * (c + c.T)
    rank = sym.shape[-1]
    c_tilde = sym * (rank / (np.trace(sym) + trace_eps))
    eigs_before = np.maximum(np.linalg.eigvalsh(c_tilde), 0.0)
    denom = 1.0 + float(gamma) * eigs_before
    eigs_after = eigs_before / (denom ** 2)
    rtol = rank * float(np.finfo(np.float32).eps)

    def _stats(vals: np.ndarray) -> tuple[float | None, int, float]:
        hi = float(vals.max())
        lo = float(vals.min())
        num_rank = int(np.sum(vals > hi * rtol))
        cond = float(hi / lo) if (num_rank == rank and lo > 0.0) else None
        total = float(vals.sum())
        if total <= 0.0:
            eff_rank = 0.0
        else:
            p = vals / total
            entropy = -float(np.sum(p * np.log(np.maximum(p, np.finfo(np.float64).tiny))))
            eff_rank = float(np.exp(entropy))
        return cond, num_rank, eff_rank

    cond_b, nrank_b, erank_b = _stats(eigs_before)
    cond_a, nrank_a, erank_a = _stats(eigs_after)
    return {
        "condition_before": cond_b,
        "condition_after": cond_a,
        "numerical_rank_before": nrank_b,
        "numerical_rank_after": nrank_a,
        "effective_rank_before": erank_b,
        "effective_rank_after": erank_a,
    }
