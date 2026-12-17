"""Fourier tools for functions on the integers mod p.

A function on Z_p (one row per residue) is split into a constant part and one 2-D part for each
frequency k = 1 .. (p-1)/2, spanned by cos(2*pi*k*x/p) and sin(2*pi*k*x/p).
"""
from __future__ import annotations

import math

import torch


def fourier_basis(p: int) -> tuple[torch.Tensor, list[str]]:
    """Orthonormal basis as rows of a (p, p) matrix: [const, cos1, sin1, cos2, sin2, ...]. p must be odd."""
    if p % 2 == 0:
        raise ValueError("p must be odd")
    x = torch.arange(p, dtype=torch.float64)
    rows, names = [torch.ones(p, dtype=torch.float64)], ["const"]
    for k in range(1, (p - 1) // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p))
        rows.append(torch.sin(2 * math.pi * k * x / p))
        names += [f"cos{k}", f"sin{k}"]
    B = torch.stack(rows)
    B = B / B.norm(dim=1, keepdim=True)
    return B, names


def frequency_energy(W: torch.Tensor) -> torch.Tensor:
    """W: (p, D), one row per residue. Returns (n_freq,) energy per non-constant frequency (sum of squares)."""
    p = W.shape[0]
    B, _ = fourier_basis(p)
    C = B @ W.detach().cpu().double()  # (p, D) coefficients; on CPU so GPU runs work too
    nonconst = C[1:] ** 2
    return nonconst.view(-1, 2, W.shape[1]).sum(dim=(1, 2))  # pairs (cos k, sin k)


def participation_ratio(energy: torch.Tensor) -> float:
    """Effective number of frequencies in use: (sum e)^2 / sum e^2. Equals n if energy is spread over n equal parts."""
    e = energy.double()
    return float(e.sum() ** 2 / (e ** 2).sum())


def key_frequencies(energy: torch.Tensor, cover: float = 0.9) -> list[int]:
    """Smallest set of frequencies (1-based k) whose energy covers `cover` of the non-constant total."""
    order = torch.argsort(energy, descending=True)
    total = float(energy.sum())
    keep, acc = [], 0.0
    for idx in order.tolist():
        keep.append(idx + 1)
        acc += float(energy[idx])
        if acc >= cover * total:
            break
    return sorted(keep)


def projector(p: int, freqs: list[int], include_const: bool = True) -> torch.Tensor:
    """(p, p) matrix that projects a function on Z_p onto the given frequencies (and the constant)."""
    B, _ = fourier_basis(p)
    idx = [0] if include_const else []
    for k in freqs:
        idx += [2 * k - 1, 2 * k]
    Bs = B[idx]
    return Bs.T @ Bs


def logit_formula_r2(logits: torch.Tensor, p: int, freqs: list[int]) -> float:
    """How much of the logit table is explained by sum_k alpha_k * cos(2*pi*k*(a + b - c)/p).

    logits: (p*p, p) for all pairs in the order of data.all_pairs. Each row is centred first (softmax
    ignores a per-row constant). Fits one alpha per frequency by least squares; returns R^2.
    """
    L = logits.detach().cpu().double()
    L = L - L.mean(dim=1, keepdim=True)
    a = torch.arange(p).repeat_interleave(p).double()
    b = torch.arange(p).repeat(p).double()
    c = torch.arange(p).double()
    s = (a + b)[:, None] - c[None, :]
    feats = torch.stack([torch.cos(2 * math.pi * k * s / p).reshape(-1) for k in freqs], dim=1)
    y = L.reshape(-1)
    coef = torch.linalg.lstsq(feats, y[:, None]).solution
    resid = y - (feats @ coef).squeeze(1)
    return float(1 - (resid ** 2).sum() / (y ** 2).sum())
