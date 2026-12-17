"""Modular arithmetic dataset: every pair (a, b) with a, b in [0, p), label (a op b) mod p.

The input sequence is [a, b, EQ] where EQ = p is an extra token. The model predicts the label
at the EQ position. The split is a fixed random permutation of all p*p pairs, so a seed fully
decides which pairs are used for training.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

OPS = {
    "add": lambda a, b, p: (a + b) % p,
    "sub": lambda a, b, p: (a - b) % p,
    # a^2 + ab + b^2 is a harder, still symmetric task used for the "other operation" check
    "quad": lambda a, b, p: (a * a + a * b + b * b) % p,
}


@dataclass
class Split:
    p: int
    op: str
    x_train: torch.Tensor  # (n_train, 3) long
    y_train: torch.Tensor  # (n_train,) long
    x_test: torch.Tensor
    y_test: torch.Tensor
    train_mask: torch.Tensor  # (p, p) bool, True where (a, b) is a training pair


def all_pairs(p: int, op: str = "add") -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    x = torch.stack([a, b, eq], dim=1)
    y = OPS[op](a, b, p)
    return x, y


def make_split(p: int, frac_train: float, seed: int, op: str = "add") -> Split:
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}; choose from {sorted(OPS)}")
    if not 0.0 < frac_train < 1.0:
        raise ValueError("frac_train must be between 0 and 1")
    x, y = all_pairs(p, op)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(round(frac_train * p * p))
    tr, te = perm[:n_train], perm[n_train:]
    mask = torch.zeros(p * p, dtype=torch.bool)
    mask[tr] = True
    return Split(p, op, x[tr], y[tr], x[te], y[te], mask.view(p, p))
