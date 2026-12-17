"""Tests of the mechanism a trained model uses, and error analysis.

All ablations change the embedding matrix W_E only (rows 0..p-1, the number tokens) and leave every
other weight alone, then re-measure accuracy and loss on the held-out pairs.
"""
from __future__ import annotations

import math
import random

import torch

from .data import Split, all_pairs
from .fourier import fourier_basis, frequency_energy, key_frequencies, logit_formula_r2, participation_ratio, projector
from .train import loss_fn


@torch.no_grad()
def eval_with_embedding(model, W_num: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Evaluate with rows 0..p-1 of W_E replaced by W_num (the '=' token row is kept)."""
    W = model.W_E.detach().clone()
    W[: W_num.shape[0]] = W_num.to(W.dtype)
    logits = model(x, embed_override=W)
    return {"loss": float(loss_fn(logits, y)), "acc": float((logits.argmax(-1) == y).float().mean())}


def project_embedding(model, p: int, freqs: list[int], keep: bool) -> torch.Tensor:
    """keep=True: keep only the constant and `freqs`. keep=False: remove `freqs`, keep everything else."""
    W = model.W_E.detach()[:p].double()
    P = projector(p, freqs, include_const=True)
    if keep:
        return (P @ W).float()
    Pk = P - projector(p, [], include_const=True)  # the given frequencies without the constant
    return (W - Pk @ W).float()


@torch.no_grad()
def neuron_frequency_purity(model, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For each MLP neuron at the '=' position, find the single frequency k that explains most of the
    neuron's activation over the (a, b) grid, using only the 2-D Fourier terms built from frequency k
    (k in a, k in b, or both). Returns (best_k, fraction of non-constant variance it explains)."""
    x, _ = all_pairs(p)
    _, cache = model(x, return_cache=True)
    N = cache["neurons"].double().T.reshape(-1, p, p)  # (M, p, p) activation as a function of (a, b)
    B, _ = fourier_basis(p)
    C = torch.einsum("ia,mab,jb->mij", B, N, B)  # 2-D Fourier coefficients
    E = C ** 2
    E[:, 0, 0] = 0.0
    total = E.sum(dim=(1, 2)).clamp_min(1e-30)
    nfreq = (p - 1) // 2
    best_k = torch.zeros(N.shape[0], dtype=torch.long)
    best_frac = torch.zeros(N.shape[0], dtype=torch.float64)
    for k in range(1, nfreq + 1):
        idx = torch.tensor([0, 2 * k - 1, 2 * k])
        ek = E[:, idx][:, :, idx].sum(dim=(1, 2)) / total
        better = ek > best_frac
        best_frac = torch.where(better, ek, best_frac)
        best_k = torch.where(better, torch.full_like(best_k, k), best_k)
    return best_k, best_frac


@torch.no_grad()
def mechanism_report(model, split: Split, seed: int = 0, cover: float = 0.9) -> dict:
    p = split.p
    energy = frequency_energy(model.W_E[:p])
    keys = key_frequencies(energy, cover)
    rng = random.Random(seed)
    others = [k for k in range(1, (p - 1) // 2 + 1) if k not in keys]
    n_rand = min(len(keys), len(others))  # an untrained model can spread over almost every frequency
    rand_sets = [sorted(rng.sample(others, n_rand)) for _ in range(5)] if n_rand else []
    xte, yte = split.x_test, split.y_test
    xtr, ytr = split.x_train, split.y_train
    base = eval_with_embedding(model, model.W_E[:p], xte, yte)
    keep = eval_with_embedding(model, project_embedding(model, p, keys, keep=True), xte, yte)
    remove = eval_with_embedding(model, project_embedding(model, p, keys, keep=False), xte, yte)
    rand_keep = [eval_with_embedding(model, project_embedding(model, p, s, keep=True), xte, yte) for s in rand_sets]
    rand_remove = [eval_with_embedding(model, project_embedding(model, p, s, keep=False), xte, yte) for s in rand_sets]
    x_all, _ = all_pairs(p)
    logits = model(x_all)
    r2_keys = logit_formula_r2(logits, p, keys)
    r2_rand = [logit_formula_r2(logits, p, s) for s in rand_sets]
    best_k, purity = neuron_frequency_purity(model, p)
    alive = purity > 0
    in_keys = torch.tensor([int(k) in keys for k in best_k.tolist()])
    return {
        "p": p,
        "key_frequencies": keys,
        "key_cover": cover,
        "energy_fraction_in_keys": float(energy[[k - 1 for k in keys]].sum() / energy.sum()),
        "embedding_participation_ratio": participation_ratio(energy),
        "energy_per_frequency": [float(e) for e in energy],
        "test_full": base,
        "test_keep_only_keys": keep,
        "test_remove_keys": remove,
        "random_sets": rand_sets,
        "test_keep_only_random_same_count": rand_keep,
        "test_remove_random_same_count": rand_remove,
        "logit_formula_r2_keys": r2_keys,
        "logit_formula_r2_random_same_count": r2_rand,
        "neurons_total": int(best_k.numel()),
        "neurons_dead": int((~alive).sum()),
        "neuron_purity_median": float(purity[alive].median()),
        "neurons_purity_over_0.8": int((purity > 0.8).sum()),
        "neurons_best_freq_in_keys": int((in_keys & alive).sum()),
        "neuron_count_per_key_frequency": {int(k): int(((best_k == k) & alive).sum()) for k in keys},
    }


@torch.no_grad()
def error_offsets(model, split: Split) -> dict:
    """For wrong test answers: how far is the predicted answer from the true one, as (pred - true) mod p?"""
    logits = model(split.x_test)
    pred = logits.argmax(-1)
    wrong = pred != split.y_test
    off = (pred[wrong] - split.y_test[wrong]) % split.p
    counts = torch.bincount(off, minlength=split.p)
    return {"n_wrong": int(wrong.sum()), "n_test": int(len(wrong)), "offset_counts": counts.tolist()}


def offset_signature(offset_counts: list[int], p: int, freqs: list[int]) -> float:
    """Mean of sum_k cos(2*pi*k*d/p) over error offsets d, divided by len(freqs). 1.0 would mean every error
    lands on an answer the key frequencies cannot tell apart from the true one; about 0 means no relation."""
    num, n = 0.0, 0
    for d, c in enumerate(offset_counts):
        if c:
            num += c * sum(math.cos(2 * math.pi * k * d / p) for k in freqs)
            n += c
    return num / (n * len(freqs)) if n else float("nan")
