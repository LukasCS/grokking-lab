"""A one-layer transformer with no LayerNorm, written out by hand so every weight is easy to inspect.

Shape names: B batch, T sequence (3), D model width, H heads, K head width, M MLP width, V vocab (p + 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    p: int = 97
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    seq_len: int = 3


class OneLayerTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, H, M, V = cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.p + 1
        K = D // H
        assert K * H == D, "d_model must divide by n_heads"
        self.W_E = nn.Parameter(torch.randn(V, D) / math.sqrt(D))
        self.W_pos = nn.Parameter(torch.randn(cfg.seq_len, D) / math.sqrt(D))
        self.W_Q = nn.Parameter(torch.randn(H, D, K) / math.sqrt(D))
        self.W_K = nn.Parameter(torch.randn(H, D, K) / math.sqrt(D))
        self.W_V = nn.Parameter(torch.randn(H, D, K) / math.sqrt(D))
        self.W_O = nn.Parameter(torch.randn(H, K, D) / math.sqrt(D))
        self.W_in = nn.Parameter(torch.randn(D, M) / math.sqrt(D))
        self.b_in = nn.Parameter(torch.zeros(M))
        self.W_out = nn.Parameter(torch.randn(M, D) / math.sqrt(M))
        self.b_out = nn.Parameter(torch.zeros(D))
        self.W_U = nn.Parameter(torch.randn(D, cfg.p) / math.sqrt(D))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_E[x] + self.W_pos

    def forward(self, x: torch.Tensor, return_cache: bool = False, embed_override: torch.Tensor | None = None):
        """x: (B, T) token ids. Returns logits (B, p) read at the last position.

        With one layer, only the last position's query, attention output and MLP affect the logits, so
        only those are computed (the result is identical to running every position under a causal mask).
        embed_override: optional (V, D) matrix used in place of W_E (for ablation experiments).
        """
        H, D = self.cfg.n_heads, self.cfg.d_model
        K = D // H
        W_E = self.W_E if embed_override is None else embed_override
        # one-hot matmul instead of indexing: same result, much faster backward pass on CPU
        resid = torch.nn.functional.one_hot(x, W_E.shape[0]).to(W_E.dtype) @ W_E + self.W_pos  # (B, T, D)
        last = resid[:, -1]  # (B, D)
        q = (last @ self.W_Q.permute(1, 0, 2).reshape(D, H * K)).view(-1, H, K)  # (B, H, K)
        k = (resid @ self.W_K.permute(1, 0, 2).reshape(D, H * K)).view(*resid.shape[:2], H, K)  # (B, T, H, K)
        v = (resid @ self.W_V.permute(1, 0, 2).reshape(D, H * K)).view(*resid.shape[:2], H, K)
        scores = (k * q[:, None]).sum(-1) / math.sqrt(K)  # (B, T, H)
        attn = scores.softmax(dim=1)
        z = (attn[..., None] * v).sum(1)  # (B, H, K)
        last = last + z.reshape(-1, H * K) @ self.W_O.reshape(H * K, D)
        neurons = torch.relu(last @ self.W_in + self.b_in)  # (B, M)
        last = last + neurons @ self.W_out + self.b_out
        logits = last @ self.W_U  # (B, p)
        if return_cache:
            return logits, {"attn": attn, "neurons": neurons, "resid_final": last}
        return logits


class OneHotMLP(nn.Module):
    """Baseline: a two-layer MLP on the concatenated one-hot encodings of a and b."""

    def __init__(self, p: int, hidden: int = 512):
        super().__init__()
        self.p = p
        self.emb_a = nn.Parameter(torch.randn(p, hidden) / math.sqrt(2 * p))
        self.emb_b = nn.Parameter(torch.randn(p, hidden) / math.sqrt(2 * p))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, p) / math.sqrt(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        oh = torch.nn.functional.one_hot(x[:, :2], self.p).to(self.emb_a.dtype)
        h = torch.relu(oh[:, 0] @ self.emb_a + oh[:, 1] @ self.emb_b + self.b1)
        return h @ self.W2


def param_norm(model: nn.Module) -> float:
    return math.sqrt(sum(float((p.detach() ** 2).sum()) for p in model.parameters()))
