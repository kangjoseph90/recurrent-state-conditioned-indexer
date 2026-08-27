"""Retrieval probe heads (frozen backbone; only these train).

All variants share the same trainable block-key encoder g(.) applied to the frozen mean-pooled
block hidden states, and rank candidate historical blocks by cosine similarity in R^D
(D = ``retrieval_dim`` for every variant, identical top-k budgets).

Variants
  H    q = f(h)                     hidden-only baseline
  H+   q = f_wide(h)                hidden-only, width-matched to HS parameter count
  S    q = f(r)                     state-only
  HS   q = f([h ; r])               hidden + state concat
  HG   q_h = f_h(h), q_s = f_s(r), g = sigmoid(f_g([h ; r])),  q = (1-g) * q_h + g * q_s

The last block of each sequence is the query block and is excluded from the candidate set
(see train_eval); candidates are blocks 0..n-2 and the target index is unchanged because
target/cue/preamble blocks always precede the query block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("H", "H+", "S", "HS", "HG")


class BlockEncoder(nn.Module):
    """Shared, trainable projection of frozen block-end hidden states -> block keys."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):  # x: (..., in_dim)
        return F.normalize(self.proj(self.norm(x)), dim=-1)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(self.norm(x)), dim=-1)


class GatedHead(nn.Module):
    def __init__(self, h_dim: int, r_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.norm_h = nn.LayerNorm(h_dim)
        self.norm_r = nn.LayerNorm(r_dim)
        self.f_h = nn.Linear(h_dim, out_dim)
        self.f_s = nn.Linear(r_dim, out_dim)
        self.f_g = nn.Linear(h_dim + r_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, r):
        q_h = self.f_h(self.norm_h(h))
        q_s = self.f_s(self.norm_r(r))
        g = torch.sigmoid(self.f_g(self.drop(torch.cat([self.norm_h(h), self.norm_r(r)], dim=-1))))
        return F.normalize((1 - g) * q_h + g * q_s, dim=-1)


class Probe(nn.Module):
    """Query encoder (variant-specific) + shared block encoder."""

    def __init__(self, variant: str, h_dim: int, r_dim: int, out_dim: int = 256,
                 hidden_mult: int = 2):
        super().__init__()
        self.variant = variant
        self.block_encoder = BlockEncoder(h_dim, out_dim)
        hd = out_dim * hidden_mult
        if variant == "H":
            self.head = MLPHead(h_dim, out_dim, hd)
        elif variant == "H+":
            self.head = MLPHead(h_dim, out_dim, _matched_width(h_dim, out_dim, hd, r_dim))
        elif variant == "S":
            self.head = MLPHead(r_dim, out_dim, hd)
        elif variant == "HS":
            self.head = MLPHead(h_dim + r_dim, out_dim, hd)
        elif variant == "HG":
            self.head = GatedHead(h_dim, r_dim, out_dim)
        else:
            raise ValueError(variant)

    def forward(self, blocks_h: torch.Tensor, q_h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """blocks_h (B, n_cand, h_dim); q_h (B, h_dim); r (B, r_dim) -> scores (B, n_cand)."""
        keys = self.block_encoder(blocks_h)                      # (B, n_cand, D)
        if self.variant == "HG":
            q = self.head(q_h, r)                                # (B, D)
        else:
            src = {"H": q_h, "H+": q_h, "S": r, "HS": torch.cat([q_h, r], dim=-1)}[self.variant]
            q = self.head(src)
        return torch.einsum("bd,bnd->bn", q, keys)

    def query_params(self) -> int:
        return sum(p.numel() for p in self.head.parameters())

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _mlp_params(in_dim: int, out_dim: int, hidden_dim: int) -> int:
    ln = 2 * in_dim
    l1 = in_dim * hidden_dim + hidden_dim
    l2 = hidden_dim * out_dim + out_dim
    return ln + l1 + l2


def _matched_width(h_dim: int, out_dim: int, hs_hidden: int, r_dim: int) -> int:
    """Hidden width for the H+ MLP so its parameter count matches the HS probe (query head only)."""
    target = _mlp_params(h_dim + r_dim, out_dim, hs_hidden)
    # solve h_dim*W + W + W*out_dim + out_dim + 2*h_dim = target
    w = (target - out_dim - 2 * h_dim) / (h_dim + out_dim + 1)
    return max(1, round(w))
