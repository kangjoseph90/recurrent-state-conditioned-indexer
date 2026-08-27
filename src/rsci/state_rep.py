"""Phase 0.5 state representations.

Base statistic B(S): for each boundary GDN layer l and head h,
    key profile   kappa_lh(dk) = mean over value dim   (128,)
    value profile nu_lh(dv)    = mean over key dim     (128,)
    -> per layer/head vector (256,)
Profiles are stored offline (N, n_layers, H, 256) fp16 and every readout maps them to r:

  kind='mean'    : average over heads, concat layers            -> r_dim = n_layers * 256 (=2304)
                   (Phase 0-style phi(S), recomputed from the same cache tensors)
  kind='learned' : LayerNorm -> Linear(in->64) -> GELU -> Linear(64->256)
                   (in = n_layers * H * 256 = 36864 for the 0.8B boundary stack)
                   ~2.4M trainable parameters; reported explicitly.

The offline profile keeps far less than the raw state (9 x 16 x 128 x 128 fp32 ~= 9.4 MB/example)
while preserving the two marginal axes a linear readout was shown to decode in Phase 0
(identity attributes were decodable from exactly these pooled marginals).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def profiles_from_states(states: list[torch.Tensor]) -> torch.Tensor:
    """states: list of (B, H, dk, dv) boundary GDN states (any float dtype).
    Returns (B, n_layers, H, dk+dv) float32 profiles."""
    feats = []
    for s in states:
        s = s.float()
        feats.append(torch.cat([s.mean(dim=-1), s.mean(dim=-2)], dim=-1))  # (B,H,dk+dv)
    return torch.stack(feats, dim=1)


def phi_mean_from_profiles(profiles: torch.Tensor) -> torch.Tensor:
    """(B, L, H, D) -> (B, L*D): Phase 0-style mean-pooled phi(S)."""
    return profiles.mean(dim=2).flatten(1)


class StateEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 256, bottleneck: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, bottleneck)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(bottleneck, out_dim)

    def forward(self, profiles_flat: torch.Tensor) -> torch.Tensor:
        """profiles_flat: (B, n_layers*H*D) -> r (B, out_dim)."""
        return self.fc2(self.act(self.fc1(self.norm(profiles_flat))))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
