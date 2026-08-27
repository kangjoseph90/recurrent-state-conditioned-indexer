"""Frozen-model loading utilities.

Loads the composite Qwen3.5-0.8B-Base checkpoint and returns only the frozen text stack
(``Qwen3_5TextModel``), freeing the vision tower / lm_head / MTP weights. No fork of the
modeling code is needed: states are read from the ``DynamicCache`` after each forward segment.
"""

from __future__ import annotations

import gc

import torch
from transformers import Qwen3_5ForConditionalGeneration


def load_frozen_text_model(model_dir: str, device: str = "cpu", dtype: torch.dtype | None = None):
    if dtype is None:
        # bf16 everywhere by default: matches the GPU path and is ~2x faster on modern CPUs.
        dtype = torch.bfloat16
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=dtype)
    lm = model.model.language_model  # Qwen3_5TextModel
    # Drop everything but the text stack so memory is not wasted.
    model.model.visual = None
    model.lm_head = None
    del model
    gc.collect()
    lm = lm.to(device).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def linear_layer_indices(config) -> list[int]:
    return [i for i, t in enumerate(config.layer_types) if t == "linear_attention"]


@torch.inference_mode()
def phi(states: list[torch.Tensor]) -> torch.Tensor:
    """Parameter-free compact state representation r = phi(S).

    For each GDN layer S in (B, H, dk, dv):
      key-profile   = mean over (heads, dv) -> (dk,)   aggregate key occupancy
      value-profile = mean over (heads, dk) -> (dv,)   content readable by a uniform query
    Returns (B, n_linear_layers * (dk + dv)); 4608 for the 0.8B model.
    """
    feats = []
    for s in states:
        s = s.float()
        feats.append(torch.cat([s.mean(dim=(1, 3)), s.mean(dim=(1, 2))], dim=-1))
    return torch.cat(feats, dim=-1)
