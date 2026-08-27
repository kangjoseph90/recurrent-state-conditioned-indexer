"""Frozen-model feature extraction.

For each example (all blocks + trailing query sentence) we run the frozen text model with a
``DynamicCache`` in segments and snapshot, at the query position:

  h      final-normed hidden state at the last query token  (hidden_size,)
  r      phi(S) over all 18 GDN layers                       (4608,)
  r_stale  phi(S_{t-delta}) for stale-state controls          (n_deltas, 4608)  [val/test only]
  blocks_h mean over tokens of the final-normed hidden state per block
          (n_blocks, hidden_size) — mean-pooling (not block-end) so the key retains
          facts that appear mid-block

The query sentence is the last sentence of the last block, so the query position is always the
final token of the sequence and batching is exact. Snapshots are cloned off the cache (the cache
updates recurrent states in-place) and moved to CPU immediately.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .config import BLOCK_TOKENS, STALE_BLOCK_DELTAS, Preset, paths_for
from .model_load import linear_layer_indices, phi


def _snapshot_r(cache, lin_idx, device) -> torch.Tensor:
    states = [cache.layers[i].recurrent_states[0].detach() for i in lin_idx]
    return phi(states).to("cpu", torch.float32)


@torch.inference_mode()
def extract_split(preset: Preset, task: str, split: str, lm, device: str, batch_size: int,
                  stale: bool, log_every: int = 20) -> dict:
    cfg = lm.config
    lin_idx = linear_layer_indices(cfg)
    hidden = cfg.hidden_size
    p = paths_for(preset, task, split)
    data = np.load(p["tokens"])
    ids_all, target_all = data["ids"].reshape(data["ids"].shape[0], -1), data["target"]
    N, n_blocks, bt = data["ids"].shape
    T = n_blocks * bt
    assert bt == BLOCK_TOKENS

    # stale deltas that fit inside this context length
    deltas_blocks = STALE_BLOCK_DELTAS if stale else []
    deltas_tokens = [d * BLOCK_TOKENS for d in deltas_blocks if d * BLOCK_TOKENS < T]
    snap_bounds = sorted({T - d for d in deltas_tokens} | {T})

    blocks_h = np.zeros((N, n_blocks, hidden), dtype=np.float16)
    q_h = np.zeros((N, hidden), dtype=np.float16)
    r_all = np.zeros((N, phi_dim(cfg)), dtype=np.float32)
    r_stale = np.zeros((N, len(deltas_tokens), phi_dim(cfg)), dtype=np.float32)

    t0, tokens_done = time.time(), 0
    for b0 in range(0, N, batch_size):
        ids = torch.from_numpy(ids_all[b0:b0 + batch_size].astype(np.int64)).to(device)
        B = ids.shape[0]
        cache = DynamicCache(config=cfg)
        pos = 0
        # block keys are mean-pooled over all tokens of the block (segments are block-aligned,
        # so every segment covers whole blocks and sums accumulate exactly)
        block_h_sum = torch.zeros(B, n_blocks, hidden, dtype=torch.float32, device=device)
        for e in snap_bounds:
            position_ids = torch.arange(pos, e, device=device)[None, :]
            out = lm(input_ids=ids[:, pos:e], past_key_values=cache, use_cache=True,
                     position_ids=position_ids)
            hseg = out.last_hidden_state.float()
            first_b, last_b = pos // BLOCK_TOKENS, e // BLOCK_TOKENS
            if last_b > first_b:
                seg_sums = hseg.reshape(B, last_b - first_b, BLOCK_TOKENS, hidden).sum(dim=2)
                block_h_sum[:, first_b:last_b] += seg_sums
            # snapshot phi(S) at this boundary
            r = _snapshot_r(cache, lin_idx, device)
            if e == T:
                r_all[b0:b0 + B] = r.numpy()
                q_h[b0:b0 + B] = hseg[:, -1].to(torch.float16).cpu().numpy()
            else:
                d = T - e
                r_stale[b0:b0 + B, deltas_tokens.index(d)] = r.numpy()
            pos = e
        blocks_h[b0:b0 + B] = (block_h_sum / BLOCK_TOKENS).to(torch.float16).cpu().numpy()
        tokens_done += B * T
        if (b0 // batch_size) % log_every == 0:
            dt = time.time() - t0
            print(f"[extract] {preset.tag}/{task}/{split} {b0 + B}/{N}  {tokens_done / dt:.0f} tok/s", flush=True)

    out_path = p["features"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, blocks_h=blocks_h, q_h=q_h, r=r_all, r_stale=r_stale,
             target=target_all, stale_deltas=np.array(deltas_tokens, dtype=np.int32))
    meta = {"n": N, "n_blocks": n_blocks, "ctx_tokens": T, "hidden": hidden,
            "phi_dim": int(phi_dim(cfg)), "stale_deltas_tokens": deltas_tokens,
            "device": device, "seconds": time.time() - t0,
            "tokens_per_second": tokens_done / (time.time() - t0)}
    (out_path.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2))
    print(f"[extract] wrote {out_path}  ({meta['tokens_per_second']:.0f} tok/s)")
    return meta


def phi_dim(cfg) -> int:
    return len(linear_layer_indices(cfg)) * (cfg.linear_key_head_dim + cfg.linear_value_head_dim)


def default_batch_size(ctx_tokens: int, device: str) -> int:
    if device.startswith("cuda"):
        return {4096: 8, 16384: 4, 65536: 2}.get(ctx_tokens, 2)
    return 1


def extract_all(preset: Preset, lm, device: str, batch_size: int | None = None,
                tasks=("direct", "trajectory"), splits=("train", "val", "test")) -> None:
    for task in tasks:
        for split in splits:
            bs = batch_size or default_batch_size(preset.ctx_tokens, device)
            stale = split in ("val", "test")
            extract_split(preset, task, split, lm, device, bs, stale)
