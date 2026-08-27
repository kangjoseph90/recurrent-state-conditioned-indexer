"""Phase 0.5 causal feature extraction at the sparse-retrieval boundary.

For every example, runs ``forward_to_boundary`` segment-by-segment over the whole sequence so:

  * candidate keys (`blocks_h`) are mean-pooled boundary hiddens of each historical block;
    block i's tokens are seen only by layers 0..TRUNC_AFTER at positions <= end(block_i),
    with layers >= 11 never executed anywhere in this pipeline;
  * the query-side `h` is the boundary residual stream at the last token;
  * `r` comes from the boundary GDN recurrent states (indices < REPLACE_LAYER only).

Stored artifacts per (task, split):
  features.npz : q_h (N,hid) fp16 | blocks_h (N,nb,hid) fp16 | r_mean (N,L*256) fp32 |
                 target | stale_deltas + r_stale_mean
  profiles.npy : (N, L, H, 256) fp16 memmap      (input for the learned state encoder)
  stale_profiles.npy : (N, n_deltas, L, H, 256) fp16   (val/test only)
  meta.json    : boundary documentation, dims, throughput
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .config import BLOCK_TOKENS, STALE_BLOCK_DELTAS
from .truncate import REPLACE_LAYER, TRUNC_AFTER, boundary_gdn_indices, forward_to_boundary
from .state_rep import profiles_from_states


def _snap(cache, lin_idx, device) -> torch.Tensor:
    states = [cache.layers[i].recurrent_states[0].detach() for i in lin_idx]
    return profiles_from_states(states).to("cpu", torch.float32)


@torch.inference_mode()
def extract_split_p05(ctx_tag: str, counts_key: str, task: str, split: str, lm, device: str,
                      batch_size: int, data_root, stale: bool, log_every: int = 20) -> dict:
    cfg = lm.config
    lin_idx = boundary_gdn_indices(cfg)
    L, H = len(lin_idx), cfg.linear_num_value_heads
    DK_DV = cfg.linear_key_head_dim + cfg.linear_value_head_dim
    hidden = cfg.hidden_size

    tokfile = data_root / "tokens" / ctx_tag / f"{task}_{split}.npz"
    data = np.load(tokfile)
    ids_all, target_all = data["ids"].reshape(data["ids"].shape[0], -1), data["target"]
    N, n_blocks, bt = data["ids"].shape
    T = n_blocks * bt
    assert bt == BLOCK_TOKENS

    deltas_blocks = STALE_BLOCK_DELTAS if stale else []
    deltas_tokens = [d * BLOCK_TOKENS for d in deltas_blocks if d * BLOCK_TOKENS < T]
    snap_bounds = sorted({T - d for d in deltas_tokens} | {T})
    feature_dir = data_root / "features" / ctx_tag
    feature_dir.mkdir(parents=True, exist_ok=True)

    blocks_h = np.zeros((N, n_blocks, hidden), dtype=np.float16)
    q_h = np.zeros((N, hidden), dtype=np.float16)
    r_mean = np.zeros((N, L * DK_DV), dtype=np.float32)
    r_stale_mean = np.zeros((N, len(deltas_tokens), L * DK_DV), dtype=np.float32)
    prof_path = feature_dir / f"{task}_{split}_profiles.npy"
    profiles = np.lib.format.open_memmap(prof_path, mode="w+", dtype=np.float16,
                                         shape=(N, L, H, DK_DV))
    sp_path = feature_dir / f"{task}_{split}_stale_profiles.npy"
    stale_profiles = (np.lib.format.open_memmap(sp_path, mode="w+", dtype=np.float16,
                                                shape=(N, len(deltas_tokens), L, H, DK_DV))
                      if deltas_tokens else None)

    t0, done = time.time(), 0
    for b0 in range(0, N, batch_size):
        ids = torch.from_numpy(ids_all[b0:b0 + batch_size].astype(np.int64)).to(device)
        B = ids.shape[0]
        cache = DynamicCache(config=cfg)
        pos = 0
        block_sum = torch.zeros(B, n_blocks, hidden, dtype=torch.float32, device=device)
        for e in snap_bounds:
            hs, cache = forward_to_boundary(lm, ids[:, pos:e], cache, pos)
            hseg = hs.float()
            first_b, last_b = pos // BLOCK_TOKENS, e // BLOCK_TOKENS
            if last_b > first_b:
                seg = hseg.reshape(B, last_b - first_b, BLOCK_TOKENS, hidden).sum(dim=2)
                block_sum[:, first_b:last_b] += seg
            snap = _snap(cache, lin_idx, device)              # (B, L, H, DK_DV)
            flat = snap.flatten(1)
            r_mean[b0:b0 + B] = snap.mean(dim=2).flatten(1).numpy()
            if e == T:
                q_h[b0:b0 + B] = hseg[:, -1].to(torch.float16).cpu().numpy()
                profiles[b0:b0 + B] = snap.to(torch.float16).numpy()
            elif stale_profiles is not None:
                j = deltas_tokens.index(T - e)
                stale_profiles[b0:b0 + B, j] = snap.to(torch.float16).numpy()
                r_stale_mean[b0:b0 + B, j] = snap.mean(dim=2).flatten(1).numpy()
            del flat
            pos = e
        blocks_h[b0:b0 + B] = (block_sum / BLOCK_TOKENS).to(torch.float16).cpu().numpy()
        done += B * T
        if (b0 // batch_size) % log_every == 0:
            dt = max(time.time() - t0, 1e-6)
            print(f"[p05-extract] {ctx_tag}/{task}/{split} {min(b0+B,N)}/{N}  {done/dt:.0f} tok/s",
                  flush=True)
    profiles.flush()
    if stale_profiles is not None:
        stale_profiles.flush()

    np.savez(feature_dir / f"{task}_{split}.npz",
             q_h=q_h, blocks_h=blocks_h, r=r_mean, r_stale=r_stale_mean,
             target=target_all, stale_deltas=np.array(deltas_tokens, dtype=np.int32))

    meta = {"boundary": {"replace_layer": REPLACE_LAYER, "trunc_after": TRUNC_AFTER,
                         "gdn_layers_used": lin_idx},
            "ctx_tag": ctx_tag, "task": task, "split": split, "n": N, "n_blocks": n_blocks,
            "hidden": hidden, "profile_shape": [L, H, DK_DV],
            "r_mean_dim": L * DK_DV, "stale_deltas_tokens": deltas_tokens,
            "device": device, "seconds": time.time() - t0}
    (feature_dir / f"{task}_{split}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[p05-extract] wrote {feature_dir / f'{task}_{split}'}  ({done/(time.time()-t0):.0f} tok/s)")
    return meta
