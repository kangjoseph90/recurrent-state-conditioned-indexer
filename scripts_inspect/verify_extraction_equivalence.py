"""Verification: single-pass forward vs. segmented forward with state snapshots (real model).

Run on the machine that performs extraction (CPU here; GPU/ROCm+fla on Linux) to confirm that
reading `cache.layers[i].recurrent_states[0]` after each segment yields exactly the state at that
token position, and that segmented processing does not perturb hidden states.

Usage: python scripts_inspect/verify_extraction_equivalence.py [--device cpu]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import MODEL_DIR  # noqa: E402
from rsci.model_load import linear_layer_indices, load_frozen_text_model, phi  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seq-len", type=int, default=1024)
    args = ap.parse_args()

    torch.manual_seed(0)
    lm = load_frozen_text_model(MODEL_DIR, device=args.device)
    cfg = lm.config
    lin = linear_layer_indices(cfg)
    T = args.seq_len
    ids = torch.randint(0, cfg.vocab_size, (1, T), device=args.device)

    with torch.inference_mode():
        cache = DynamicCache(config=cfg)
        out_full = lm(input_ids=ids, past_key_values=cache, use_cache=True)
        r_full = phi([cache.layers[i].recurrent_states[0] for i in lin]).cpu()
        h_full = out_full.last_hidden_state[0, -1].float().cpu()

        # segmented: boundaries at T-256, T-64, T
        cache2 = DynamicCache(config=cfg)
        snapshots = []
        h_seg_last = None
        pos = 0
        for e in (T - 256, T - 64, T):
            position_ids = torch.arange(pos, e, device=args.device)[None, :]
            out = lm(input_ids=ids[:, pos:e], past_key_values=cache2, use_cache=True,
                     position_ids=position_ids)
            snapshots.append(phi([cache2.layers[i].recurrent_states[0] for i in lin]).cpu())
            h_seg_last = out.last_hidden_state[0, -1].float().cpu()
            pos = e

    d_h = (h_full - h_seg_last).abs().max().item()
    d_r = (r_full - snapshots[-1]).abs().max().item()
    rel_r = d_r / r_full.abs().max().item()
    d_stale = (snapshots[0] - snapshots[1]).abs().max().item()
    print(f"hidden @ T   max|diff| = {d_h:.3e}")
    print(f"phi(S) @ T   max|diff| = {d_r:.3e}  (relative {rel_r:.3e})")
    print(f"|S(T-256)-S(T-64)| max|diff| = {d_stale:.3e}  (must be > 0)")
    ok = d_h < 1e-3 and rel_r < 1e-3 and d_stale > 0
    print("EQUIVALENCE", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
