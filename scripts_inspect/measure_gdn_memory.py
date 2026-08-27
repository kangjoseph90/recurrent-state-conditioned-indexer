"""Measure GDN effective memory: can the FINAL recurrent state distinguish what was
written at a controlled depth d?

Pairs of sequences share identical filler tail but differ in an early "marker fact"
(Project ALPHA uses parser ToolX. vs Project BETA uses parser ToolY.) placed at depth d.
We compare mean-pooled phi(S) of the two classes across N repetitions:

  separability = ||mu_A - mu_B||^2 / mean_within_class_var   (higher = more readable)
Reported per linear layer and for the aggregate vector, at several depths.

If separability collapses toward 0 with depth, the state has forgotten early content
(any probe of phi(S) fails), which bounds ALL state-conditioning approaches using this
state at long horizons.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from rsci.config import MODEL_DIR
from rsci.extract import phi_dim
from rsci.model_load import linear_layer_indices, load_frozen_text_model, phi

FILLERS = [
    "The nightly build completed in {n} minutes.",
    "Cache hit rate settled at {p} percent.",
    "The staging cluster rebooted after the patch.",
    "Telemetry sampled {n} traces per second.",
    "Disk utilization on node {k} normalized.",
    "Background compaction reclaimed {n} megabytes.",
    "An old feature flag was retired quietly.",
    "Throughput dipped briefly during the merge.",
]


def make_seq(rng, cls, depth_sents, n_fillers):
    proj, tool = ("ALPHA", "Zorveks") if cls == 0 else ("BETA", "Kalimex")
    sents = [f"The current focus is project {proj}."]
    sents.append(f"Project {proj} uses parser {tool}.")
    while len(sents) < depth_sents:
        t = FILLERS[rng.integers(len(FILLERS))]
        sents.append(t.format(n=int(rng.integers(2, 120)), p=int(rng.integers(60, 99)),
                              k=int(rng.integers(1, 32))))
    for _ in range(n_fillers):
        t = FILLERS[rng.integers(len(FILLERS))]
        sents.append(t.format(n=int(rng.integers(2, 120)), p=int(rng.integers(60, 99)),
                              k=int(rng.integers(1, 32))))
    return "\n".join(sents) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--total-sents", type=int, default=430)
    args = ap.parse_args()

    torch.set_num_threads(12)
    lm = load_frozen_text_model(MODEL_DIR, device=args.device)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = lm.config
    lin = linear_layer_indices(cfg)

    rng = np.random.default_rng(7)
    N_PER_CLASS = 8
    # marker depths expressed as sentences (each filler sentence ~= 10-13 tokens)
    depth_options = {"500tok": 40, "2000tok": 160, "3000tok": 240}

    rows = []
    for label, depth_sents in depth_options.items():
        feats = {0: [], 1: []}
        for rep in range(N_PER_CLASS):
            for cls in (0, 1):
                text = make_seq(rng, cls, depth_sents, args.total_sents - depth_sents)
                ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=args.device)
                cache = DynamicCache(config=cfg)
                with torch.inference_mode():
                    lm(input_ids=ids, past_key_values=cache, use_cache=True)
                    states = [cache.layers[i].recurrent_states[0] for i in lin]
                    per_layer = torch.cat([s.flatten(1) for s in states], dim=-1)[0].float().cpu().numpy()
                feats[cls].append(per_layer)
            print(f"[mem] {label} rep {rep+1}/{N_PER_CLASS}", flush=True)
        A, Bv = np.array(feats[0]), np.array(feats[1])
        mu_a, mu_b = A.mean(0), Bv.mean(0)
        var_w = 0.5 * (A.var(0) + Bv.var(0)).clip(1e-12)
        sep_layerwise = ((mu_a - mu_b) ** 2) / var_w          # per raw dim
        n_l = len(lin)
        per_block = sep_layerwise.reshape(n_l, -1).mean(axis=1)
        agg = float(((mu_a - mu_b) ** 2).sum() / max(var_w.sum(), 1e-12))
        cosAB = float((mu_a @ mu_b) / (np.linalg.norm(mu_a) * np.linalg.norm(mu_b)))
        rows.append((label, agg, cosAB, per_block))
        print(f"\n== depth {label}: aggregate separability {agg:.4f}, mean-class-cosine {cosAB:.6f}")
        for li, v in zip(lin, per_block):
            print(f"   layer {li:2d}: sep {v:.4f}")

    print("\nsummary:")
    for label, agg, cosAB, _ in rows:
        print(f"  {label:>9}: aggregate_sep={agg:.4f}  class_mean_cos={cosAB:.6f}")


if __name__ == "__main__":
    main()
