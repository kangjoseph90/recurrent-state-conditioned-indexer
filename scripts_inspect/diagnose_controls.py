"""Diagnostics: do the probes actually read the state vector r?

Motivated by 4k results where shuffled-state and stale-state controls matched clean exactly,
which should be impossible if f(r) carries example-specific information.

Checks on the trajectory test split:
  A. variance / pairwise cosine of phi(S) across examples (is r example-dependent at all?)
  B. rank-flip rate of S-probe scores when r is swapped between examples
  C. R@8 with r := 0  (keys + constant query only -> key-side artifact detector)
  D. R@8 with r := noise
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import PRESETS
from rsci.train_eval import evaluate, load_features, rank_metrics
from rsci.probes import Probe

preset = PRESETS["4k"]
task = "trajectory"
tr, va, te = (load_features(preset, task, s) for s in ("train", "val", "test"))

# --- A: is r example-dependent? ---
R = te["r"]
n = min(len(R), 100)
Rf = R[:n]
norms = np.linalg.norm(Rf, axis=1)
cos = (Rf @ Rf.T) / np.outer(norms, norms)
off = cos[~np.eye(n, dtype=bool)]
print(f"[A] phi(S) dim={R.shape[1]}  norms: mean={norms.mean():.4f} std={norms.std():.4f}")
print(f"[A] off-diagonal pairwise cosine: mean={off.mean():.4f} p95={np.quantile(off,0.95):.4f} max={off.max():.4f}")

# --- B/C/D: behavior of the trained S and HS probes under r-ablations ---
def train(variant):
    torch.manual_seed(42)
    m = Probe(variant, 1024, 4608)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    import torch.nn.functional as F
    tb, tq, tr_r, ty = (torch.from_numpy(tr[k]) for k in ("blocks_h", "q_h", "r", "target"))
    for ep in range(30):
        m.train(); perm = rng.permutation(len(ty))
        for s in range(0, len(ty), 32):
            idx = torch.from_numpy(perm[s:s+32])
            loss = F.cross_entropy(m(tb[idx], tq[idx], tr_r[idx]) / 0.05, ty[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m

for variant in ("S", "HS"):
    m = train(variant)

    def scores_with(rmat):
        out = np.zeros((len(te["target"]), te["blocks_h"].shape[1]), dtype=np.float32)
        with torch.no_grad():
            m.eval()
            b = torch.from_numpy(te["blocks_h"]); q = torch.from_numpy(te["q_h"])
            rr = torch.from_numpy(rmat)
            for s in range(0, len(rr), 128):
                e = min(s + 128, len(rr))
                out[s:e] = m(b[s:e], q[s:e], rr[s:e]).numpy()
        return out

    sc_clean = scores_with(te["r"])
    sc_swap = scores_with(np.roll(te["r"], 1, axis=0))
    sc_zero = scores_with(np.zeros_like(te["r"]))
    rng = np.random.default_rng(0)
    sc_noise = scores_with(rng.normal(size=te["r"].shape).astype(np.float32))

    # agreement of produced rankings
    o_c = np.argsort(-sc_clean, axis=1); o_s = np.argsort(-sc_swap, axis=1)
    same_top = float(np.mean(o_c[:, 0] == o_s[:, 0]))
    tgt = te["target"]

    print(f"\n[{variant}] clean      :", {k: round(v, 3) for k, v in rank_metrics(sc_clean, tgt).items() if k.startswith('recall')})
    print(f"[{variant}] r-swapped  :", {k: round(v, 3) for k, v in rank_metrics(sc_swap, tgt).items() if k.startswith('recall')}, f" top1-agreement={same_top:.2f}")
    print(f"[{variant}] r=zeros    :", {k: round(v, 3) for k, v in rank_metrics(sc_zero, tgt).items() if k.startswith('recall')})
    print(f"[{variant}] r=noise    :", {k: round(v, 3) for k, v in rank_metrics(sc_noise, tgt).items() if k.startswith('recall')})
