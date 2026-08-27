"""Cross-pairing test: does the S-probe's success depend on the (query_state, example_keys)
PAIRING?

If scores(q_i, keys_j) with i != j still retrieve j's target -> the state vector provides no
example-specific retrieval info (probe rides the input manifold / key geometry).
If cross pairings fall to chance -> state pairing matters, contradicting the swap test,
implying an implementation bug elsewhere (then hunt it).
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import PRESETS
from rsci.train_eval import load_features, rank_metrics
from rsci.probes import Probe


def main():
    preset = PRESETS["4k"]
    tr, te = (load_features(preset, "trajectory", s) for s in ("train", "test"))
    torch.manual_seed(42)
    m = Probe("S", 1024, 4608)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    tb, tq, trr, ty = (torch.from_numpy(tr[k]) for k in ("blocks_h", "q_h", "r", "target"))
    m.train()
    for ep in range(30):
        perm = rng.permutation(len(ty))
        for s in range(0, len(ty), 32):
            idx = torch.from_numpy(perm[s:s + 32])
            loss = F.cross_entropy(m(tb[idx], tq[idx], trr[idx]) / 0.05, ty[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    m.eval()

    M = 48  # subset for the cross matrix
    B = torch.from_numpy(te["blocks_h"][:M])          # (M, C, h)
    R = torch.from_numpy(te["r"][:M])                 # (M, d)
    tgt = te["target"][:M]
    C = B.shape[1]

    with torch.no_grad():
        Q = torch.stack([m.head(x[None]).squeeze(0) for x in R])   # (M, D) queries
        K = torch.stack([m.block_encoder(b[None]).squeeze(0) for b in B])  # (M, C, D)
        S = torch.einsum("id,jcd->ijc", Q, K).numpy()              # query i vs keys of example j

    # cell [i, j]: rank of j's target under query i
    ranks = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            order = np.argsort(-S[i, j])
            ranks[i, j] = int(np.where(order == tgt[j])[0][0]) + 1

    diag_r8 = float(np.mean(np.diag(ranks) <= 8))
    off_mask = ~np.eye(M, dtype=bool)
    off_r8 = float(np.mean(ranks[off_mask] <= 8))
    print(f"self-pairing   R@8 = {diag_r8:.3f}  R@1 = {float(np.mean(np.diag(ranks)<=1)):.3f}")
    print(f"cross-pairing  R@8 = {off_r8:.3f}  R@1 = {float(np.mean(ranks[off_mask]<=1)):.3f}")
    print(f"(random R@8 = {8/C:.3f})")

    # sanity: uniqueness of the queries themselves
    qn = F.normalize(Q, dim=-1)
    qcos = (qn @ qn.T)
    qc = qcos[~torch.eye(M, dtype=torch.bool)].numpy()
    print(f"query-vector pairwise cosine: mean={qc.mean():.6f} min={qc.min():.6f} max={qc.max():.6f}")


if __name__ == "__main__":
    main()
