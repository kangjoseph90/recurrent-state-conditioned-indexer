"""Phase 0.5 probe training, mandatory controls, bootstrap CIs, verdict logic.

Variants H / H+ / S / HS / HG share candidate keys and retrieval budget per contract §4;
state-conditioned variants additionally get controls shuffled / zero / stale@{delta} and
diagnostics (query-vector cosine across examples, cross-pairing i-query × j-keys), contract §5.
Recall/MRR bootstrap 95% CIs accompany every clean result (contract §7).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .probes import Probe
from .state_rep import StateEncoder

TAU = 0.05


# ------------------------------------------------------------------ model wrapper

class CombinedProbe(torch.nn.Module):
    """Probe + optional learned state encoder trained jointly (kind='learned')."""

    def __init__(self, variant: str, h_dim: int, r_in_dim: int, kind: str,
                 head_hidden_mult: int = 2):
        super().__init__()
        self.variant, self.kind = variant, kind
        self.uses_state = variant in ("S", "HS", "HG")
        if self.uses_state and kind == "learned":
            self.encoder: StateEncoder | None = StateEncoder(r_in_dim, out_dim=256)
            r_dim = 256
        else:
            self.encoder = None
            r_dim = r_in_dim if self.uses_state else h_dim
        self.probe = Probe(variant, h_dim=h_dim, r_dim=r_dim, out_dim=256,
                           hidden_mult=head_hidden_mult)

    def _r(self, r_input):
        return self.encoder(r_input) if self.encoder is not None else r_input

    def forward(self, blocks_h, q_h, r_input):
        return self.probe(blocks_h, q_h, self._r(r_input))

    def head_query(self, q_h, r):
        """Normalized query vector from the variant-specific head."""
        v = self.probe.variant
        if v == "HG":
            return self.probe.head(q_h, self._r(r))
        src = {"H": q_h, "H+": q_h, "S": self._r(r),
               "HS": torch.cat([q_h, self._r(r)], dim=-1)}[v]
        out = self.probe.head(src)
        return F.normalize(out, dim=-1) if v in ("H", "H+") else out

    def param_counts(self) -> dict:
        return {"probe_total": sum(p.numel() for p in self.probe.parameters()),
                "query_head": sum(p.numel() for p in self.probe.head.parameters()),
                "state_encoder": self.encoder.num_params() if self.encoder is not None else 0}


# ------------------------------------------------------------------ data access

class Split:
    def __init__(self, feature_dir: Path, task: str, split: str, kind: str):
        d = np.load(feature_dir / f"{task}_{split}.npz")
        all_blocks = d["blocks_h"].astype(np.float32)
        self.blocks_cand = all_blocks[:, :-1]          # candidates exclude the query block
        self.n_cand = self.blocks_cand.shape[1]
        self.q_h = d["q_h"].astype(np.float32)
        self.target = d["target"].astype(np.int64)
        self.kind = kind
        self.r_mean = d["r"].astype(np.float32)         # (N, L*256) mean-pooled phi(S)
        meta = json.loads((feature_dir / f"{task}_{split}.meta.json").read_text())
        self.profile_shape = tuple(meta["profile_shape"])
        self.profiles = np.load(feature_dir / f"{task}_{split}_profiles.npy", mmap_mode="r")
        sp = feature_dir / f"{task}_{split}_stale_profiles.npy"
        self.stale_profiles = np.load(sp, mmap_mode="r") if sp.exists() else None
        self.stale_deltas = d["stale_deltas"].tolist()

    def r_input(self, idx, device="cpu", condition="clean", stale_j=None):
        """idx: integer array of example positions."""
        n = len(idx)
        if self.kind == "mean":
            base = self.r_mean[idx]
        elif condition == "stale":
            base = np.asarray(self.stale_profiles[np.asarray(idx), stale_j]).reshape(n, -1)
        else:
            base = np.asarray(self.profiles[np.asarray(idx)]).reshape(n, -1)
        t = torch.from_numpy(base.astype(np.float32)).to(device)
        if condition == "shuffled":
            t = torch.roll(t, shifts=1, dims=0)
        elif condition == "zero":
            t = torch.zeros_like(t)
        return t

    def batch(self, idx, device="cpu"):
        b = torch.from_numpy(self.blocks_cand[np.asarray(idx)]).to(device)
        q = torch.from_numpy(self.q_h[np.asarray(idx)]).to(device)
        return b, q


# ------------------------------------------------------------------ metrics

def rank_metrics(scores: np.ndarray, targets: np.ndarray, ks=(1, 4, 8),
                 bootstrap: int | None = None, seed: int = 0) -> dict:
    order = np.argsort(-scores, axis=1)
    ranks = np.array([int(np.where(order[i] == targets[i])[0][0]) + 1 for i in range(len(targets))])
    out = {f"recall@{k}": float(np.mean(ranks <= k)) for k in ks}
    out["mrr"] = float(np.mean(1.0 / ranks))
    out["n"], out["n_candidates"] = int(len(targets)), int(scores.shape[1])
    out["random@8"] = 8 / scores.shape[1]
    if bootstrap:
        rng = np.random.default_rng(seed)
        n = len(ranks)
        bs = ranks[rng.integers(0, n, size=(bootstrap, n))]
        for k in ks:
            v = (bs <= k).mean(axis=1)
            out[f"recall@{k}_ci95"] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
        mrrb = (1.0 / bs).mean(axis=1)
        out["mrr_ci95"] = [float(np.quantile(mrrb, 0.025)), float(np.quantile(mrrb, 0.975))]
    return out


@torch.no_grad()
def score_split(model: CombinedProbe, sp: Split, device="cpu", condition="clean",
                stale_j=None, chunk=128) -> np.ndarray:
    model.eval()
    n = len(sp.target)
    out = np.zeros((n, sp.n_cand), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx = np.arange(s, e)
        b, q = sp.batch(idx, device)
        r = sp.r_input(idx, device, condition, stale_j)
        out[s:e] = model(b, q, r).cpu().numpy()
    return out


def evaluate_p05(model: CombinedProbe, sp: Split, device="cpu", condition="clean",
                 stale_j=None, bootstrap=None) -> dict:
    scores = score_split(model, sp, device, condition, stale_j)
    return rank_metrics(scores, sp.target, bootstrap=bootstrap)


# ------------------------------------------------------------------ diagnostics

@torch.no_grad()
def query_vector_stats(model: CombinedProbe, sp: Split, device="cpu") -> dict:
    model.eval()
    qs = []
    for s in range(0, len(sp.target), 256):
        idx = np.arange(s, min(s + 256, len(sp.target)))
        _, q = sp.batch(idx, device)
        r = sp.r_input(idx, device, "clean")
        qs.append(model.head_query(q, r).cpu())
    qv = torch.cat(qs).numpy()
    qn = qv / np.clip(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9, None)
    cos = qn @ qn.T
    off = cos[~np.eye(len(qn), dtype=bool)]
    return {"query_cos_mean": float(off.mean()), "query_cos_max": float(off.max()),
            "example_dependent_queries": bool(off.mean() < 0.999)}


@torch.no_grad()
def cross_pairing(model: CombinedProbe, sp: Split, device="cpu", M: int = 48) -> dict:
    model.eval()
    M = min(M, len(sp.target))
    idx = np.arange(M)
    B, Q = sp.batch(idx, device)
    R = sp.r_input(idx, device)
    tgt = sp.target[:M]
    Qn = torch.cat([model.head_query(Q[i:i + 1], R[i:i + 1]) for i in range(M)], 0)
    Kn = model.probe.block_encoder(B)
    S = torch.einsum("id,jcd->ijc", Qn, Kn).cpu().numpy()
    ranks = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            order = np.argsort(-S[i, j])
            ranks[i, j] = int(np.where(order == tgt[j])[0][0]) + 1
    off = ~np.eye(M, dtype=bool)
    return {"self_R8": float(np.mean(np.diag(ranks) <= 8)),
            "cross_R8": float(np.mean(ranks[off] <= 8)),
            "M": M}


# ------------------------------------------------------------------ training

def train_variant_p05(variant, kind, feat_dir: Path, task: str, ctx_tag: str,
                      device="cpu", seed=42, max_epochs=60, patience=8, batch_size=32,
                      lr=5e-4, bootstrap=1000) -> dict:
    torch.manual_seed(seed)
    tr, va, te = (Split(feat_dir, task, s, kind) for s in ("train", "val", "test"))
    r_in_dim = int(np.prod(tr.profile_shape)) if kind == "learned" else tr.r_mean.shape[1]
    model = CombinedProbe(variant, h_dim=tr.q_h.shape[1], r_in_dim=r_in_dim, kind=kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(tr.target)

    t0, best_val, best_state, bad, epoch_run = time.time(), -1.0, None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = np.sort(perm[s:s + batch_size])
            b, q = tr.batch(idx, device)
            r = tr.r_input(idx, device)
            loss = F.cross_entropy(model(b, q, r) / TAU,
                                   torch.from_numpy(tr.target[idx]).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        epoch_run = epoch + 1
        vm = evaluate_p05(model, va, device, "clean")
        if vm["recall@8"] > best_val:
            best_val, bad = vm["recall@8"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_seconds = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)
    model.to("cpu")

    res = {"variant": variant, "kind": kind, "task": task, "ctx_tag": ctx_tag,
           "params": model.param_counts(), "train_seconds": round(train_seconds, 1),
           "epochs_run": epoch_run, "best_val_recall@8": best_val, "metrics": {}}
    res["metrics"]["clean"] = evaluate_p05(model, te, "cpu", "clean", bootstrap=bootstrap)
    if model.uses_state:
        res["metrics"]["shuffled"] = evaluate_p05(model, te, "cpu", "shuffled")
        res["metrics"]["zero"] = evaluate_p05(model, te, "cpu", "zero")
        for j, dtok in enumerate(te.stale_deltas):
            res["metrics"][f"stale@{dtok}"] = evaluate_p05(model, te, "cpu", "stale", stale_j=j)
        res["diagnostics"] = {"query_clean": query_vector_stats(model, te, "cpu"),
                              "cross_pairing": cross_pairing(model, te, "cpu")}
    print(f"[p05-train] {ctx_tag}/{task}/{kind}/{variant} "
          f"clean R@1 {res['metrics']['clean']['recall@1']:.3f} "
          f"R@8 {res['metrics']['clean']['recall@8']:.3f} (ep {epoch_run})", flush=True)
    return res


def train_grid(feat_dir: Path, tasks=("trajectory", "direct"), kinds=("mean", "learned"),
               variants=("H", "H+", "S", "HS", "HG"), ctx_tag="p05-4k",
               device="cpu", seed=42, lexical_scores=None,
               max_epochs=60, patience=8) -> list[dict]:
    results = []
    for task in tasks:
        for kind in kinds:
            for variant in variants:
                results.append(train_variant_p05(variant, kind, feat_dir, task, ctx_tag,
                                                 device=device, seed=seed,
                                                 max_epochs=max_epochs, patience=patience))
    if lexical_scores is not None:
        results.append({"variant": "lexical(idf)", "kind": "-", "task": "-",
                        "ctx_tag": ctx_tag, "params": {}, "metrics": {"clean": lexical_scores}})
    out = feat_dir.parent.parent.parent / "results" / "phase05" / f"metrics_{ctx_tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[p05-train] wrote {out}")
    return results
