"""Probe training and evaluation with controls.

Training: cross-entropy over candidate blocks (cosine similarity / TAU), AdamW, early stopping on
validation Recall@8. The backbone features are frozen; only the probe heads train.

Evaluation conditions:
  clean    h and r as extracted
  shuffled r replaced across examples (derangement within the same task/length test set)
  stale@D  r replaced by phi(S_{t-D}) for extracted stale offsets D (tokens)

A parameter-free lexical baseline (IDF-weighted token overlap between the query block and each
candidate block) is computed from the stored token ids as a calibration anchor.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import RESULTS_DIR, Preset, paths_for
from .probes import Probe, VARIANTS

TAU = 0.05  # cosine temperature (probe scores are cosines in [-1, 1])


# ----------------------------------------------------------------------------- data

def load_features(preset: Preset, task: str, split: str) -> dict:
    d = np.load(paths_for(preset, task, split)["features"])
    return {
        "blocks_h": d["blocks_h"][:, :-1].astype(np.float32),  # drop the query block (last)
        "q_h": d["q_h"].astype(np.float32),
        "r": d["r"].astype(np.float32),
        "r_stale": d["r_stale"].astype(np.float32),
        "stale_deltas": d["stale_deltas"].tolist(),
        "target": d["target"].astype(np.int64),
    }


# ----------------------------------------------------------------------------- metrics

def rank_metrics(scores: np.ndarray, targets: np.ndarray, ks=(1, 4, 8)) -> dict:
    order = np.argsort(-scores, axis=1)
    n, c = scores.shape
    ranks = np.array([int(np.where(order[i] == targets[i])[0][0]) + 1 for i in range(n)])
    out = {f"recall@{k}": float(np.mean(ranks <= k)) for k in ks}
    out["mrr"] = float(np.mean(1.0 / ranks))
    out["n"] = n
    out["n_candidates"] = c
    for k in ks:
        out[f"random@{k}"] = k / c
    return out


@torch.no_grad()
def evaluate(model: Probe, feat: dict, device: str = "cpu", condition: str = "clean",
             stale_idx: int | None = None, chunk: int = 256) -> dict:
    """feat values are numpy arrays; candidates exclude the query block already."""
    model.eval()
    n = feat["target"].shape[0]
    scores = np.zeros((n, feat["blocks_h"].shape[1]), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        blocks = torch.from_numpy(feat["blocks_h"][s:e]).to(device)
        q = torch.from_numpy(feat["q_h"][s:e]).to(device)
        r = torch.from_numpy(feat["r"][s:e]).to(device)
        if condition == "shuffled":
            r = torch.roll(r, shifts=1, dims=0)
        elif condition == "stale" and stale_idx is not None:
            r = torch.from_numpy(feat["r_stale"][s:e, stale_idx]).to(device)
        scores[s:e] = model(blocks, q, r).cpu().numpy()
    return rank_metrics(scores, feat["target"])


# ----------------------------------------------------------------------------- lexical baseline

def lexical_metrics(preset: Preset, task: str, split: str) -> dict:
    d = np.load(paths_for(preset, task, split)["tokens"])
    ids, target = d["ids"], d["target"]  # (N, nB, 64)
    n, nb, _ = ids.shape
    scores = np.zeros((n, nb - 1), dtype=np.float32)
    for i in range(n):
        cands, query = ids[i][:-1], ids[i][-1]
        c = nb - 1
        present: dict[int, int] = {}
        for b in range(c):
            for t in np.unique(cands[b]):
                present[int(t)] = present.get(int(t), 0) + 1
        idf = {t: np.log((c + 1) / (v + 1)) + 1.0 for t, v in present.items()}
        qset = set(map(int, np.unique(query)))
        for b in range(c):
            toks = set(map(int, cands[b]))
            scores[i, b] = sum(idf.get(t, 0.0) for t in qset if t in toks)
    return rank_metrics(scores, target)


# ----------------------------------------------------------------------------- training

def train_variant(variant: str, preset: Preset, task: str, seed: int = 42, device: str = "cpu",
                  max_epochs: int = 100, patience: int = 10, batch_size: int = 32,
                  lr: float = 5e-4, log: bool = True) -> dict:
    torch.manual_seed(seed)
    tr, va, te = (load_features(preset, task, s) for s in ("train", "val", "test"))
    n = tr["target"].shape[0]

    model = Probe(variant, h_dim=tr["q_h"].shape[1], r_dim=tr["r"].shape[1])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    tr_blocks = torch.from_numpy(tr["blocks_h"]).to(device)
    tr_q = torch.from_numpy(tr["q_h"]).to(device)
    tr_r = torch.from_numpy(tr["r"]).to(device)
    tr_y = torch.from_numpy(tr["target"]).to(device)

    t0 = time.time()
    best_val, best_state, bad, epoch_run = -1.0, None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = torch.from_numpy(perm[s:s + batch_size]).to(device)
            scores = model(tr_blocks[idx], tr_q[idx], tr_r[idx]) / TAU
            loss = F.cross_entropy(scores, tr_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        epoch_run = epoch + 1
        vm = evaluate(model, va, device, "clean")
        if vm["recall@8"] > best_val:
            best_val, bad = vm["recall@8"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if log and (epoch < 3 or epoch % 5 == 0):
            print(f"[train] {preset.tag}/{task}/{variant} epoch {epoch_run} "
                  f"loss {tot / n:.4f} val_r@8 {vm['recall@8']:.3f}", flush=True)
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")

    t1 = time.time()
    results = {"variant": variant, "task": task, "tag": preset.tag,
               "query_params": model.query_params(), "total_params": model.total_params(),
               "train_seconds": train_time, "eval_seconds": time.time() - t1,
               "epochs_run": epoch_run, "best_val_recall@8": best_val, "metrics": {}}
    results["metrics"]["clean"] = evaluate(model, te, "cpu", "clean")
    if variant in ("S", "HS", "HG"):
        results["metrics"]["shuffled"] = evaluate(model, te, "cpu", "shuffled")
        for i, dtok in enumerate(te["stale_deltas"]):
            results["metrics"][f"stale@{dtok}"] = evaluate(model, te, "cpu", "stale", stale_idx=i)
    return results


def train_all(preset: Preset, task: str, device: str = "cpu", seed: int = 42) -> list[dict]:
    all_results = [train_variant(v, preset, task, seed=seed, device=device) for v in VARIANTS]
    all_results.append({"variant": "lexical(idf)", "task": task, "tag": preset.tag,
                        "query_params": 0, "total_params": 0, "train_seconds": 0.0,
                        "eval_seconds": 0.0, "epochs_run": 0, "best_val_recall@8": None,
                        "metrics": {"clean": lexical_metrics(preset, task, "test")}})
    out = RESULTS_DIR / preset.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{task}.json").write_text(json.dumps(all_results, indent=2))
    print(f"[train] wrote {out / f'metrics_{task}.json'}")
    return all_results
