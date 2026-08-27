"""Isolate state content from key shortcuts: classify "which project is being debugged"
(closed-set over project names seen in training) from
  (a) phi(S)      — pooled recurrent state at the query position
  (b) h           — final-normed hidden state at the query position
  (c) phi(S)+h    — concatenation

A probe trained on (a) that beats chance means the state itself carries the trajectory-bound
identity readable by a linear head — independent of block-key geometry entirely.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import PRESETS, paths_for


def load_labels(preset, task, split):
    proj2id = {}
    rows = []
    with open(paths_for(preset, task, split)["text"], encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            pid = proj2id.setdefault(ex["target_proj"], len(proj2id))
            rows.append(pid)
    return proj2id, np.array(rows)


def eval_linear_probe(name, X_tr, y_tr, X_te, y_te, epochs=40):
    torch.manual_seed(0)
    w = torch.nn.Linear(X_tr.shape[1], 2)
    opt = torch.optim.AdamW(w.parameters(), lr=1e-3, weight_decay=1e-3)
    rng = np.random.default_rng(0)
    mu, sd = X_tr.mean(0), X_tr.std(0).clip(1e-6)
    Xt = torch.from_numpy((X_tr - mu) / sd)
    Xe = torch.from_numpy((X_te - mu) / sd)
    yt = torch.from_numpy(y_tr.astype(np.int64))
    for ep in range(epochs):
        perm = rng.permutation(len(yt))
        for s in range(0, len(yt), 64):
            idx = torch.from_numpy(perm[s:s + 64])
            loss = F.cross_entropy(w(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((w(Xe).argmax(1) == torch.from_numpy(y_te.astype(np.int64))).float().mean())
    print(f"    {name:>10}: {acc:.4f}")
    return acc


def label_fns():
    """Binary attributes of the trajectory-bound project code (e.g. 'V91')."""
    def parts(p):
        head = p[:1]
        num = int("".join(ch for ch in p if ch.isdigit()))
        return {"num_parity": num % 2,
                "tens_half": 1 if num >= 50 else 0,
                "letter_half": 1 if head >= "M" else 0}
    return parts


def main():
    preset = PRESETS["4k"]
    data = {}
    for split in ("train", "test"):
        d = np.load(paths_for(preset, "trajectory", split)["features"])
        projs = []
        with open(paths_for(preset, "trajectory", split)["text"], encoding="utf-8") as f:
            for line in f:
                projs.append(json.loads(line)["target_proj"])
        data[split] = {"q_h": d["q_h"].astype(np.float32),
                       "r": d["r"].astype(np.float32), "projs": projs}

    parts = label_fns()
    feats = {"phi(S)": lambda sp: data[sp]["r"],
             "h": lambda sp: data[sp]["q_h"],
             "phi(S)+h": lambda sp: np.concatenate([data[sp]["r"], data[sp]["q_h"]], axis=1)}
    for attr in ("num_parity", "tens_half", "letter_half"):
        ytr = np.array([parts(p)[attr] for p in data["train"]["projs"]])
        yte = np.array([parts(p)[attr] for p in data["test"]["projs"]])
        print(f"attribute '{attr}' (chance 0.5):")
        for name, fn in feats.items():
            eval_linear_probe(name, fn("train"), ytr, fn("test"), yte)


if __name__ == "__main__":
    main()
