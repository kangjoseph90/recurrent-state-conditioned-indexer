"""Phase 0.5 orchestrator: data (disjoint entities) -> causality gate -> extraction -> training.

Stages are idempotent; each is skipped when its artifacts exist, so the script can be
re-run after interruption.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import DATA_DIR, MODEL_DIR  # noqa: E402
from rsci.data_gen_p05 import generate_p05  # noqa: E402

CTX_TAG = "p05-4k"
N_BLOCKS = 64


def stage_data(args):
    tag, nb = args.ctx_tag, N_BLOCKS
    if all((DATA_DIR / "tokens" / tag / f"{t}_{s}.npz").exists()
           for t in ("direct", "trajectory") for s in ("train", "val", "test")):
        print("[p05] data already present, skipping generation")
        return
    counts = {"train": args.n_train, "val": min(100, args.n_val), "test": args.n_test}
    generate_p05({tag: nb}, counts, str(args.model_dir))


def stage_causality(args):
    import subprocess
    r = subprocess.run([sys.executable, "scripts_inspect/test_causal_keys.py",
                        "--device", args.device], cwd=str(Path(__file__).resolve().parents[1]))
    if r.returncode != 0:
        raise SystemExit("causality gate FAILED - refusing to extract features")


def stage_extract(args):
    import torch
    torch.set_num_threads(os.cpu_count() or 8)
    from rsci.extract_p05 import extract_split_p05
    from rsci.model_load import load_frozen_text_model
    lm = load_frozen_text_model(str(args.model_dir), device=args.device)
    stale_splits = {"val", "test"}
    for task in ("trajectory", "direct"):
        for split in ("train", "val", "test"):
            npz = DATA_DIR / "features" / args.ctx_tag / f"{task}_{split}.npz"
            if npz.exists():
                continue
            extract_split_p05(args.ctx_tag, split, task, split, lm, args.device,
                              args.batch_size or 1, DATA_DIR, stale=split in stale_splits)


def _lexical_metrics(tokens_path):
    d = np.load(tokens_path)
    ids, target = d["ids"], d["target"]
    n, nb, _ = ids.shape
    scores = np.zeros((n, nb - 1), dtype=np.float32)
    for i in range(n):
        cands, query = ids[i][:-1], ids[i][-1]
        present = {}
        for b in range(nb - 1):
            for t in np.unique(cands[b]):
                present[int(t)] = present.get(int(t), 0) + 1
        idf = {t: np.log(nb / v) + 1.0 for t, v in present.items()}
        qset = set(map(int, np.unique(query)))
        for b in range(nb - 1):
            scores[i, b] = sum(idf.get(t, 0.0) for t in set(map(int, cands[b])) & qset)
    from rsci.train_eval import rank_metrics
    return rank_metrics(scores, target)


def stage_train(args):
    from rsci.p05_train import train_grid
    feat_dir = DATA_DIR / "features" / args.ctx_tag
    lex_path = DATA_DIR / "tokens" / args.ctx_tag / "trajectory_test.npz"
    out_marker = Path("results/phase05") / f"metrics_{args.ctx_tag}.json"
    if out_marker.exists():
        print("[p05] metrics already present, skipping training")
        return
    train_grid(feat_dir, ctx_tag=args.ctx_tag, device="cpu", seed=42,
               lexical_scores=_lexical_metrics(lex_path),
               max_epochs=10 if args.n_train < 20 else 60,
               patience=3 if args.n_train < 20 else 8)


def main():
    global CTX_TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--ctx-tag", default=CTX_TAG)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--skip-causality", action="store_true")
    args = ap.parse_args()
    stage_data(args)
    if not args.skip_causality:
        stage_causality(args)
    stage_extract(args)
    stage_train(args)
    print("[p05] pipeline complete")


if __name__ == "__main__":
    main()
