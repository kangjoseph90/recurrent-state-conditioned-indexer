"""Extract frozen-model features (h, block hiddens, phi(S) snapshots) for a preset."""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import MODEL_DIR, PRESETS
from rsci.extract import extract_all
from rsci.model_load import load_frozen_text_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)
    preset = PRESETS[args.preset]
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    lm = load_frozen_text_model(args.model_dir, device=args.device, dtype=dtype)
    print(f"[model] frozen text stack loaded: {sum(p.numel() for p in lm.parameters())/1e6:.0f}M params")
    extract_all(preset, lm, args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
