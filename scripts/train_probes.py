"""Train and evaluate retrieval probes for a preset (both tasks, all variants)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import PRESETS, TASKS
from rsci.train_eval import train_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--task", default="both", choices=list(TASKS) + ["both"])
    args = ap.parse_args()
    preset = PRESETS[args.preset]
    tasks = TASKS if args.task == "both" else (args.task,)
    for task in tasks:
        train_all(preset, task, device=args.device, seed=args.seed)


if __name__ == "__main__":
    main()
