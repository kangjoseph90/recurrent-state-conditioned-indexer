"""Generate the synthetic retrieval dataset for a preset."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import MODEL_DIR, PRESETS
from rsci.data_gen import generate_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    args = ap.parse_args()
    generate_all(PRESETS[args.preset], args.model_dir)


if __name__ == "__main__":
    main()
