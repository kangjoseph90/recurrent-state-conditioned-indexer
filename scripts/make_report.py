"""Aggregate all completed runs into CSV, markdown tables, and plots."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsci.config import RESULTS_DIR
from rsci.report import make_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default=None, help="comma-separated ctx tags, e.g. 4k,16k,64k")
    args = ap.parse_args()
    make_report(args.tags.split(",") if args.tags else None)
    print("results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
