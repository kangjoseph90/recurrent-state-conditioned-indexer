"""Export Phase 0.5 metrics JSON files to flat CSV (one row per condition)."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase05"

FIELDS = ["ctx_tag", "task", "kind", "variant", "condition",
          "recall@1", "recall@4", "recall@8", "mrr",
          "recall@8_ci95", "mrr_ci95", "random@8", "n_test",
          "probe_query_head_params", "state_encoder_params",
          "train_seconds", "epochs_run",
          "query_cos_mean", "example_dependent_queries", "cross_self_R8", "cross_cross_R8"]


def rows_from_file(path: Path):
    data = json.loads(path.read_text())
    for entry in data:
        if entry.get("variant") == "lexical(idf)":
            for cond, m in entry["metrics"].items():
                yield {"ctx_tag": entry["ctx_tag"], "task": "-", "kind": "-", "variant": "lexical(idf)",
                       "condition": cond, "recall@1": m["recall@1"], "recall@4": m["recall@4"],
                       "recall@8": m["recall@8"], "mrr": m["mrr"], "random@8": m.get("random@8"),
                       "n_test": m.get("n")}
            continue
        params = entry.get("params", {})
        diag = entry.get("diagnostics", {})
        q = diag.get("query_clean", {})
        cp = diag.get("cross_pairing", {})
        for cond, m in entry["metrics"].items():
            yield {
                "ctx_tag": entry["ctx_tag"], "task": entry["task"], "kind": entry["kind"],
                "variant": entry["variant"], "condition": cond,
                "recall@1": m["recall@1"], "recall@4": m["recall@4"], "recall@8": m["recall@8"],
                "mrr": m["mrr"],
                "recall@8_ci95": json.dumps(m.get("recall@8_ci95")) if m.get("recall@8_ci95") else "",
                "mrr_ci95": json.dumps(m.get("mrr_ci95")) if m.get("mrr_ci95") else "",
                "random@8": m.get("random@8"), "n_test": m.get("n"),
                "probe_query_head_params": params.get("query_head"),
                "state_encoder_params": params.get("state_encoder"),
                "train_seconds": entry.get("train_seconds"),
                "epochs_run": entry.get("epochs_run"),
                "query_cos_mean": q.get("query_cos_mean"),
                "example_dependent_queries": q.get("example_dependent_queries"),
                "cross_self_R8": cp.get("self_R8"), "cross_cross_R8": cp.get("cross_R8"),
            }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(OUT.glob("metrics_*.json")):
        out_csv = path.with_suffix(".csv")
        rows = list(rows_from_file(path))
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"[csv] {path.name} -> {out_csv.name} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
