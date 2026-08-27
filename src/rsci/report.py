"""Aggregate metrics into CSV, markdown tables, and the headline plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import RESULTS_DIR, TASKS

VARIANT_ORDER = ["lexical(idf)", "H", "H+", "S", "HS", "HG"]
VARIANT_COLORS = {"lexical(idf)": "#999999", "H": "#1f77b4", "H+": "#7fc3ff",
                  "S": "#2ca02c", "HS": "#d62728", "HG": "#9467bd"}


def collect(tags: list[str]) -> list[dict]:
    rows = []
    for tag in tags:
        for task in TASKS:
            f = RESULTS_DIR / tag / f"metrics_{task}.json"
            if not f.exists():
                continue
            for entry in json.loads(f.read_text()):
                for cond, m in entry["metrics"].items():
                    rows.append({
                        "ctx": tag, "task": task, "variant": entry["variant"], "condition": cond,
                        "recall@1": round(m["recall@1"], 4), "recall@4": round(m["recall@4"], 4),
                        "recall@8": round(m["recall@8"], 4), "mrr": round(m["mrr"], 4),
                        "n_test": m["n"], "n_candidates": m["n_candidates"],
                        "random@8": round(m["random@8"], 4),
                        "query_params": entry["query_params"],
                        "total_params": entry["total_params"],
                        "train_seconds": round(entry["train_seconds"], 1),
                    })
    return rows


def available_tags() -> list[str]:
    if not RESULTS_DIR.exists():
        return []
    tags = [d.name for d in RESULTS_DIR.iterdir() if d.is_dir() and d.name != "plots"]
    order = {"2k": 0, "4k": 1, "16k": 2, "64k": 3}
    return sorted(tags, key=lambda t: order.get(t, 99))


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_markdown(rows: list[dict], tags: list[str], path: Path) -> None:
    lines = ["# Phase 0 results", "",
             "All numbers are test-set block retrieval. `condition=clean` is the main comparison;",
             "shuffled/stale controls apply to state-conditioned probes only.", ""]
    for task in TASKS:
        lines += [f"## Task: {task}", "",
                  "| ctx | variant | R@1 | R@4 | R@8 | MRR | query params |", "|---|---|---|---|---|---|---|"]
        for tag in tags:
            for v in VARIANT_ORDER:
                r = next((x for x in rows if x["task"] == task and x["ctx"] == tag
                          and x["variant"] == v and x["condition"] == "clean"), None)
                if r:
                    lines.append(f"| {tag} | {v} | {r['recall@1']:.3f} | {r['recall@4']:.3f} | "
                                 f"{r['recall@8']:.3f} | {r['mrr']:.3f} | {r['query_params']:,} |")
        lines.append("")
        # controls table
        ctl = [x for x in rows if x["task"] == task and x["condition"] != "clean"]
        if ctl:
            lines += ["### Controls", "",
                      "| ctx | variant | condition | R@1 | R@8 | MRR |", "|---|---|---|---|---|---|"]
            for x in sorted(ctl, key=lambda z: (z["ctx"], z["variant"], z["condition"])):
                lines.append(f"| {x['ctx']} | {x['variant']} | {x['condition']} | {x['recall@1']:.3f} | "
                             f"{x['recall@8']:.3f} | {x['mrr']:.3f} |")
            lines.append("")
    path.write_text("\n".join(lines))


def plot_recall_vs_ctx(rows: list[dict], tags: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = [1, 8]
    fig, axes = plt.subplots(len(TASKS), len(ks), figsize=(11, 7), sharex=True)
    xs = [int("".join(ch for ch in t if ch.isdigit()) or 1) for t in tags]
    for r, task in enumerate(TASKS):
        for c, k in enumerate(ks):
            ax = axes[r][c]
            for v in VARIANT_ORDER:
                ys = [next((x[f"recall@{k}"] for x in rows if x["task"] == task and x["ctx"] == t
                            and x["variant"] == v and x["condition"] == "clean"), None) for t in tags]
                if any(y is not None for y in ys):
                    ax.plot(xs, ys, marker="o", label=v, color=VARIANT_COLORS[v])
            ax.set_title(f"{task}  Recall@{k}")
            ax.set_ylabel(f"Recall@{k}")
            ax.grid(alpha=0.3)
            if r == len(TASKS) - 1:
                ax.set_xlabel("context length (K tokens)")
            ax.set_xscale("log", base=2)
    axes[0][0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_controls(rows: list[dict], tags: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 4), squeeze=False)
    for i, tag in enumerate(tags):
        ax = axes[0][i]
        all_stale_conds = sorted({x["condition"] for x in rows if x["ctx"] == tag
                                  and x["task"] == "trajectory" and x["condition"].startswith("stale")},
                                 key=lambda z: int(z.split("@")[1]))
        for v in ("HS", "HG"):
            base = next((x for x in rows if x["ctx"] == tag and x["task"] == "trajectory"
                         and x["variant"] == v and x["condition"] == "clean"), None)
            shuf = next((x for x in rows if x["ctx"] == tag and x["task"] == "trajectory"
                         and x["variant"] == v and x["condition"] == "shuffled"), None)
            if not base:
                continue
            ax.bar([0], [base["recall@8"]], width=0.8, color=VARIANT_COLORS[v], alpha=0.9)
            if shuf:
                ax.bar([1], [shuf["recall@8"]], width=0.8, color=VARIANT_COLORS[v], alpha=0.45,
                       hatch="//")
            for j, cond in enumerate(all_stale_conds):
                x = next((y for y in rows if y["ctx"] == tag and y["task"] == "trajectory"
                          and y["variant"] == v and y["condition"] == cond), None)
                if x:
                    ax.bar([2 + j], [x["recall@8"]], width=0.8, color=VARIANT_COLORS[v],
                           alpha=0.75, hatch="..")
        ax.set_xticks([0, 1] + list(range(2, 2 + len(all_stale_conds))))
        ax.set_xticklabels(["clean", "shuf"] + [c.replace("stale@", "Δ") for c in all_stale_conds],
                           fontsize=7)
        ax.set_title(f"trajectory {tag}: Recall@8")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_report(tags: list[str] | None = None) -> None:
    tags = tags or available_tags()
    rows = collect(tags)
    if not rows:
        print("no results found under", RESULTS_DIR)
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "metrics.csv")
    write_markdown(rows, tags, RESULTS_DIR / "summary.md")
    plot_recall_vs_ctx(rows, tags, RESULTS_DIR / "recall_vs_ctx.png")
    try:
        plot_controls(rows, tags, RESULTS_DIR / "controls.png")
    except Exception as e:  # plots are best-effort
        print("controls plot skipped:", e)
    print(f"[report] wrote {RESULTS_DIR}/metrics.csv summary.md recall_vs_ctx.png controls.png")
