"""Phase 0 experiment configuration.

One place for presets, paths, and derived constants. All stages (generate/extract/train/report)
read the same preset so features, labels, and metrics stay aligned.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models" / "Qwen3.5-0.8B-Base"
MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"

BLOCK_TOKENS = 64

# Stale-state offsets (in blocks of 64 tokens) probed at eval time.
STALE_BLOCK_DELTAS = [1, 4, 16, 64]

DATA_SEED = 1234
PROBE_SEED = 42


@dataclass
class Preset:
    name: str
    ctx_tokens: int
    n_train: int
    n_val: int
    n_test: int
    tag_override: str | None = None

    @property
    def n_blocks(self) -> int:
        assert self.ctx_tokens % BLOCK_TOKENS == 0
        return self.ctx_tokens // BLOCK_TOKENS

    @property
    def tag(self) -> str:
        return self.tag_override or f"{self.ctx_tokens // 1024}k"


PRESETS: dict[str, Preset] = {
    # CPU end-to-end correctness check: tiny context, handful of examples.
    "smoke": Preset("smoke", ctx_tokens=2048, n_train=6, n_val=3, n_test=6),
    # Small-but-real 4K run to verify probes learn before scaling (fits CPU in ~1h).
    "4k-small": Preset("4k-small", ctx_tokens=4096, n_train=64, n_val=16, n_test=32,
                       tag_override="4k-small"),
    # First real experiment per the execution strategy.
    "4k": Preset("4k", ctx_tokens=4096, n_train=800, n_val=100, n_test=200),
    "16k": Preset("16k", ctx_tokens=16384, n_train=300, n_val=60, n_test=120),
    "64k": Preset("64k", ctx_tokens=65536, n_train=100, n_val=30, n_test=60),
}

TASKS = ("direct", "trajectory")


def paths_for(preset: Preset, task: str, split: str) -> dict[str, Path]:
    tag = preset.tag
    return {
        "tokens": DATA_DIR / "tokens" / tag / f"{task}_{split}.npz",
        "text": DATA_DIR / "text" / tag / f"{task}_{split}.jsonl",
        "features": DATA_DIR / "features" / tag / f"{task}_{split}.npz",
    }


def save_manifest(preset: Preset, extra: dict | None = None) -> None:
    d = DATA_DIR / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    man = {"preset": asdict(preset), "block_tokens": BLOCK_TOKENS,
           "stale_block_deltas": STALE_BLOCK_DELTAS, "data_seed": DATA_SEED}
    if extra:
        man.update(extra)
    (d / f"{preset.tag}.json").write_text(json.dumps(man, indent=2))


def load_manifest(tag: str) -> dict:
    return json.loads((DATA_DIR / "manifests" / f"{tag}.json").read_text())


# ---------------------------------------------------------------- Phase 0.5 additions

# Phase 0.5 presets reuse the standard Preset; separate tags so Phase 0 artifacts stay intact.
P05_ROOT_RESULTS = RESULTS_DIR / "phase05"

P05_ENTITY_POOL_SIZES = {"projects": 2200, "tools": 2400}
