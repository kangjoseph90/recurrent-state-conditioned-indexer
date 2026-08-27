"""Phase 0.5 dataset generation with train/eval entity disjointness.

Reuses the Phase 0 generator's block machinery verbatim; only the entity-name namespaces
differ:

  * project codes draw numbers from 1000..9999 (namespace >= 170k distinct codes, enough to
    make train vs eval truly disjoint);
  * three independent pools are pre-built once per run and persisted to ``data/pools/p05.json``:
    train-pool, val-pool, test-pool, each constructed with its own seeded RNG while excluding
    every name already claimed by earlier pools;
  * an example's entities come exclusively from its own split's pool -> zero train/test
    entity overlap by construction (asserted again after writing the splits).
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .config import BLOCK_TOKENS, DATA_SEED, P05_ENTITY_POOL_SIZES, DATA_DIR
from .data_gen import QUERIES, _make_tools, ExampleBuilder  # noqa: F401


def _project_codes(rng: np.random.Generator, n: int, exclude: set[str]) -> list[str]:
    letters = "BCDFGHJKLMNPQRSTVWXZ"
    out, seen = [], set(exclude)
    while len(out) < n:
        cand = f"{letters[rng.integers(len(letters))]}{int(rng.integers(1000, 10000))}"
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def build_pools(force: bool = False) -> dict:
    """Build or load the three disjoint entity pools."""
    path = DATA_DIR / "pools" / "p05.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    n_tools = P05_ENTITY_POOL_SIZES["tools"]
    # One global tool master pool -> partitioned slices are pairwise disjoint by construction
    # (independent small pools would collide heavily inside a ~9k-name syllable namespace).
    global_rng = np.random.default_rng(DATA_SEED + zlib.crc32(b"p05/tool-master"))
    tool_master = _make_tools(global_rng, 3 * n_tools)
    assert len(set(tool_master)) >= 3 * n_tools

    pools, tool_cursor = {}, 0
    claimed_proj: set[str] = set()
    for group in ("train", "val", "test"):
        rng = np.random.default_rng(DATA_SEED + zlib.crc32(f"p05-pool/{group}".encode()))
        projs = _project_codes(rng, P05_ENTITY_POOL_SIZES["projects"], claimed_proj)
        claimed_proj.update(projs)
        tools = tool_master[tool_cursor:tool_cursor + n_tools]
        tool_cursor += n_tools
        pools[group] = {"projects": projs, "tools": tools}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pools))
    return pools


class P05ExampleBuilder(ExampleBuilder):
    """Same benchmark semantics, but entities come from a fixed per-split pool."""

    def __init__(self, rng, tok, task, n_blocks, pool):
        # bypass ExampleBuilder.__init__ pool construction entirely
        self.rng, self.tok, self.task, self.n_blocks = rng, tok, task, n_blocks
        self.projects = list(pool["projects"])
        self.tools = list(pool["tools"])
        self.target_proj = self.projects[int(rng.integers(len(self.projects)))]
        self.target_tool = self.tools[int(rng.integers(min(100, len(self.tools))))]
        from .data_gen import FactStore  # local import avoids circulars
        self.store = FactStore(rng, self.projects, self.tools, self.target_proj, self.target_tool)

        self.target_idx = int(rng.integers(1, n_blocks - 2))
        lo = n_blocks // 3
        hi = max(lo + 1, 2 * n_blocks // 3)
        self.cue_idx = int(rng.integers(lo, hi))
        if self.cue_idx == self.target_idx:
            self.cue_idx = (self.cue_idx + 1) % (n_blocks - 1)
        self.query = QUERIES[task].format(proj=self.target_proj)

        self._first_sentence = {}
        for b in range(n_blocks - 1):
            if self._is_special(b):
                continue
            u = rng.random()
            if u < 0.5:
                self._first_sentence[b] = self.store.sample()
            elif task == "trajectory" and u < 0.65:
                proj = self.projects[int(rng.integers(len(self.projects)))]
                if proj == self.target_proj:
                    j = self.projects.index(proj)
                    proj = self.projects[(j + 1) % len(self.projects)]
                from .data_gen import DEBUG_FILLERS
                self._first_sentence[b] = DEBUG_FILLERS[int(rng.integers(len(DEBUG_FILLERS)))].format(proj=proj)


def _split_seed_p05(task: str, split: str) -> int:
    return DATA_SEED + zlib.crc32(f"p05/{task}/{split}".encode())


def write_split_p05(task: str, split: str, n_examples: int, n_blocks: int, tok,
                    pool: dict, out_paths: dict) -> int:
    rng = np.random.default_rng(_split_seed_p05(task, split))
    examples = []
    for _ in range(n_examples):
        ex = P05ExampleBuilder(rng, tok, task, n_blocks, pool).build()
        examples.append(ex)

    ids = np.array([[b for b in ex["blocks"]] for ex in examples], dtype=np.uint32)
    target = np.array([ex["target_idx"] for ex in examples], dtype=np.int32)
    assert ids.shape == (n_examples, n_blocks, BLOCK_TOKENS)

    for i, ex in enumerate(examples):
        texts = [tok.decode(b) for b in ids[i]]
        needle = f"Project {ex['target_proj']} uses parser {ex['target_tool']}."
        hits = sum(t.count(needle) for t in texts)
        assert hits == 1, f"example {i}: target fact occurs {hits} times"

    out_paths["tokens"].parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_paths["tokens"], ids=ids, target=target)

    out_paths["text"].parent.mkdir(parents=True, exist_ok=True)
    with open(out_paths["text"], "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            texts = [tok.decode(b) for b in ids[i]]
            f.write(json.dumps({
                "task": task, "target_idx": ex["target_idx"], "cue_idx": ex.get("cue_idx", -1),
                "target_proj": ex["target_proj"], "target_tool": ex["target_tool"],
                "query": ex["query"], "blocks": texts,
            }) + "\n")
    return n_examples


def generate_p05(n_blocks_by_ctx: dict[str, int], counts: dict, model_dir: str | Path,
                 out_root: Path | None = None) -> dict:
    """Generate all splits for Phase 0.5. Returns summary incl. disjointness proof."""
    pools = build_pools()
    tok = AutoTokenizer.from_pretrained(model_dir)
    info = {}
    for ctx_tag, n_blocks in n_blocks_by_ctx.items():
        base = out_root or DATA_DIR
        proj_sets: dict[str, set] = {}
        for task in ("direct", "trajectory"):
            for split in ("train", "val", "test"):
                n = counts[split]
                paths = {
                    "tokens": base / "tokens" / ctx_tag / f"{task}_{split}.npz",
                    "text": base / "text" / ctx_tag / f"{task}_{split}.jsonl",
                }
                n_written = write_split_p05(task, split, n, n_blocks, tok, pools[split], paths)
                with open(paths["text"], encoding="utf-8") as f:
                    projs = {json.loads(line)["target_proj"] for line in f}
                key = "train" if split == "train" else "eval"
                proj_sets.setdefault(key, set()).update(projs)
                info[f"{ctx_tag}/{task}/{split}"] = {"n": n_written,
                                                     "tokens_path": str(paths["tokens"])}
        overlap = len(proj_sets.get("eval", set()) & proj_sets.get("train", set()))
        assert overlap == 0, f"[{ctx_tag}] entity leak into eval: {overlap}"
        print(f"[data-p05] {ctx_tag}: train/eval target-project overlap = 0 "
              f"(|train|={len(proj_sets['train'])}, |eval|={len(proj_sets['eval'])})")

    summary = {"pools_sizes": {g: {k: len(v) for k, v in p.items()} for g, p in pools.items()},
               "disjointness": "asserted at generation time (see log)", "splits": info}
    (DATA_DIR / "manifests").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "manifests" / "p05.json").write_text(json.dumps(summary, indent=2))
    return summary
