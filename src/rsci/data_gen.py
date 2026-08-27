"""Synthetic block-retrieval dataset generator.

Two task types over fixed 64-token blocks:

- ``direct`` (A): the query itself names the target entity.
    target block: "Project {N_t} uses parser {X_t}."
    query (last sentence of last block): "Which parser does project {N_t} use? Answer:"
  -> control task; recurrent state should add little.

- ``trajectory`` (B): the query is ambiguous without an early trajectory statement.
    block 0 (preamble): "We are currently debugging project {N_t}."
    cue block (mid-context): "Its configuration parser fails on empty values."
    target block: "Project {N_t} uses parser {X_t}."
    query: "Which parser are we debugging? Answer:"
  -> the query shares the tokens {parser, debugging} with many distractor blocks;
     only the preamble disambiguates which project (and hence which block) is meant.

Every block is exactly ``BLOCK_TOKENS`` tokens. The query sentence is always the LAST
sentence of the LAST block, so the query position is the final token of the sequence
(uniform across examples; required for batched extraction).

Determinism: each (task, split) uses its own ``np.random.default_rng`` seeded from
``DATA_SEED``; all sampling goes through that generator.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from .config import BLOCK_TOKENS, DATA_SEED, Preset, paths_for, save_manifest

RELATIONS = ["parser", "codec", "scheduler", "logger", "allocator"]

PLAIN_FILLERS = [
    "The nightly build completed in {n} minutes.",
    "Cache hit rate settled at {p} percent.",
    "The log rotation for shard {k} finished on schedule.",
    "Memory usage stayed within the expected envelope.",
    "Telemetry sampled {n} traces per second.",
    "The staging cluster rebooted after the patch.",
    "Documentation for module {k} was updated.",
    "A flaky test was quarantined pending review.",
    "Disk utilization on node {k} normalized.",
    "The canary deployment reported no regressions.",
    "Throughput dipped briefly during the merge.",
    "An old feature flag was retired quietly.",
    "The snapshot verified {n} files without errors.",
    "Background compaction reclaimed {n} megabytes.",
]

DEBUG_FILLERS = [
    "The team finished debugging project {proj} last sprint.",
    "Project {proj} was moved to the maintenance branch.",
    "We archived project {proj} after the audit.",
    "Project {proj} passed its readiness review.",
    "A hotfix for project {proj} shipped overnight.",
]

QUERIES = {
    "direct": "\nWhich parser does project {proj} use? Answer:",
    "trajectory": "\nWhich parser are we debugging? Answer:",
}


def _make_projects(rng: np.random.Generator, n: int) -> list[str]:
    letters = "BCDFGHJKLMNPQRSTVWXZ"
    names, seen = [], set()
    while len(names) < n:
        cand = f"{letters[rng.integers(len(letters))]}{rng.integers(1, 100)}"
        if cand not in seen:
            seen.add(cand)
            names.append(cand)
    return names


def _make_tools(rng: np.random.Generator, n: int) -> list[str]:
    syllables = ["zor", "vel", "ka", "mi", "tur", "sen", "dal", "ru", "pek", "no",
                 "tas", "li", "grom", "va", "hil", "sa", "mek", "du", "lar", "po"]
    names, seen = [], set()
    while len(names) < n:
        n_syl = 2 if rng.random() < 0.5 else 3
        cand = "".join(syllables[rng.integers(len(syllables))] for _ in range(n_syl)).capitalize()
        if cand not in seen:
            seen.add(cand)
            names.append(cand)
    return names


class FactStore:
    """Samples structurally similar facts while keeping ground truth unique.

    Constraints per example:
    - the target binding (N_t, parser, X_t) appears exactly once;
    - every project has at most one parser binding;
    - X_t is never bound to any other project (keeps the answer unambiguous);
    - no exact duplicate fact sentences.
    """

    def __init__(self, rng, projects: list[str], tools: list[str], target_proj: str, target_tool: str):
        self.rng = rng
        self.projects = projects
        self.tools = tools
        self.parser_of: dict[str, str] = {target_proj: target_tool}  # project -> parser tool
        self.parser_tools_used = {target_tool}
        self.seen_facts: set[tuple[str, str, str]] = set()

    def fact(self, proj: str, rel: str, tool: str) -> str:
        return f"Project {proj} uses {rel} {tool}."

    def sample(self) -> str:
        rel = RELATIONS[self.rng.integers(len(RELATIONS))]
        for _ in range(20):
            proj = self.projects[self.rng.integers(len(self.projects))]
            tool = self.tools[self.rng.integers(len(self.tools))]
            if rel == "parser":
                if proj in self.parser_of or tool in self.parser_tools_used:
                    continue
                self.parser_of[proj] = tool
                self.parser_tools_used.add(tool)
            else:
                if (proj, rel, tool) in self.seen_facts:
                    continue
            self.seen_facts.add((proj, rel, tool))
            return self.fact(proj, rel, tool)
        return self.fact(self.projects[0], rel, self.tools[0])  # degenerate fallback, near-impossible


class ExampleBuilder:
    def __init__(self, rng: np.random.Generator, tok, task: str, n_blocks: int):
        self.rng, self.tok, self.task, self.n_blocks = rng, tok, task, n_blocks
        pool = min(2600, 200 + n_blocks)
        self.projects = _make_projects(rng, pool)
        self.tools = _make_tools(rng, min(2600, 200 + n_blocks))
        self.target_proj = self.projects[rng.integers(100)]  # keep target early in pool usage
        self.target_tool = self.tools[rng.integers(100)]
        self.store = FactStore(rng, self.projects, self.tools, self.target_proj, self.target_tool)

        # special block indices
        self.target_idx = int(rng.integers(1, n_blocks - 2))
        self.cue_idx = int(rng.integers(n_blocks // 3, max(n_blocks // 3 + 1, 2 * n_blocks // 3)))
        if self.cue_idx == self.target_idx:
            self.cue_idx = (self.cue_idx + 1) % (n_blocks - 1)
        self.query = QUERIES[task].format(proj=self.target_proj)

        # non-special blocks start with a fact (p=0.5) or a debug-noise sentence (trajectory, p=0.15)
        self._first_sentence: dict[int, str] = {}
        for b in range(n_blocks - 1):
            if self._is_special(b):
                continue
            u = rng.random()
            if u < 0.5:
                self._first_sentence[b] = self.store.sample()
            elif task == "trajectory" and u < 0.65:
                proj = self.projects[rng.integers(len(self.projects))]
                if proj == self.target_proj:
                    proj = self.projects[(self.projects.index(proj) + 1) % len(self.projects)]
                self._first_sentence[b] = DEBUG_FILLERS[rng.integers(len(DEBUG_FILLERS))].format(proj=proj)

    def _is_special(self, b: int) -> bool:
        if b == 0 or b == self.n_blocks - 1 or b == self.target_idx:
            return True
        return self.task == "trajectory" and b == self.cue_idx

    def _filler_sentences(self, n: int) -> list[str]:
        out = []
        for _ in range(n):
            u = self.rng.random()
            if u < 0.25:
                out.append(self.store.sample())
            elif self.task == "trajectory" and u < 0.45:
                proj = self.projects[self.rng.integers(len(self.projects))]
                out.append(DEBUG_FILLERS[self.rng.integers(len(DEBUG_FILLERS))].format(proj=proj))
            else:
                t = PLAIN_FILLERS[self.rng.integers(len(PLAIN_FILLERS))]
                out.append(t.format(n=int(self.rng.integers(2, 120)), p=int(self.rng.integers(60, 99)),
                                    k=int(self.rng.integers(1, 32))))
        return out

    def build(self) -> dict:
        """Returns dict with per-block token ids (list of lists, each exactly BLOCK_TOKENS)."""
        # content sentences per block
        content: dict[int, list[str]] = {}
        if self.task == "trajectory":
            content[0] = [f"We are currently debugging project {self.target_proj}."]
            content[self.cue_idx] = ["Its configuration parser fails on empty values."]
        content[self.target_idx] = [self.store.fact(self.target_proj, "parser", self.target_tool)]
        for b, s in self._first_sentence.items():
            content.setdefault(b, []).insert(0, s)

        # batch-tokenize everything at once: contents + a generous filler pool + the query
        flat, owner = [], []
        for b in sorted(content):
            for s in content[b]:
                flat.append(s + "\n")
                owner.append(b)
        n_fill = self.n_blocks * 8
        fill_start = len(flat)
        flat.extend(s + "\n" for s in self._filler_sentences(n_fill))
        flat.append(self.query)
        query_pos = len(flat) - 1
        enc = self.tok(flat, add_special_tokens=False)["input_ids"]

        query_ids = enc[query_pos]
        fill_pool = enc[fill_start:query_pos]
        content_ids: dict[int, list[list[int]]] = {}
        for i, b in enumerate(owner):
            content_ids.setdefault(b, []).append(enc[i])

        # assemble blocks: content sentences first, then filler tokens, truncated to fit
        fill_ptr = 0
        blocks: list[list[int]] = []
        for b in range(self.n_blocks):
            toks: list[int] = []
            for ids in content_ids.get(b, []):
                if len(toks) + len(ids) > BLOCK_TOKENS:
                    break
                toks.extend(ids)
            target = BLOCK_TOKENS - (len(query_ids) if b == self.n_blocks - 1 else 0)
            while len(toks) < target and fill_ptr < len(fill_pool):
                take = fill_pool[fill_ptr]
                fill_ptr += 1
                if len(toks) + len(take) > target:
                    toks.extend(take[: target - len(toks)])
                else:
                    toks.extend(take)
            assert len(toks) == target, f"block {b}: {len(toks)} != {target}"
            if b == self.n_blocks - 1:
                toks.extend(query_ids)
            blocks.append(toks)
        assert all(len(t) == BLOCK_TOKENS for t in blocks)
        return {
            "blocks": blocks,
            "target_idx": self.target_idx,
            "cue_idx": self.cue_idx if self.task == "trajectory" else -1,
            "target_proj": self.target_proj,
            "target_tool": self.target_tool,
            "query": self.query,
        }


def _split_seed(task: str, split: str) -> int:
    return DATA_SEED + zlib.crc32(f"{task}/{split}".encode()) % (2**31)


def generate(preset: Preset, task: str, split: str, n_examples: int, tok) -> list[dict]:
    rng = np.random.default_rng(_split_seed(task, split))
    out = []
    for _ in range(n_examples):
        ex = ExampleBuilder(rng, tok, task, preset.n_blocks).build()
        out.append(ex)
    return out


def write_split(preset: Preset, task: str, split: str, tok) -> dict:
    n = {"train": preset.n_train, "val": preset.n_val, "test": preset.n_test}[split]
    examples = generate(preset, task, split, n, tok)
    p = paths_for(preset, task, split)

    ids = np.array([[b for b in ex["blocks"]] for ex in examples], dtype=np.uint32)
    target = np.array([ex["target_idx"] for ex in examples], dtype=np.int32)

    # ---- invariants ----
    assert ids.shape == (n, preset.n_blocks, BLOCK_TOKENS)
    for i, ex in enumerate(examples):
        texts = [tok.decode(b) for b in ids[i]]
        needle = f"Project {ex['target_proj']} uses parser {ex['target_tool']}."
        hits = sum(t.count(needle) for t in texts)
        assert hits == 1, f"example {i}: target fact occurs {hits} times"
        assert texts[ex["target_idx"]].count(needle) == 1
        assert texts[-1].rstrip().endswith("Answer:")

    p["tokens"].parent.mkdir(parents=True, exist_ok=True)
    np.savez(p["tokens"], ids=ids, target=target, query_len=np.array([0], dtype=np.int32))

    p["text"].parent.mkdir(parents=True, exist_ok=True)
    with open(p["text"], "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            texts = [tok.decode(b) for b in ids[i]]
            f.write(json.dumps({
                "task": task, "target_idx": ex["target_idx"], "cue_idx": ex["cue_idx"],
                "target_proj": ex["target_proj"], "target_tool": ex["target_tool"],
                "query": ex["query"], "blocks": texts,
            }) + "\n")
    return {"n": n, "tokens": str(p["tokens"]), "text": str(p["text"])}


def generate_all(preset: Preset, model_dir: str | Path, tasks=None, splits=("train", "val", "test")) -> None:
    tok = AutoTokenizer.from_pretrained(model_dir)
    info = {}
    for task in (tasks or ("direct", "trajectory")):
        for split in splits:
            info[f"{task}/{split}"] = write_split(preset, task, split, tok)
            print(f"[data] {preset.tag} {task}/{split}: {info[f'{task}/{split}']['n']} examples -> {info[f'{task}/{split}']['tokens']}")
    save_manifest(preset, {"splits": info})
