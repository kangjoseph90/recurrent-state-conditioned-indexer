# Recurrent-State-Conditioned Sparse Retrieval — Phase 0

**Hypothesis under test:** in a hybrid recurrent-attention language model, the recurrent state
contains long-horizon task information useful for retrieval *beyond* what is exposed in the
current token hidden state. Conditioning a retrieval indexer on the recurrent state should
improve long-context block retrieval.

This is a measurement experiment, not a new architecture: the backbone stays frozen, and only
small retrieval probes train.

- Base model: `Qwen/Qwen3.5-0.8B-Base` (frozen), 24 layers = **18 Gated DeltaNet + 6 full attention** (3:1).
- How the GDN state is represented and extracted: **[`docs/GDN_STATE_NOTE.md`](docs/GDN_STATE_NOTE.md)** (read this first).

## Headline findings (both phases complete; details in `results/`)

* **Phase 0** (contextualized keys, 4K): the benchmark itself was invalid — full-attention layers
  stamp discourse-salience into candidate keys, letting near-constant queries retrieve correctly
  (diagnosed via query-cosine / cross-pairing tests). Preserved as a negative-methodology result
  in [`results/ANALYSIS.md`](results/ANALYSIS.md).
* **Phase 0.5** (causal keys at the layer-11 boundary, [`results/PHASE_05_ANALYSIS.md`](results/PHASE_05_ANALYSIS.md)):
  with keys restricted to layers 0–10 and train/eval entities disjointed, the hypothesis is
  **unsupported** — boundary hidden states alone solve both tasks (trajectory saturates; direct:
  H 0.955 vs best state-conditioned 0.980 with overlapping CIs and non-attributing controls),
  while state-only probes genuinely depend on their state (shuffle/zero collapse them) but score
  *below* hidden-only.
* **Replicated positive**: GDN state retains long-range content without measurable decay to 3K
  tokens and carries entity attributes decodable above chance where `h`'s linear readout fails
  (`scripts_inspect/measure_gdn_memory.py`, `scripts_inspect/decode_trajectory_identity.py`).

Run ledger (throughput, wall-clock, storage, seeds): [`results/RUN_LEDGER.md`](results/RUN_LEDGER.md).

## Experiment design (one screen)

Synthetic contexts are assembled from fixed **64-token blocks** of structurally similar facts
("Project X uses parser Y.") plus filler. One block is the retrieval target. The query is the
last sentence of the last block, so the query position is always the final token.

| Task | Setup | Expected |
|---|---|---|
| `direct` (control) | query names the entity: "Which parser does project M2 use?" | hidden state suffices |
| `trajectory` | early preamble "We are currently debugging project M2."; ambiguous cue "Its configuration parser fails on empty values."; query "Which parser are we debugging?" | only trajectory info disambiguates |

For each query position we extract from the frozen model: the final hidden state `h`, mean-pooled
hiddens for all blocks, and `r = phi(S)` — a parameter-free pooling of all 18 GDN recurrent
states (per layer: mean over heads+values → 128-d key profile, mean over heads+keys → 128-d
value profile; total 4608-d). Probes rank all historical blocks (query block excluded):

| Variant | Query | Role |
|---|---|---|
| `H` | `f(h)` | hidden-only baseline |
| `H+` | `f_wide(h)` | hidden-only, **parameter-matched to HS** |
| `S` | `f(r)` | state-only |
| `HS` | `f([h;r])` | hidden + state |
| `HG` | `(1-g)·f_h(h) + g·f_s(r)`, `g = σ(f_g([h;r]))` | gated hidden/state |
| `lexical(idf)` | IDF-weighted token overlap | parameter-free anchor |

Shared trainable block-key encoder, identical retrieval dim (256) and candidate set across
variants. Controls: **shuffled-state** (derangement of `r` across test examples) and
**stale-state** (`r(t−δ)` for δ ∈ {64, 256, 1024, 4096} tokens). Metrics: Recall@1/4/8, MRR,
broken down by task and context length (4K / 16K / 64K).

## Repository layout

```
docs/GDN_STATE_NOTE.md        technical note: GDN state representation + extraction (Step 1)
scripts_inspect/              runtime probes used to verify assumptions (keep for provenance)
src/rsci/
  config.py                   presets, paths, seeds
  data_gen.py                 synthetic dataset generator (Step 2)
  model_load.py               frozen text-stack loading + phi(S) pooling (Step 3)
  extract.py                  segmented-forward feature extraction with state snapshots
  probes.py                   H / H+ / S / HS / HG + shared block encoder (Step 4)
  train_eval.py               training, evaluation, shuffled/stale controls, lexical baseline (Step 5)
  report.py                   CSV + markdown tables + plots
scripts/                      CLI entry points for each stage
data/                         generated datasets + features (gitignore)
results/                      metrics.json per run + metrics.csv, summary.md, plots
```

## Running

### 1. Environment

**Linux + ROCm (RX 9070 XT 16 GB) — recommended for real runs (WSL2 or native):**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-rocm.txt      # torch (ROCm wheel) + transformers + fla
# verify GPU visibility (uses the existing Windows AMD driver via WSL2 passthrough; no driver changes):
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Windows / CPU — development and smoke tests only:**

```bash
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install transformers==5.16.1
```

No model fork or patching is needed: `transformers==5.16.1` ships pure-PyTorch fallbacks for the
GDN kernels, so the whole pipeline runs on CPU. With `fla` installed (Linux), the optimized
kernels are picked up automatically and state semantics are identical.

### 2. One-time model download

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B-Base', local_dir='models/Qwen3.5-0.8B-Base')"
```

### 3. Pipeline (identical commands on CPU/GPU; change `--device cuda` for GPU)

```bash
# end-to-end correctness check (~4 min CPU)
python scripts/generate_data.py --preset smoke
python scripts/extract_features.py --preset smoke --device cpu
python scripts/train_probes.py   --preset smoke --device cpu
python scripts/make_report.py    --tags 2k

# small 4K experiment: verify probes learn (~1 h CPU, minutes on GPU)
python scripts/generate_data.py --preset 4k-small
python scripts/extract_features.py --preset 4k-small --device cuda
python scripts/train_probes.py   --preset 4k-small --device cpu
python scripts/make_report.py    --tags 4k-small

# full grid (GPU): 4k -> 16k -> 64k, only after correctness is established
for p in 4k 16k 64k; do
  python scripts/generate_data.py --preset $p
  python scripts/extract_features.py --preset $p --device cuda
  python scripts/train_probes.py   --preset $p --device cpu
done
python scripts/make_report.py --tags 4k,16k,64k
```

Outputs: `results/metrics.csv`, `results/summary.md` (tables incl. controls),
`results/recall_vs_ctx.png` (the headline plot), `results/controls.png`.

### Known execution blocker (documented per the environment addendum)

This Windows machine has CPU-only torch; the RX 9070 XT is not reachable from native Windows
Python (no ROCm torch build for Windows; Triton/FLA unavailable). The sanctioned path per the
addendum is WSL2/Linux ROCm — no driver, BIOS, or Windows component changes are required
(WSL2 GPU paravirtualization reuses the installed AMD driver). Measured CPU extraction speed:
~300 tok/s (fp32) — fine for `smoke`/`4k-small`, not for the 16K/64K runs (~59M tokens total).

## Determinism

- Dataset: per-(task, split) `np.random.default_rng` seeded from `DATA_SEED=1234` (see `data_gen._split_seed`).
- Probes: `torch.manual_seed(42)` before init; batch order from a seeded numpy generator.
- Extraction: deterministic forward (eval mode, no dropout); all seeds recorded in `data/manifests/`.

## Cost accounting

- Feature storage per example: blocks (n_blocks×1024 fp16) + `r` (4608 fp32); 4K ≈ 140 KB, 64K ≈ 2.1 MB.
- Probe training: seconds to minutes per variant on CPU (heads are < 3.1M params; see `query_params` in metrics).
