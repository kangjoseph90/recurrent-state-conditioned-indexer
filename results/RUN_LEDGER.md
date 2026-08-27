# Run ledger — what was executed, at what cost

Hardware context: development on Windows CPU (12 logical cores, bf16 torch); RX 9070 XT present
but only reachable via the documented WSL2/ROCm path (not used for the runs below).
All times are wall-clock on that CPU.

## Phase 0 (contextualized-key benchmark; superseded benchmark, findings preserved)

| preset | task/split sizes | extraction | probe training |
|---|---|---|---|
| smoke (2K ctx) | 6/3/6 × {direct, trajectory} | ~300 tok/s (fp32) | seconds per variant |
| 4k-small | 64/16/32 per task | ~315 tok/s (fp32) | ~15 min all variants |
| 4k (headline) | 800/100/200 per task | 538–677 tok/s (bf16; 5.9M tokens/side) | ~25 min all 6 variants |

Phase 0 4K totals: extraction ≈ 3.6 h (9.0M tokens both tasks), features ≈ 350 MB.
Seeds: data `DATA_SEED=1234` (+crc32 per task/split), probes `torch.manual_seed(42)`.

## Phase 0.5 (causal keys at the layer-11 boundary)

Truncated network (layers 0..10) runs ≈ 2.2× faster than the full stack:

| split | examples | seconds | tok/s (derived) |
|---|---|---|---|
| p05-4k trajectory train/val/test | 800/100/200 | 2361/285/569 | ≈1387 |
| p05-4k direct train/val/test | 800/100/200 | 2319/285/564 | ≈1412 |

Phase 0.5 4K totals: extraction ≈ 1.8 h (9.0M tokens), artifacts ≈ 596 MB
(mostly per-(layer,head) profile memmaps incl. 3 stale snapshots for val/test).
Probe grid: 2 tasks × 2 state kinds × 5 variants = 20 trainings + controls ≈ 1.2 h.
Seeds identical to Phase 0 conventions; entity pools from `data/pools/p05.json`
(deterministically rebuildable, generated once and asserted disjoint at generation time).

## Headline numbers (see the analysis docs for tables + CIs)

* Phase 0 (invalid for the causal claim): 4K trajectory HS R@8 0.965 vs H 0.945 — gain later
  shown to ride a key-side shortcut (constant queries retrieve correctly).
* Phase 0.5 (causal keys): trajectory saturates (all variants R@8 = 1.000); direct gives a clean
  null — best state-conditioned result 0.980 (learned HG) vs H 0.955 with overlapping CIs and
  controls that do not attribute it to state.
* Replicated positive: GDN state stores long-range entity information decodable above chance
  where `h`'s linear readout fails (attribute decoding ≈ 0.62–0.63 vs ≈ 0.5).

Verdicts and tables: `results/ANALYSIS.md` (Phase 0), `results/PHASE_05_ANALYSIS.md` (Phase 0.5),
`results/metrics.csv` + `results/summary.md` + plots (Phase 0 grid),
`results/phase05/metrics_p05-4k.{json,csv}` (Phase 0.5).
