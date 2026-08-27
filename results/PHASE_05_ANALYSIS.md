# Phase 0.5 Analysis — Causal Streaming-Key Retrieval

Status: pipeline implemented and gated; full 4K numbers land here when the background run
completes (`results/phase05/metrics_p05-4k.json`).

## 1. Exact causal-key extraction method

Every candidate key and query feature comes exclusively from a **truncated forward** that stops
at the retrieval boundary; layers at or beyond the boundary are never executed anywhere in the
Phase 0.5 pipeline. Keys are accumulated segment-by-segment as the sequence is prefilled:

```
for each aligned segment [pos, e):
    h_b, cache = forward_to_boundary(model, ids[:, pos:e], cache, pos)   # layers 0..TRUNC_AFTER
    block_sum += sum over tokens of blocks fully covered by this segment      # keys, causal
    snapshot phi(S_boundary), h at stale boundaries {T-1024, T-256, T-64}     # query side, causal
```

After `key_i` is stored it is never recomputed — the accumulator is only ever read.

## 2. Layer boundary and tensor semantics

* Hypothetical replacement site: **full-attention layer 11** (layers 3,7,11,15,19,23 are full attention).
* Boundary = **entry of layer 11**, i.e. outputs of decoder layers `0..10`
  (`TRUNC_AFTER = REPLACE_LAYER - 1` in `src/rsci/truncate.py`).
* Query-side `h`: residual stream entering layer 11 at the last token (**pre-final-norm**, width 1024);
  final RMSNorm belongs to later layers on purpose.
* Key encodings: token means of that same boundary hidden over each historical block's 64 tokens.
* Recurrent states: GDN layers `{0,1,2,4,5,6,8,9,10}` (9 states, `(16,128,128)` fp32 each),
  exactly those preceding the boundary. No layer ≥ 11 contributes to anything downstream of this module.

## 3. State representation (contract §3)

* `kind='mean'`: Phase 0-style mean pooling over heads → per-layer 256-d profile concat → r ∈ R^2304,
  parameter-free.
* `kind='learned'`: per-(layer,head) marginal profiles (dk-mean ‖ dv-mean = 256 dims) →
  LayerNorm → Linear(36864→64) → GELU → Linear(64→256) ⇒ r ∈ R^256.
  Trainable encoder parameters ≈ **2.37 M** (reported per probe in metrics JSON under
  `params.state_encoder`; the Phase 0 near-constant-query failure motivated this alternative).

Probe variants unchanged: H, H+ (parameter-matched to HS), S, HS, HG; shared trainable block-key
encoder; identical candidates (63) and top-k budgets for every variant and kind.

## 4. Causality / equivalence tests (`scripts_inspect/test_causal_keys.py`, hard gate)

| Test | Assertion | Result |
|---|---|---|
| T1 | state snapshots differ when futures differ (leak detector sanity) | PASS |
| T2a | segmented vs single-pass boundary hidden: max abs diff | 3.9e-3 (bf16 kernels) |
| T2b | chained-batch snapshots vs one-segment-at-a-time: max diff | 0.0 |
| T2c | snapshots at different depths are distinct | PASS |
| T3 | block-sum keys batched-with-others vs solo: relative diff | 0.0 |

The dataset adds disjoint-by-construction entity namespaces (train vs val/test pools rebuilt on
an enlarged project-code space ≥170k codes; asserted overlap = 0 at generation time in
`data/manifests/p05.json`).

## 5. Mandatory controls wired into training (contract §5)

For every state-conditioned variant/kind automatically:
shuffled-r, zero-r, stale@{64,256,1024}, query-vector cosine across examples, cross-pairing
(i-th query vs j-th keys, M=48). A gain counts ONLY if shuffled/zero remove a meaningful portion
of it; `example_dependent_queries` flag records whether queries actually vary per example.

## 6. Results (4K, n=200 test, bootstrap 95% CIs; full JSON: `results/phase05/metrics_p05-4k.json`)

Random R@8 = 0.127; lexical(idf) R@1 0.015 / R@8 0.130 (still weak ✓).

### trajectory ("Which parser are we debugging?") — SATURATED

| kind | variant | R@1 | R@4 | R@8 | MRR | shuffled | zero | q-cos | ex-dep |
|---|---|---|---|---|---|---|---|---|---|
| mean | H | 0.955 | 0.995 | 1.000 | 0.974 | – | – | – | – |
| mean | H+ | 0.960 | 0.995 | 1.000 | 0.976 | – | – | – | – |
| mean | S | 0.960 | 0.995 | 1.000 | 0.978 | 1.000 | 0.995 | 0.99981 | ✗ |
| mean | HS | 0.955 | 1.000 | 1.000 | 0.974 | 1.000 | 1.000 | 0.99988 | ✗ |
| mean | HG | 0.950 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 0.99913 | ✗ |
| learned | HG | 0.960 | 1.000 | 1.000 | 0.978 | 1.000 | 1.000 | 0.99930 | ✗ |

All variants sit at the ceiling with overlapping CIs [1.000, 1.000]: boundary-restricted hidden
states alone solve this task completely at 4K, so the state-benefit gate is **untestable** on
this task regardless of truncation.

### direct ("Which parser does project X use?") — the discriminative cell

| kind | variant | R@1 | R@4 | R@8 (CI95) | MRR | shuffled | zero |
|---|---|---|---|---|---|---|---|
| mean | H | 0.545 | 0.880 | 0.955 [0.925,0.980] | 0.694 | – | – |
| mean | H+ | 0.505 | 0.855 | 0.930 [0.895,0.960] | 0.667 | – | – |
| mean | S | 0.275 | 0.665 | 0.850 [0.800,0.895] | 0.472 | 0.405 | 0.015 |
| mean | HS | 0.475 | 0.825 | 0.950 [0.915,0.975] | 0.639 | 0.950 | 0.960 |
| mean | HG | 0.430 | 0.865 | 0.960 [0.930,0.985] | 0.627 | 0.955 | 0.960 |
| learned | S | 0.285 | 0.670 | 0.865 [0.815,0.910] | 0.481 | 0.425 | 0.290 |
| learned | HG | 0.630 | 0.910 | 0.980 [0.960,0.995] | 0.760 | 0.980 | 0.945 |
| learned | HS | (diverged: 0.045/0.595) | | | | 0.595 | 0.590 |

Diagnostics that matter:

* **Direct-task state probes DO read their own state now**: S-mean keeps only 0.405 R@8 under
  shuffled state and 0.015 under zero-state; query cosine across examples 0.62–0.68 (Phase 0 had
  0.99998); cross-pairing self/cross = 0.85/0.50. The Phase 0 constant-query artifact is gone —
  the causal-key redesign plus entity-disjoint data produced genuinely state-using probes.
* But the only clean-above-hidden result, learned/HG at 0.980 vs H 0.955, is +2.5 pts with
  overlapping CIs, shuffled/zero-stable, and its sibling learned/HS diverged outright
  (training instability with the joint encoder at this LR schedule) — three strikes per §7.

## 7. Verdict: hypothesis UNSUPPORTED on the corrected benchmark (null), one cell untestable

Gate-by-gate (contract §7):

1. *HS/HG > H/H+ beyond noise* — FAIL. Trajectory ceiling; direct best state result is within
   H's CI and fragile (see 3).
2. *Advantage stronger on trajectory* — UNTESTABLE (ceiling).
3. *Shuffled/zero removes the advantage* — MOOT for HS/HG; where state is causally used
   (S-mean/S-learned on direct) shuffling does crater performance, confirming the controls work,
   but those probes score BELOW hidden-only (0.85–0.865 vs 0.955).
4. *Learned encoder yields example-dependent queries* — PASS on direct (cos 0.32–0.68), FAIL on
   trajectory (≥0.999, collapse-to-shared-direction recurs whenever h suffices).
5. *No candidate-key shortcut* — PASS: distinct from Phase 0, keys no longer carry target
   identity usable by constant queries (cross≠self where state matters; lexical stays weak;
   disjoint entities).

Interpretation: with keys made strictly causal at an actual replacement boundary and entities
disjointed, **boundary hidden states alone dominate; adding recurrent state neither matches nor
beats them beyond noise anywhere it can be tested**. The one qualitative positive replicated
from Phase 0 is scale-limited: state-only decoding carries real example-specific information
(it degrades under shuffling/zeros and beats lexical by a wide margin) but strictly less than
what the layer-10 residual stream exposes.

Recommended next steps (not executed): harden learned/HG stability (lower LR / separate encoder
schedule) before declaring even the marginal +2.5 pt dead; break the trajectory ceiling with
harder negatives (target fact surrounded by parser bindings of * discourse-salient* distractor
projects) so the gate becomes measurable.

---

## 8. Preserved Phase 0 findings (unchanged)

* The Phase 0 benchmark was **invalid for the main causal claim**: candidate keys were encoded by
  representations already contextualized by deeper full-attention layers, so target identity was
  recoverable from keys with an effectively constant query (cross-pairing = self-pairing accuracy;
  query cosine 0.99998). Shuffled/stale controls therefore could not reduce performance there.
* GDN recurrent state nonetheless carried decodable long-range entity information not linearly
  exposed in `h` (attribute decoding: parity 0.55/0.625/0.63 vs h ~0.5 on two attributes).
* The 500/2000/3000-token marker experiment showed no measurable degradation **for that specific
  probe/task only**; do not generalize this to universal lossless/non-decaying memory.
