# Phase 0 Analysis — Recurrent-State-Conditioned Retrieval

Model: `Qwen/Qwen3.5-0.8B-Base` (frozen), 18 Gated DeltaNet + 6 full-attention layers.
Extraction and probing verified exact (`scripts_inspect/verify_extraction_equivalence.py`:
hidden max|diff| 8.6e-6, phi(S) relative max|diff| 5e-7 single-pass vs segmented).

Runs completed on CPU: `4k-small` (64/16/32 per task — pipeline validation) and
`4k` (800 train / 100 val / 200 test per task). 16K/64K require the ROCm/GPU path (documented in README).
All numbers below are test-set, n=200, 63 candidate blocks (random R@8 = 0.127).

## Full-4K results (condition = clean)

### trajectory ("Which parser are we debugging?")

| variant | R@1 | R@4 | R@8 | MRR |
|---|---|---|---|---|
| lexical(idf) | 0.020 | 0.105 | 0.180 | 0.089 |
| H | 0.600 | 0.880 | 0.945 | 0.732 |
| H+ | 0.640 | 0.900 | 0.940 | 0.769 |
| S | 0.665 | 0.905 | 0.960 | 0.784 |
| HS | **0.675** | **0.930** | **0.965** | **0.789** |
| HG | 0.595 | 0.865 | 0.935 | 0.722 |

### direct ("Which parser does project X use?")

| variant | R@1 | R@4 | R@8 | MRR |
|---|---|---|---|---|
| lexical(idf) | 0.025 | 0.130 | 0.220 | 0.110 |
| H | 0.160 | 0.390 | 0.620 | 0.315 |
| H+ | 0.165 | 0.400 | 0.615 | 0.311 |
| S | 0.150 | 0.410 | 0.645 | 0.317 |
| HS | 0.160 | 0.430 | 0.630 | 0.316 |
| HG | **0.235** | **0.535** | **0.680** | **0.390** |

## The five questions

**1. Does the recurrent state contain retrieval information not available from h?**

Two-part answer.

*For block retrieval at 4K: no measurable advantage.* HS beats both hidden baselines by only
+0.02 R@8 / +0.057 MRR over H (+0.025/+0.02 over parameter-matched H+); with n=200 these gaps
are ~1–1.5 standard errors. The task is essentially solved from hidden states alone (H = 0.945).

*But the state does carry example-specific information that a linear probe cannot read out of h.*
Direct decoding of binary attributes of the discourse-bound project code (parity/magnitude of its
number, alphabet half of its letter — derived labels independent of the retrieval geometry):

| attribute (chance=0.5) | phi(S) | h | phi(S)+h |
|---|---|---|---|
| number parity | 0.550 | 0.475 | 0.510 |
| tens digit ≥ 5 | **0.625** | 0.505 | 0.595 |
| letter ≥ M | **0.630** | 0.665 | 0.660 |

So the signal exists but is small at this readout granularity (~a few bits/query through
parameter-free pooling). A learned phi could plausibly extract more; that is Phase 1 territory.

**2. Is the effect specifically stronger on trajectory-conditioned retrieval?**
Yes — HS/HG vs both hidden baselines is positive only on trajectory (MRR +0.02..+0.06) while on
direct it is ~zero except HG which shines there (+0.075 MRR over every other probe). But see Q1:
the absolute sizes are too small for a strong claim.

**3. Does the effect increase with context length?**
Untested beyond 4K so far (16K/64K pending GPU runs). Two measured facts bound expectations:
(a) marker information persists in phi(S) with NO decay up to depth 3000 tokens
(`scripts_inspect/measure_gdn_memory.py`: separability ≈ 0.83–0.87 flat across 500/2000/3000
tokens — GDN does not simply forget);
(b) full-attention layers stamp discourse-salience into mid-sequence block hiddens causally
(see Q4 mechanism), so h is expected to stay strong at longer contexts until attention layers
become sparse relative to depth. The regime where state-conditioning should win — where block
hiddens are computed without causal sight of the context link — starts mattering under recency
truncation or streaming, not in plain batched prefill at these lengths.

**4. Do shuffled/stale controls support a causal interpretation?**
They exposed an important artifact instead. For S/HS/HG probes, replacing r with another
example's r (single-cycle derangement) or with stale deltas left metrics identical
(e.g. trajectory S: clean/shuffled/stale@64/@256/@1024 all 0.67/0.96; top-1 agreement 100%).
Diagnostics (`scripts_inspect/diagnose_controls.py`, `cross_pairing_test.py`):

- phi(S) vectors are near-identical across examples (pairwise cosine 0.989, norm CV 0.6%).
- Trained S-probe query vectors are *constant* across examples (pairwise cosine 0.99998);
  cross-pairing any query with any example's keys gives the same accuracy as self-pairing.
- Zeroing r collapses the S-probe to chance, noise hurts partially → the probe reads only the
  *shared* component of the input manifold, i.e., effectively a constant direction.

Conclusion: ranking was driven by **key-side geometry**. The target block is intrinsically
identifiable among parser-fact blocks because full-attention layers causally fused
"discourse-salient entity" into mid-sequence hidden states — no query-side information needed.
Our shuffle control could not falsify state-use because the probes never used state identity;
this is a general lesson: a shuffled-feature control must be paired with a check that the probe
actually depends on the feature per-example (we added such diagnostics).

**5. Is the signal strong enough to justify Phase 1?**
Not for replacing an attention layer with a state-conditioned retriever *in this benchmark
family*: at 4K, conditioning adds ≤2 points over a matched-capacity hidden baseline, and the
controls show the winning route bypasses state identity entirely. What Phase 0 justifies is a
narrower, sharper Phase 1:

- the state genuinely retains long-horizon content without decay (memory experiment), decodable
  above chance where h's linear readout fails (identity attributes);
- therefore Phase 1 should target regimes where block representations *lack* causal access to the
  discourse link — e.g., streaming/chunked indexing where blocks are encoded before the preamble
  is known, recency-truncated key encoders, or re-ranking among blocks sharing lexical structure —
  rather than plain offline prefill retrieval;
- before building that, one cheap decisive upgrade inside Phase 0: replace mean-pooling phi with
  a small trainable projection trained on the identity-decoding objective, then re-run the same
  benchmark grid on GPU (16K/64K) to see whether the HS−H gap grows once the state readout stops
  being the bottleneck.

## Methodological notes kept for provenance

- Block keys must be mean-pooled over the whole block (block-last-token keys sit on filler text
  and probes failed to learn — first 4k-small attempt).
- Probe training needed long schedules (≤100 epochs, patience 10) plus dropout 0.3 in query heads;
  at tiny n probes memorize silently (train loss 0.001) while scoring chance on test.
- Costs: extraction at ~600 tok/s (bf16 CPU); full 4K run ≈ 4.5 h wall-clock, features ≈ 200 MB.
