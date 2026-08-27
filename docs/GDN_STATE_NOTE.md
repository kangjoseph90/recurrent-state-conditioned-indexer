# Qwen3.5 Gated DeltaNet: State Representation and Extraction (Phase 0 Note)

Model under study: **`Qwen/Qwen3.5-0.8B-Base`** (frozen). All statements below were verified against
`transformers==5.16.1` (`src/transformers/models/qwen3_5/modeling_qwen3_5.py`, identical to `main` at
the time of writing; reference copies are kept in `refs/`), and validated at runtime with
`scripts_inspect/probe_tiny_gdn.py`.

## 1. Model composition

The checkpoint is a composite (natively multimodal) model:

```
Qwen3_5ForConditionalGeneration
├── model.visual                 (vision tower, unused in this experiment)
├── model.language_model         Qwen3_5TextModel   ← what we run
└── lm_head
```

For text-only work we load the composite checkpoint and run `model.model.language_model`
(a `Qwen3_5TextModel`) directly with `input_ids`. `Qwen3_5TextModel.forward` returns
`last_hidden_state` (after the final RMSNorm, i.e. the lm_head input) and the `past_key_values`
cache. Text stack of the 0.8B checkpoint (`text_config`):

| Property | Value |
|---|---|
| hidden_size | 1024 |
| num_hidden_layers | 24 |
| layer_types | 3× `linear_attention` + 1× `full_attention`, repeated 6× → **18 GDN + 6 attention layers** (indices 3,7,11,15,19,23 are full attention) |
| attention | 8 Q heads × 256 dim, 2 KV heads (GQA), partial RoPE 0.25, θ=1e7, sigmoid output gate |
| linear_num_key_heads / linear_key_head_dim | 16 / 128 (key_dim = 2048) |
| linear_num_value_heads / linear_value_head_dim | 16 / 128 (value_dim = 2048) |
| linear conv | depthwise causal conv1d, kernel 4, SiLU, applied to the packed qkv before splitting |
| max_position_embeddings | 262,144 |
| MLP | SwiGLU, intermediate 3584 |

## 2. Gated DeltaNet layer (`Qwen3_5GatedDeltaNet`)

Per linear-attention layer:

1. `in_proj_qkv: 1024 → 6144` produces packed q (2048), k (2048), v (2048); reshaped to
   `(B, T, 16 heads, 128)`. `in_proj_z: 1024 → 2048` is the output gate, `in_proj_b: 1024 → 16`
   the delta-rate logits β, `in_proj_a: 1024 → 16` the decay logits.
2. A causal depthwise conv (kernel 4) + SiLU mixes qkv over the last 3 tokens before the split
   (its rolling window is carried in `conv_states`).
3. Decay per head: `g_t = -exp(A_log) * softplus(a_t + dt_bias)` (input-dependent, fp32 math).
4. q and k are L2-normalized (in-kernel, matching FLA semantics); then, per token t
   (from `torch_recurrent_gated_delta_rule`, fp32):

```
S_t   = S_{t-1} * exp(g_t)                       # forgetting (per head, scalar per head/token)
kv_mem = S_{t-1}^T k_t                           # read: sum over key dim  -> (H, dv)
delta  = (v_t - kv_mem) * sigmoid(beta_t)        # correction
S_t    = S_t + k_t ⊗ delta                       # write: outer product over (dk, dv)
o_t    = S_t^T q_t / sqrt(dk)
```

5. Output: `RMSNormGated(o, silu(z))` then `out_proj: 2048 → 1024`.

**State semantics:** `S` is a linear associative memory per head: rows are indexed by the (l2-normalized)
key direction, columns by value features. Reading `o = S^T q` is attention over everything written so
far, with exponential decay by token age and input-dependent write strength β. The final-layer hidden
state `h` only reaches this memory through 24 layers of mixing; the raw `S` of each GDN layer is a
*different, additive* view of history that is never exposed in `h` directly.

## 3. State shapes and where the state lives

* Per GDN layer: **`S ∈ (batch, num_v_heads=16, head_k_dim=128, head_v_dim=128)`**, fp32
  (both the torch fallback and the cache buffers; 18 layers × 16×128×128 × 4 B ≈ 18.9 MB per
  sequence — trivial to snapshot).
* Conv state per layer: `(batch, conv_dim=6144, kernel=4)`.
* Storage: a config-aware **`DynamicCache`** (`transformers.cache_utils`). Per layer `i`,
  `cache.layers[i]` is a `LinearAttentionLayer` (or `LinearAttentionAndFullAttentionLayer`) with
  *dict* attributes `conv_states[0]` and `recurrent_states[0]` (keyed by `state_idx`; only 0 is used
  by this model). The GDN forward writes via `cache.update_recurrent_state(last_recurrent_state, layer_idx)`
  which **copies in-place into a static buffer** — snapshots must clone.

## 4. Extraction point (no fork, no hooks needed)

`Qwen3_5GatedDeltaNet.forward` always computes `last_recurrent_state` when a cache is passed
(`output_final_state = cache_params is not None`) and stores it. Therefore, after a forward call on a
segment `[s, t)`, `cache.layers[i].recurrent_states[0]` holds exactly `S` after token `t-1` for every
linear layer `i`. Segmenting the forward is mathematically exact for GDN (linear recurrence, initial
state carried through `initial_state`), for the conv (left context carried in `conv_states`), and for
attention (standard incremental prefill). Verified empirically: single-pass vs. segmented max
|diff| ≈ 1e-9 on states, ≈ 1e-6 on hidden states.

Extraction recipe per sequence (batch size B, all sequences same length):

1. Build `DynamicCache(config=text_config)`; call `language_model(input_ids=..., past_key_values=cache,
   use_cache=True, position_ids=...)` segment by segment.
2. After the segment ending at the query position, snapshot
   `r_l = cache.layers[l].recurrent_states[0].detach().clone()` for the 18 linear layers → move to CPU.
3. `h = out.last_hidden_state[:, t_query]` (final-normed hidden at the query's last token).
4. Earlier snapshots at `t_query − δ` give stale states `S_{t−δ}` for the control experiments.

**Kernels:** the FLA/Triton kernels (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`,
`causal_conv1d`) are *optional* (`@use_kernel_func_from_hub_with_fallback(..., "fla")`); pure-PyTorch
fallbacks ship in the modeling file, so the pipeline runs on CPU/Windows for development and on
ROCm/Linux (with `fla` installed) for speed. The state semantics are identical in both paths
(same fp32 recurrence).

## 5. Compact state representation `r = phi(S)`

Phase 0 uses a parameter-free pooling (documented in `src/rsci/extract.py`):

```
per GDN layer l:  S_l ∈ (16, 128, 128)
   key-profile   κ_l = mean over (heads, value_dim)   -> (128,)   # aggregate key occupancy
   value-profile υ_l = mean over (heads, key_dim)     -> (128,)   # content readable by a uniform query
r = concat_l [κ_l ; υ_l] ∈ R^{18 × 256 = 4608}
```

No learned state encoder in Phase 0; the probes' first affine layer is the only learned transform of `r`.
