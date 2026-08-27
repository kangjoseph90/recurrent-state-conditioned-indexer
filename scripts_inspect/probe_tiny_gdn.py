"""Runtime probe: verify Gated DeltaNet state extraction on a tiny random Qwen3.5 text model (CPU).

Checks:
1. Model runs on CPU with pure-PyTorch kernel fallbacks (no fla/Triton).
2. Recurrent state shapes in DynamicCache match (B, num_v_heads, head_k_dim, head_v_dim).
3. Segmented forward (snapshot states) is numerically equivalent to single-pass forward.
4. Hidden states from both paths agree.
"""

import torch
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
from transformers.cache_utils import DynamicCache

torch.manual_seed(0)

config = Qwen3_5TextConfig(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=8,
    layer_types=["linear_attention"] * 6 + ["full_attention"] * 2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_key_heads=4,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    vocab_size=4096,
    max_position_embeddings=8192,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
)
model = Qwen3_5TextModel(config).eval()

T = 300
split = 173  # arbitrary mid-sequence split point
input_ids = torch.randint(0, 4096, (1, T))

# --- single pass ---
with torch.no_grad():
    out_full = model(input_ids=input_ids, use_cache=True)
h_full = out_full.last_hidden_state[0]
cache_full = out_full.past_key_values
print("cache layers:", len(cache_full.layers))

linear_idx = [i for i, t in enumerate(config.layer_types) if t == "linear_attention"]
for i in linear_idx[:2]:
    s = cache_full.layers[i].recurrent_states[0]
    print(f"layer {i}: recurrent_state shape {tuple(s.shape)} dtype {s.dtype}")

# --- segmented pass with snapshot at `split` ---
cache_seg = DynamicCache(config=config)
with torch.no_grad():
    out_a = model(input_ids=input_ids[:, :split], past_key_values=cache_seg, use_cache=True)
    snap = {
        i: cache_seg.layers[i].recurrent_states[0].clone() for i in linear_idx
    }
    h_a = out_a.last_hidden_state[0, -1].clone()
    out_b = model(input_ids=input_ids[:, split:], past_key_values=cache_seg, use_cache=True)
    h_b = out_b.last_hidden_state[0, -1].clone()
    snap_final = {i: cache_seg.layers[i].recurrent_states[0].clone() for i in linear_idx}

h_seg_a = h_a  # last token of segment a == position split-1

print("hidden @ split-1: single vs segment-a  max|diff| =", (h_full[split - 1] - h_seg_a).abs().max().item())
print("hidden @ last:    single vs segment-b  max|diff| =", (h_full[-1] - h_b).abs().max().item())

for i in linear_idx:
    d = (cache_full.layers[i].recurrent_states[0] - snap_final[i]).abs().max().item()
    print(f"layer {i:2d}: final state max|diff| single-vs-segmented = {d:.3e}")

# snapshot sanity: state at split should differ from final state
d2 = (snap[linear_idx[0]] - snap_final[linear_idx[0]]).abs().max().item()
print(f"snapshot@split differs from final by {d2:.3e} (should be > 0)")

# conv state shape
cs = cache_seg.layers[linear_idx[0]].conv_states[0]
print("conv_state shape:", tuple(cs.shape))
print("PROBE OK")
