"""Runtime probe 2: load the real Qwen3.5-0.8B-Base, verify text-model extraction on CPU.

Checks:
1. Composite checkpoint loads with no missing language-model keys.
2. Tokenizer works; per-sentence tokenization is stable.
3. Short forward on CPU produces sane hidden states and 18 recurrent states of shape (1,16,128,128).
4. phi(S) pooling produces the expected 4608-dim vector.
"""

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicCache

LOCAL = "models/Qwen3.5-0.8B-Base"

tok = AutoTokenizer.from_pretrained(LOCAL)
s = "Project M2 uses parser SerdeX.\nWhich parser does project M2 use? Answer:"
ids = tok(s, add_special_tokens=False)["input_ids"]
print("tokenizer ok, n_tokens:", len(ids), "first ids:", ids[:8])

model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
    LOCAL, dtype=torch.float32, output_loading_info=True
)
missing = [k for k in info["missing_keys"] if "language_model" in k]
print("missing language_model keys:", len(missing), missing[:5])
assert not missing, "language model weights did not load!"

lm = model.model.language_model  # Qwen3_5TextModel
cfg = lm.config
linear_idx = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
print("n layers:", cfg.num_hidden_layers, "| linear layers:", len(linear_idx))
print("hidden:", cfg.hidden_size)

seq = torch.tensor([ids], dtype=torch.long)
cache = DynamicCache(config=cfg)
with torch.no_grad():
    out = lm(input_ids=seq, past_key_values=cache, use_cache=True)
h = out.last_hidden_state[0, -1]
print("h shape:", tuple(h.shape), "norm:", h.norm().item())

states = [cache.layers[i].recurrent_states[0] for i in linear_idx]
print("state[0] shape:", tuple(states[0].shape), "dtype:", states[0].dtype)

# phi pooling check
feats = []
for S in states:
    S = S[0].float()
    feats.extend([S.mean(dim=(0, 2)), S.mean(dim=(0, 1))])  # key profile, value profile
r = torch.cat(feats)
print("phi(S) dim:", r.numel(), "finite:", bool(torch.isfinite(r).all()), "std:", r.std().item())

del model
print("PROBE2 OK")
