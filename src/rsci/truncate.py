"""Phase 0.5: truncated forwards at a hypothetical sparse-retrieval boundary.

Boundary definition (documented contract):

  * We designate full-attention layer ``REPLACE_LAYER = 11`` (one of the six full-attention
    layers at indices 3, 7, 11, 15, 19, 23) as the hypothetical site replaced by a
    state-conditioned sparse retriever.
  * The retrieval boundary is the ENTRY of that layer: everything computable by running
    decoder layers ``0 .. TRUNC_AFTER (= REPLACE_LAYER - 1 = 10)``
    - residual-stream hidden states entering layer 11 (h, width 1024),
    - GDN recurrent states of every linear layer <= 10, i.e. indices {0,1,2,4,5,6,8,9,10}.
  * No representation produced by layer >= 11 is ever readable through this path, so
    candidate keys cannot be contextualized by deeper full-attention layers. This removes the
    Phase 0 shortcut (discourse-salience stamped into keys by later attention layers).

The loop below replicates ``Qwen3_5TextModel.forward`` but stops early; it reuses the model's
own modules (embeddings, rotary, decoder layers, DynamicCache) rather than any fork.
"""

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

REPLACE_LAYER = 11          # hypothetical sparse-attention replacement site (full attention)
TRUNC_AFTER = REPLACE_LAYER - 1


def boundary_gdn_indices(config) -> list[int]:
    """Linear-attention layers with index <= TRUNC_AFTER."""
    return [i for i, t in enumerate(config.layer_types[:TRUNC_AFTER + 1]) if t == "linear_attention"]


@torch.inference_mode()
def forward_to_boundary(lm, input_ids: torch.Tensor, past_key_values: DynamicCache | None,
                        start_pos: int):
    """Run decoder layers 0..TRUNC_AFTER over ``input_ids`` continuing ``past_key_values``.

    Returns ``(hidden_states_at_boundary, past_key_values)`` where hidden_states correspond to
    the residual stream entering layer REPLACE_LAYER (no final norm applied - final norm lives
    behind the boundary on purpose).
    """
    cfg = lm.config
    assert input_ids.ndim == 2
    device = input_ids.device
    inputs_embeds = lm.embed_tokens(input_ids)
    B, T = input_ids.shape

    if past_key_values is None:
        past_key_values = DynamicCache(config=cfg)

    position_ids = torch.arange(start_pos, start_pos + T, device=device)[None, :]
    # Qwen3.5 uses mrope-shaped ids: (temporal, height, width); text-only replicates main path
    pos_full = position_ids[None, ...].expand(4, B, -1)
    text_position_ids = pos_full[0]
    mrope_position_ids = pos_full[1:]

    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "past_key_values": past_key_values,
        "position_ids": text_position_ids,
    }
    causal_mask_mapping = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }

    hidden_states = inputs_embeds
    position_embeddings = lm.rotary_emb(hidden_states, mrope_position_ids)
    for i in range(TRUNC_AFTER + 1):
        hidden_states = lm.layers[i](
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping[cfg.layer_types[i]],
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
    return hidden_states, past_key_values
