"""
attention_processor.py
======================
Phase 6: Custom Cross-Attention Injection for SCDG-T2V.

This module provides a custom `AttentionProcessor` for diffusers.
It allows injecting the SCDG entity K/V embeddings and spatial masks 
directly into the cross-attention layers of diffusion models like CogVideoX.

Usage:
    from diffusers import CogVideoXPipeline
    from attention_processor import SCDGAttentionProcessor
    
    pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b")
    
    # Apply custom processor
    pipe.transformer.set_attn_processor(
        SCDGAttentionProcessor(
            spatial_masks=frame.spatial_masks,  # (N, H, W)
            entity_kv=frame.entity_kv,          # (N, dim)
            scale=1.0
        )
    )
"""

import torch
import torch.nn as nn
from typing import Optional

class SCDGAttentionProcessor:
    """
    Custom Attention Processor that injects SCDG spatial masks and entity embeddings.
    When attached to a diffusers model, it modifies the attention mechanism:
    
    1. Augments the context: `augmented_context = [entity_kv, text_embeddings]`
    2. Modifies attention weights using `spatial_masks` so that the model
       pays more attention to the specific entity tokens in the corresponding
       spatial regions.
    """

    def __init__(self, spatial_masks: Optional[torch.Tensor] = None, entity_kv: Optional[torch.Tensor] = None, scale: float = 1.0):
        self.spatial_masks = spatial_masks  # (N, H, W)
        self.entity_kv = entity_kv          # (N, D)
        self.scale = scale

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        
        # If no encoder_hidden_states, this is a self-attention layer. Standard behavior.
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
            is_cross_attention = False
        else:
            is_cross_attention = True

        # Phase 6 Core Concept: 
        # Only inject if this is a cross-attention layer and we have SCDG signals
        if is_cross_attention and self.entity_kv is not None:
            # 1. Prepend Entity K/V to text context
            # hidden_states: (B, seq_len, dim)
            # encoder_hidden_states: (B, text_len, dim)
            # self.entity_kv: (N, dim) -> (1, N, dim) -> (B, N, dim)
            
            B = encoder_hidden_states.shape[0]
            N = self.entity_kv.shape[0]
            
            # Ensure entity_kv is on the same device/dtype
            kv = self.entity_kv.to(encoder_hidden_states.device, dtype=encoder_hidden_states.dtype)
            
            # Match batch size if needed
            if kv.dim() == 2:
                kv = kv.unsqueeze(0).expand(B, -1, -1)
                
            # Combine: (B, N + text_len, dim)
            augmented_context = torch.cat([kv, encoder_hidden_states], dim=1)
            
            # Use augmented context for K and V
            key = attn.to_k(augmented_context)
            value = attn.to_v(augmented_context)
        else:
            # Standard K/V projection
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)

        query = attn.to_q(hidden_states)

        # Reshape for multi-head attention
        batch_size, sequence_length, _ = hidden_states.shape
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # Compute Attention scores
        attention_probs = attn.get_attention_scores(query, key, attention_mask)

        # 2. Inject Spatial Masks (Layout Control)
        # We increase the attention scores for entity tokens in the regions defined by spatial_masks.
        if is_cross_attention and self.spatial_masks is not None:
            # Note: Implementing spatial injection requires matching `sequence_length` (which is H*W in image/video latent space)
            # to the spatial masks shape.
            # This is a scaffolding placeholder for the complex tensor reshaping.
            
            # spatial_masks: (N, H_mask, W_mask) -> flatten to (N, seq_len)
            # We add a bias to `attention_probs[:, :, :, :N]` (the prepended entity tokens)
            
            # Example (pseudo-code):
            # mask_bias = prepare_mask_for_attn(self.spatial_masks, seq_len)
            # attention_probs[:, :, :, :N] += mask_bias * self.scale
            pass

        # Compute output
        hidden_states = torch.matmul(attention_probs, value)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        # Linear projection out
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states
