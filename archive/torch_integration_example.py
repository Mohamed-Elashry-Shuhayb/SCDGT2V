
# ─────────────────────────────────────────────────────────────
#  How to use conditioning_bundle in PyTorch / HuggingFace
# ─────────────────────────────────────────────────────────────
import torch
from diffusion_adapter import DiffusionAdapter
from main import SCDGPipeline

pipeline = SCDGPipeline()
result   = pipeline.run("John gives Mary a book in the kitchen.")
adapter  = DiffusionAdapter(latent_h=64, latent_w=64, model_dim=768)
bundle   = adapter.prepare(result)
frame    = bundle.frames[0]

# ── Signal 1: text conditioning ────────────────────────────
from transformers import CLIPTokenizer, CLIPTextModel
tokenizer   = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder= CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

tokens   = tokenizer(frame.structured_prompt, return_tensors="pt", truncation=True)
with torch.no_grad():
    text_emb = text_encoder(**tokens).last_hidden_state   # (1, 77, 768)

# ── Signal 2: spatial attention masks ──────────────────────
masks_np = frame.spatial_masks            # numpy (N, H, W)
masks_t  = adapter.to_torch(             
    adapter.add_batch_dim(masks_np)       # (1, N, H, W)
)

# ── Signal 3: entity K/V injection ─────────────────────────
kv_np = frame.entity_kv                  # numpy (N, 768)
kv_t  = adapter.to_torch(
    adapter.add_batch_dim(kv_np)          # (1, N, 768)
)

# Prepend entity tokens to text sequence in cross-attention
# text_emb: (1, 77, 768)   kv_t: (1, N, 768)
augmented_context = torch.cat([kv_t, text_emb], dim=1)   # (1, 77+N, 768)

# ── Generate with your diffusion model ─────────────────────
# latents = model.generate(
#     encoder_hidden_states = augmented_context,
#     spatial_masks         = masks_t,
#     guidance_scale        = frame.cfg_scale,
#     num_frames            = frame.num_frames,
# )
