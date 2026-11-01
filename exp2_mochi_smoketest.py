"""Mochi-1 smoke test: load model + generate ONE short video to validate feasibility."""
import time, torch
from pathlib import Path
from diffusers import MochiPipeline
from diffusers.utils import export_to_video

OUT = Path("exp2_outputs/Mochi/_smoketest.mp4")
OUT.parent.mkdir(parents=True, exist_ok=True)

print("⏳ Loading Mochi-1 (genmo/mochi-1-preview, bf16)...")
t0 = time.time()
pipe = MochiPipeline.from_pretrained(
    "genmo/mochi-1-preview", variant="bf16", torch_dtype=torch.bfloat16
)
pipe.enable_vae_tiling()
try:
    pipe.enable_model_cpu_offload()
    print("   ✅ model cpu offload enabled")
except Exception as e:
    pipe.to("cuda")
    print(f"   ⚠️ offload unavailable ({e}); moved to cuda")
print(f"✅ Loaded in {time.time()-t0:.1f}s")

prompt = "John throws ball to Mary who catches and throws to David"
print(f"🎬 Generating (num_frames=37, steps=20) ...")
t0 = time.time()
frames = pipe(prompt, num_frames=37, num_inference_steps=20).frames[0]
dur = time.time() - t0
export_to_video(frames, str(OUT), fps=30)
print(f"✅ Saved {OUT} | {len(frames)} frames | {dur:.1f}s gen")
print(f"⏱️ ~{dur/20:.1f}s/step → full 24-video run est ~{dur*24/60:.0f} min (at these settings)")
