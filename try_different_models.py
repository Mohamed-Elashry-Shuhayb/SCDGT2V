"""
try_different_models.py
========================
Compare three Text-to-Video models:
1. CogVideoX-5B
2. LTX-Video
3. HunyuanVideo

Outputs are stored in separate directories:
- output_videos_cogvideox_5b/
- output_videos_ltx_video/
- output_videos_hunyuanvideo/
"""

import os
import sys
import time
import argparse
import socket
import torch

# Set a default socket timeout to prevent Hugging Face download threads from hanging indefinitely
socket.setdefaulttimeout(60)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Project imports
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter
from test_sentences import TEST_SUITE_100 as TEST_SUITE

SEED = 42
NUM_FRAMES = 49

def load_cogvideox_5b(device="cuda"):
    print(f"\n[model] Loading CogVideoX-5B on {device}...")
    from diffusers import CogVideoXPipeline
    pipe = CogVideoXPipeline.from_pretrained(
        "THUDM/CogVideoX-5b",
        torch_dtype=torch.float16 if "cuda" in device else torch.float32
    )
    if "cuda" in device:
        pipe = pipe.to(device)
        try:
            pipe.enable_model_cpu_offload()
        except Exception as e:
            print(f"Warning: CPU offload failed: {e}")
    return pipe

def load_ltx_video(device="cuda"):
    print(f"\n[model] Loading LTX-Video on {device}...")
    from diffusers import LTXPipeline
    pipe = LTXPipeline.from_pretrained(
        "Lightricks/LTX-Video",
        torch_dtype=torch.bfloat16 if "cuda" in device else torch.float32
    )
    if "cuda" in device:
        pipe = pipe.to(device)
        try:
            pipe.enable_model_cpu_offload()
        except Exception as e:
            print(f"Warning: CPU offload failed: {e}")
    return pipe

def load_hunyuanvideo(device="cuda"):
    print(f"\n[model] Loading HunyuanVideo on {device}...")
    from diffusers import HunyuanVideoPipeline
    pipe = HunyuanVideoPipeline.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo",
        torch_dtype=torch.bfloat16 if "cuda" in device else torch.float32
    )
    if "cuda" in device:
        pipe = pipe.to(device)
        try:
            pipe.enable_model_cpu_offload()
        except Exception as e:
            print(f"Warning: CPU offload failed: {e}")
    return pipe

def generate_cogvideox_5b(pipe, prompt, out_path, cfg_scale, device="cuda"):
    from diffusers.utils import export_to_video
    generator = torch.Generator(device=device).manual_seed(SEED)
    print(f"  Generating CogVideoX-5B...")
    print(f"    prompt: {prompt[:70]}...")
    print(f"    cfg: {cfg_scale}  steps: 50")
    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            num_frames=NUM_FRAMES,
            num_inference_steps=50,
            guidance_scale=cfg_scale,
            generator=generator,
        )
    elapsed = time.time() - t0
    frames = result.frames[0]
    export_to_video(frames, out_path, fps=8)
    print(f"    saved: {out_path} ({elapsed:.1f}s)")

def generate_ltx_video(pipe, prompt, out_path, cfg_scale, device="cuda"):
    from diffusers.utils import export_to_video
    generator = torch.Generator(device=device).manual_seed(SEED)
    print(f"  Generating LTX-Video...")
    print(f"    prompt: {prompt[:70]}...")
    # LTX-Video works best with low CFG (e.g. 3.0) and 30 steps
    # LTX-Video requires height/width multiples of 32
    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            height=480,
            width=704,  # multiple of 32
            num_frames=NUM_FRAMES,
            num_inference_steps=30,
            guidance_scale=3.0,
            generator=generator,
        )
    elapsed = time.time() - t0
    frames = result.frames[0]
    export_to_video(frames, out_path, fps=8)
    print(f"    saved: {out_path} ({elapsed:.1f}s)")

def generate_hunyuanvideo(pipe, prompt, out_path, cfg_scale, device="cuda"):
    from diffusers.utils import export_to_video
    generator = torch.Generator(device=device).manual_seed(SEED)
    print(f"  Generating HunyuanVideo...")
    print(f"    prompt: {prompt[:70]}...")
    # HunyuanVideo works well with 6.0 CFG and 30 steps
    # HunyuanVideo requires height/width multiples of 16
    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            height=480,
            width=720,  # multiple of 16
            num_frames=NUM_FRAMES,
            num_inference_steps=30,
            guidance_scale=6.0,
            generator=generator,
        )
    elapsed = time.time() - t0
    frames = result.frames[0]
    export_to_video(frames, out_path, fps=8)
    print(f"    saved: {out_path} ({elapsed:.1f}s)")

def main():
    parser = argparse.ArgumentParser(description="Run comparison across 3 video diffusion models")
    parser.add_argument("--model", type=str, default="all", choices=["cogvideox_5b", "ltx_video", "hunyuanvideo", "all"])
    parser.add_argument("--n", type=int, default=3, help="Number of test cases to run")
    parser.add_argument("--device", type=str, default="cuda", help="Device: cuda or cpu")
    args = parser.parse_args()

    n = min(max(1, args.n), len(TEST_SUITE))
    suite = TEST_SUITE[:n]

    scdg_pipeline = SCDGPipeline(use_llm=True)
    adapter = DiffusionAdapter(latent_h=32, latent_w=32, model_dim=768)

    models_to_run = [args.model] if args.model != "all" else ["cogvideox_5b", "ltx_video", "hunyuanvideo"]

    for model_name in models_to_run:
        out_dir = os.path.join(HERE, f"output_videos_{model_name}")
        os.makedirs(out_dir, exist_ok=True)

        # Lazy load model to avoid VRAM overload
        if model_name == "cogvideox_5b":
            pipe = load_cogvideox_5b(args.device)
            gen_fn = generate_cogvideox_5b
        elif model_name == "ltx_video":
            pipe = load_ltx_video(args.device)
            gen_fn = generate_ltx_video
        elif model_name == "hunyuanvideo":
            pipe = load_hunyuanvideo(args.device)
            gen_fn = generate_hunyuanvideo

        print("\n" + "="*60)
        print(f" Running model: {model_name} (Saving to {out_dir}/)")
        print("="*60)

        for entry in suite:
            tid, category, raw_prompt = entry[0], entry[2], entry[3]
            print(f"\n[{tid}] {category} | {raw_prompt}")

            # SCDG prompts
            pipeline_result = scdg_pipeline.run(raw_prompt)
            bundle = adapter.prepare(pipeline_result)
            frame = bundle.frames[0]
            scdg_prompt = frame.structured_prompt
            scdg_cfg = frame.cfg_scale

            base_path = os.path.join(out_dir, f"baseline_{tid}.mp4")
            scdg_path = os.path.join(out_dir, f"scdg_{tid}.mp4")

            # Run baseline
            print(f"  Baseline generation...")
            gen_fn(pipe, raw_prompt, base_path, cfg_scale=7.5, device=args.device)

            # Run SCDG
            print(f"  SCDG generation...")
            gen_fn(pipe, scdg_prompt, scdg_path, cfg_scale=scdg_cfg, device=args.device)

        # Free memory before loading the next model
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nAll models and test cases completed.")

if __name__ == "__main__":
    main()
