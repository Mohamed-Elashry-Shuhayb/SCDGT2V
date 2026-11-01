"""
real_video_generation.py
=========================
End-to-end pipeline: generate real videos WITH and WITHOUT SCDG-T2V
conditioning, caption them, then run the A/B comparison.

MODEL USED
──────────
CogVideoX-2B (THUDM/CogVideoX-2b)
  - Runs on GPU (requires CUDA)
  - State-of-the-art open-source T2V
  - Matches our text conditioning signals


HOW TO RUN
──────────
  # Full pipeline: generate + caption + score
  py real_video_generation.py

  # Generate only (skip captioning/scoring)
  py real_video_generation.py --generate-only

  # Caption + score only (if videos already exist)
  py real_video_generation.py --score-only

  # Use only first N test cases (faster for testing)
  py real_video_generation.py --n 3

  # Use a specific GPU
  py real_video_generation.py --device cuda:0

WHAT IT PRODUCES
────────────────
  output_videos/
    baseline_T01.mp4   ← raw prompt, CFG 7.5
    scdg_T01.mp4       ← structured prompt, primitive CFG
    ...
  baseline_caps.txt    ← auto-filled captions from BLIP-2
  scdg_caps.txt        ← auto-filled captions from BLIP-2
  output/real_ab.json  ← full A/B results

INSTALLATION (first time only)
───────────────────────────────
  pip install torch torchvision diffusers transformers accelerate
  pip install imageio imageio-ffmpeg opencv-python Pillow
"""

import os
import sys
import json
import argparse
import time
import re

# ── path setup ────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ── lazy imports (only pulled in if needed) ───────────────────────────────────
def _import_torch():
    try:
        import torch
        return torch
    except ImportError:
        print("\n  [ERROR] torch not installed.")
        print("  Run:  pip install torch torchvision")
        sys.exit(1)

def _import_diffusers():
    try:
        from diffusers import DiffusionPipeline
        return DiffusionPipeline
    except ImportError:
        print("\n  [ERROR] diffusers not installed.")
        print("  Run:  pip install diffusers transformers accelerate")
        sys.exit(1)

def _import_transformers():
    try:
        import transformers
        return transformers
    except ImportError:
        print("\n  [ERROR] transformers not installed.")
        print("  Run:  pip install transformers")
        sys.exit(1)

def _import_imageio():
    try:
        import imageio
        return imageio
    except ImportError:
        print("\n  [ERROR] imageio not installed.")
        print("  Run:  pip install imageio imageio-ffmpeg")
        sys.exit(1)

# ── project imports ────────────────────────────────────────────────────────────
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter, stable_diffusion_conditioning

# Pull TEST_SUITE prompts from the ab_test file
from ab_test_video_generation import ABTestRunner
from test_sentences import TEST_SUITE_100 as TEST_SUITE


# ── constants ─────────────────────────────────────────────────────────────────

MODEL_ID      = "THUDM/CogVideoX-2b"
VIDEO_OUT_DIR = os.path.join(HERE, "output_videos")
BASELINE_CAPS = os.path.join(HERE, "baseline_caps.txt")
SCDG_CAPS     = os.path.join(HERE, "scdg_caps.txt")
RESULTS_JSON  = os.path.join(HERE, "output", "real_ab.json")

# Fixed generation params for fair A/B (only prompt + cfg differ)
NUM_FRAMES        = 49          # CogVideoX-2b default is 49 frames (~6s at 8fps)
NUM_INFER_STEPS   = 50          # CogVideoX default is 50
HEIGHT            = 480         # CogVideoX native resolution
WIDTH             = 720
SEED              = 42          # same seed for each pair → fair comparison


# ── Step 1: Load the T2V model ─────────────────────────────────────────────────

def load_model(device: str = "cpu"):
    """
    Load CogVideoX T2V pipeline.
    Downloads ~15 GB of weights on first run (cached afterwards).
    """
    torch       = _import_torch()
    try:
        from diffusers import CogVideoXPipeline
    except ImportError:
        print("\n  [ERROR] diffusers is too old. Run: pip install -U diffusers")
        sys.exit(1)

    print(f"\n  [model] Loading {MODEL_ID} on {device} ...")
    print(f"          (first run downloads weights — cached after that)\n")

    pipe = CogVideoXPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if "cuda" in device else torch.float32,
    )
    
    if "cuda" in device:
        pipe = pipe.to(device)
        try:
            pipe.enable_model_cpu_offload()
            pipe.enable_sequential_cpu_offload()
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
        except Exception as e:
            print(f"Warning: could not enable memory optimizations: {e}")

    print(f"  [model] Ready.\n")
    return pipe


# ── Step 2: Generate one video ─────────────────────────────────────────────────

def generate_video(
    pipe,
    prompt:    str,
    out_path:  str,
    cfg_scale: float = 7.0,
    seed:      int   = SEED,
    device:    str   = "cpu",
) -> str:
    """
    Generate a single video and save as MP4 using CogVideoX.
    Returns the output path.
    """
    torch   = _import_torch()
    from diffusers.utils import export_to_video

    generator = torch.Generator(device=device).manual_seed(seed)

    print(f"    prompt : {prompt[:70]}{'...' if len(prompt)>70 else ''}")
    print(f"    cfg    : {cfg_scale}  seed: {seed}  frames: {NUM_FRAMES}")

    t0 = time.time()
    with torch.inference_mode():
        result = pipe(
            prompt              = prompt,
            num_frames          = NUM_FRAMES,
            num_inference_steps = NUM_INFER_STEPS,
            guidance_scale      = cfg_scale,
            generator           = generator,
        )
    elapsed = time.time() - t0

    frames = result.frames[0]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Save as MP4 using diffusers utility
    export_to_video(frames, out_path, fps=8)

    print(f"    saved  : {out_path}  ({elapsed:.1f}s)\n")
    return out_path


# ── Step 3: Generate all 24 videos ────────────────────────────────────────────

def generate_all_videos(
    pipe,
    n_cases: int = 12,
    device:  str = "cpu",
    skip_existing: bool = True,
) -> dict:
    """
    Generate N baseline videos and N SCDG videos.
    Returns dict mapping test ID → {baseline_path, scdg_path}.
    """
    scdg_pipeline = SCDGPipeline(use_llm=True)
    adapter       = DiffusionAdapter(
        latent_h=32, latent_w=32,  # ModelScope latent
        model_dim=768,             # CLIP 768-dim
    )

    results = {}
    suite   = TEST_SUITE[:n_cases]

    print("=" * 60)
    print(f"  Generating {len(suite) * 2} videos ({len(suite)} pairs)")
    print("=" * 60)

    for entry in suite:
        tid, category, raw_prompt = entry[0], entry[2], entry[3]
        print(f"\n  [{tid}] {category}")

        # ── SCDG conditioning signals ────────────────────────────────────────
        pipeline_result = scdg_pipeline.run(raw_prompt)
        bundle          = adapter.prepare(pipeline_result)
        frame           = bundle.frames[0]

        scdg_prompt = frame.structured_prompt
        scdg_cfg    = frame.cfg_scale

        # ── File paths ────────────────────────────────────────────────────────
        base_path = os.path.join(VIDEO_OUT_DIR, f"baseline_{tid}.mp4")
        scdg_path = os.path.join(VIDEO_OUT_DIR, f"scdg_{tid}.mp4")

        # ── Baseline: raw prompt, fixed CFG 7.5 ──────────────────────────────
        print(f"  Generating BASELINE ...")
        if skip_existing and os.path.exists(base_path):
            print(f"    [skip] already exists: {base_path}")
        else:
            generate_video(pipe, raw_prompt, base_path,
                           cfg_scale=7.5, seed=SEED, device=device)

        # ── SCDG: enriched prompt, primitive CFG ─────────────────────────────
        print(f"  Generating SCDG-T2V ...")
        if skip_existing and os.path.exists(scdg_path):
            print(f"    [skip] already exists: {scdg_path}")
        else:
            generate_video(pipe, scdg_prompt, scdg_path,
                           cfg_scale=scdg_cfg, seed=SEED, device=device)

        results[tid] = {
            "raw_prompt":   raw_prompt,
            "scdg_prompt":  scdg_prompt,
            "scdg_cfg":     scdg_cfg,
            "primitive":    frame.primitive,
            "baseline_path": base_path,
            "scdg_path":    scdg_path,
        }

    return results


# ── Step 4: Caption videos with BLIP-2 ────────────────────────────────────────

def extract_middle_frame(video_path: str):
    """Extract the middle frame of an MP4 as a PIL Image."""
    imageio  = _import_imageio()
    from PIL import Image
    import numpy as np

    reader = imageio.get_reader(video_path)
    meta   = reader.get_meta_data()
    try:
        nframes = meta.get("nframes", NUM_FRAMES)
        if nframes == float("inf") or nframes is None:
            nframes = NUM_FRAMES
    except Exception:
        nframes = NUM_FRAMES

    mid = max(0, int(nframes) // 2)
    frame = None
    for i, f in enumerate(reader):
        if i == mid:
            frame = f
            break
        frame = f   # fallback: last frame
    reader.close()

    if frame is None:
        raise ValueError(f"Could not read any frame from {video_path}")
    return Image.fromarray(frame)


def caption_video(
    captioner,
    video_path: str,
    use_vlm_prompt: bool = True,
) -> str:
    """
    Generate a caption for a video by captioning its middle frame.

    use_vlm_prompt=True sends a structured question to BLIP-2 asking
    for who/what/where — better SRPS alignment.
    """
    pil_frame = extract_middle_frame(video_path)

    out = None
    if use_vlm_prompt:
        question = (
            "Question: Describe who does what to whom and where in this scene, "
            "in one sentence. Answer:"
        )
        # Try 1: text=question (ImageTextToTextPipeline)
        try:
            out = captioner(pil_frame, text=question, return_full_text=False)
        except Exception:
            pass

        # Try 2: question=question (some older models/tasks)
        if out is None:
            try:
                out = captioner(pil_frame, question=question, return_full_text=False)
            except Exception:
                pass

        # Try 3: positional prompt
        if out is None:
            try:
                out = captioner(pil_frame, question, return_full_text=False)
            except Exception:
                pass

    # Fallback / Plain Captioning
    if out is None:
        # Try plain with default text prompt for image-text-to-text
        try:
            out = captioner(pil_frame, text="A video of", return_full_text=False)
        except Exception:
            pass

    if out is None:
        # Try plainest possible for image-to-text
        try:
            out = captioner(pil_frame)
        except Exception:
            raise ValueError(f"Failed to generate caption for {video_path} with pipeline {type(captioner)}")

    if isinstance(out, list):
        out = out[0]

    caption = out.get("generated_text", "") or out.get("answer", "")
    return caption.strip()


def load_captioner(device: str = "cpu"):
    """
    Load BLIP-2 for image captioning.
    Falls back to BLIP-large if BLIP-2 is unavailable.
    Handles 'image-to-text' vs 'image-text-to-text' task naming differences.
    """
    transformers = _import_transformers()

    def _get_pipeline(model_name):
        # Try different task names as some transformers versions renamed image-to-text
        for task in ["image-to-text", "image-text-to-text"]:
            try:
                return transformers.pipeline(
                    task,
                    model=model_name,
                    device=0 if "cuda" in device else -1,
                )
            except (KeyError, ValueError):
                continue
        # Last resort: try without explicit task name
        return transformers.pipeline(
            model=model_name,
            device=0 if "cuda" in device else -1,
        )

    print("\n  [captioner] Loading BLIP-2 (Salesforce/blip2-opt-2.7b) ...")
    try:
        captioner = _get_pipeline("Salesforce/blip2-opt-2.7b")
        print("  [captioner] BLIP-2 ready.\n")
    except Exception as e:
        print(f"  [captioner] BLIP-2 failed ({e}), falling back to BLIP-large ...")
        try:
            captioner = _get_pipeline("Salesforce/blip-image-captioning-large")
            print("  [captioner] BLIP-large ready.\n")
        except Exception as e2:
            print(f"  [captioner] BLIP-large also failed ({e2}).")
            raise e2
    return captioner


def caption_all_videos(
    video_results: dict,
    device: str = "cpu",
) -> tuple:
    """
    Caption all baseline and SCDG videos.
    Returns (baseline_captions, scdg_captions) as lists of strings.
    """
    captioner        = load_captioner(device)
    baseline_captions = []
    scdg_captions     = []

    print("=" * 60)
    print("  Captioning all videos with BLIP-2")
    print("=" * 60)

    for tid, paths in video_results.items():
        print(f"\n  [{tid}]")

        # baseline
        print(f"    captioning baseline ...")
        base_cap = caption_video(captioner, paths["baseline_path"])
        baseline_captions.append(base_cap)
        print(f"    baseline caption: {base_cap}")

        # SCDG
        print(f"    captioning SCDG ...")
        scdg_cap = caption_video(captioner, paths["scdg_path"])
        scdg_captions.append(scdg_cap)
        print(f"    scdg caption:     {scdg_cap}")

    return baseline_captions, scdg_captions


# ── Step 5: Save captions and run A/B ──────────────────────────────────────────

def save_captions(baseline: list, scdg: list, n_cases: int) -> None:
    """Write caption files, preserving the comment header."""
    suite = TEST_SUITE[:n_cases]

    def _write(path, caps, label):
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {label}\n")
            f.write("# Auto-generated by real_video_generation.py\n")
            f.write("# One caption per line — generated by BLIP-2 on middle frame\n#\n")
            for i, (entry, cap) in enumerate(zip(suite, caps)):
                f.write(f"# [{entry[0]}] {entry[2][:60]}\n")
                f.write(cap + "\n")

    _write(BASELINE_CAPS, baseline, "baseline_caps.txt — raw prompt model outputs")
    _write(SCDG_CAPS,     scdg,     "scdg_caps.txt    — SCDG-conditioned outputs")
    print(f"\n  Saved: {BASELINE_CAPS}")
    print(f"  Saved: {SCDG_CAPS}")


def run_ab_scoring(n_cases: int) -> dict:
    """Run the A/B test framework and return results dict."""
    print("\n" + "=" * 60)
    print("  Running A/B scoring")
    print("=" * 60)

    runner = ABTestRunner()
    suite  = TEST_SUITE[:n_cases]

    def _read(path):
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f
                    if l.strip() and not l.strip().startswith("#")]

    prompts   = [t[2] for t in suite]
    base_caps = _read(BASELINE_CAPS)
    scdg_caps = _read(SCDG_CAPS)

    results = runner.run_with_real_captions(prompts, base_caps, scdg_caps)
    runner.print_report(results)

    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    runner.export_json(results, RESULTS_JSON)
    print(f"\n  Results saved → {RESULTS_JSON}")
    return results


# ── Step 6: Print generation summary ──────────────────────────────────────────

def print_generation_summary(video_results: dict) -> None:
    """Print a side-by-side comparison of baseline vs SCDG prompts."""
    print("\n" + "=" * 60)
    print("  GENERATION SUMMARY")
    print("  Baseline prompt vs SCDG-T2V structured prompt")
    print("=" * 60)

    for tid, d in video_results.items():
        print(f"\n  [{tid}] {d['primitive']}")
        print(f"  BASELINE : {d['raw_prompt']}")
        print(f"  SCDG-T2V : {d['scdg_prompt'][:90]}{'...' if len(d['scdg_prompt'])>90 else ''}")
        print(f"  CFG      : 7.5 (baseline)  →  {d['scdg_cfg']} (SCDG)")
        b_exists = os.path.exists(d["baseline_path"])
        s_exists = os.path.exists(d["scdg_path"])
        print(f"  Videos   : baseline={'OK' if b_exists else 'MISSING'}  "
              f"scdg={'OK' if s_exists else 'MISSING'}")


# ── CPU fallback: generate placeholder videos for testing without a GPU ────────

def generate_placeholder_videos(n_cases: int = 3) -> dict:
    """
    Creates tiny 1-frame placeholder MP4s so the captioning and
    scoring steps can be tested without a real GPU or model.
    Uses only PIL + imageio — no torch, no diffusers needed.
    """
    imageio  = _import_imageio()
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    os.makedirs(VIDEO_OUT_DIR, exist_ok=True)
    scdg_pipeline = SCDGPipeline(use_llm=True)
    adapter       = DiffusionAdapter(32, 32, 768)

    results = {}
    suite   = TEST_SUITE[:n_cases]

    print("\n  [placeholder] Generating stub videos (no GPU / no diffusers)")
    print("  These are coloured frames with text — for pipeline testing only.\n")

    COLORS = {
        "ATRANS": (70,  130, 180),
        "PTRANS": (34,  139, 34),
        "MTRANS": (148, 103, 189),
        "MBUILD": (188, 143, 143),
        "PROPEL": (220, 80,  60),
        "SPEAK":  (240, 160, 80),
        "default":(100, 100, 100),
    }

    def _make_video(path, text, color, n_frames=8):
        writer = imageio.get_writer(path, fps=8, macro_block_size=1)
        for i in range(n_frames):
            img  = Image.new("RGB", (256, 256), color=color)
            draw = ImageDraw.Draw(img)
            # wrap text
            words, lines, line = text.split(), [], ""
            for w in words:
                if len(line + w) > 28:
                    lines.append(line.strip())
                    line = ""
                line += w + " "
            lines.append(line.strip())
            y = 80
            for l in lines[:4]:
                draw.text((10, y), l, fill=(255, 255, 255))
                y += 20
            draw.text((10, 230), f"frame {i+1}/{n_frames}", fill=(200, 200, 200))
            writer.append_data(np.array(img))
        writer.close()

    for entry in suite:
        tid, category, raw_prompt = entry[0], entry[2], entry[3]

        pipeline_result = scdg_pipeline.run(raw_prompt)
        bundle          = adapter.prepare(pipeline_result)
        frame           = bundle.frames[0]
        prim            = frame.primitive
        color           = COLORS.get(prim, COLORS["default"])

        base_path = os.path.join(VIDEO_OUT_DIR, f"baseline_{tid}.mp4")
        scdg_path = os.path.join(VIDEO_OUT_DIR, f"scdg_{tid}.mp4")

        _make_video(base_path, raw_prompt, color)
        _make_video(scdg_path, frame.structured_prompt, tuple(min(255,c+40) for c in color))

        print(f"  [{tid}] {prim}  →  baseline + scdg placeholder created")

        results[tid] = {
            "raw_prompt":    raw_prompt,
            "scdg_prompt":   frame.structured_prompt,
            "scdg_cfg":      frame.cfg_scale,
            "primitive":     prim,
            "baseline_path": base_path,
            "scdg_path":     scdg_path,
        }

    return results


# ── Simple captioner for placeholder mode ────────────────────────────────────

def caption_placeholder_video(video_path: str) -> str:
    """
    Read the text drawn on a placeholder video frame as its caption.
    Extracts the prompt text embedded in the placeholder image.
    """
    imageio = _import_imageio()
    import numpy as np

    reader = imageio.get_reader(video_path)
    frame  = next(iter(reader))
    reader.close()

    # The text is white on a coloured background.
    # We can't OCR without tesseract, so return the filename-derived label.
    basename = os.path.basename(video_path)           # e.g. scdg_T01.mp4
    parts    = basename.replace(".mp4", "").split("_")
    cond     = parts[0]                                # baseline / scdg
    tid      = parts[1] if len(parts) > 1 else "?"    # T01

    # Look up the original prompt from TEST_SUITE
    for entry in TEST_SUITE:
        if entry[0] == tid:
            if cond == "baseline":
                return f"[placeholder] {entry[3]}"    # built-in baseline cap
            else:
                return f"[placeholder] {entry[4]}"    # built-in scdg cap
    return "[placeholder] unknown caption"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate real videos with/without SCDG-T2V and score them",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--device",        default="cpu",
                        help="Device: cpu | cuda | cuda:0 (default: cpu)")
    parser.add_argument("--n",             type=int, default=100,
                        help="Number of test cases to run (default: 100)")
    parser.add_argument("--generate-only", action="store_true",
                        help="Only generate videos, skip captioning + scoring")
    parser.add_argument("--score-only",    action="store_true",
                        help="Only run scoring (videos + captions already exist)")
    parser.add_argument("--placeholder",   action="store_true",
                        help="Use placeholder videos (no GPU / no diffusers needed)")
    parser.add_argument("--no-skip",       action="store_true",
                        help="Re-generate videos even if they already exist")
    args = parser.parse_args()

    n = min(max(1, args.n), 12)

    os.makedirs(VIDEO_OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)

    print("\n" + "█" * 60)
    print("  SCDG-T2V Real Video Generation")
    print(f"  Mode: {'placeholder' if args.placeholder else 'real model'}")
    print(f"  Device: {args.device}  |  Test cases: {n}")
    print("█" * 60)

    # ── Score-only path ──────────────────────────────────────────────────────
    if args.score_only:
        if not os.path.exists(BASELINE_CAPS) or not os.path.exists(SCDG_CAPS):
            print("\n  [ERROR] Caption files not found. Run without --score-only first.\n")
            sys.exit(1)
        run_ab_scoring(n)
        return

    # ── Placeholder path (no GPU needed) ────────────────────────────────────
    if args.placeholder:
        video_results = generate_placeholder_videos(n)
        print_generation_summary(video_results)

        # Caption using built-in TEST_SUITE captions (no BLIP-2 needed)
        print("\n  [captioner] Using built-in placeholder captions (no BLIP-2 needed)")
        baseline_caps, scdg_caps = [], []
        for tid, d in video_results.items():
            cap_b = caption_placeholder_video(d["baseline_path"])
            cap_s = caption_placeholder_video(d["scdg_path"])
            baseline_caps.append(cap_b.replace("[placeholder] ", ""))
            scdg_caps.append(cap_s.replace("[placeholder] ", ""))
            print(f"  [{tid}] base: {cap_b[:60]}")
            print(f"  [{tid}] scdg: {cap_s[:60]}")

        save_captions(baseline_caps, scdg_caps, n)
        run_ab_scoring(n)
        return

    # ── Real model path ──────────────────────────────────────────────────────
    pipe = load_model(args.device)

    if not args.score_only:
        video_results = generate_all_videos(
            pipe,
            n_cases=n,
            device=args.device,
            skip_existing=not args.no_skip,
        )
        print_generation_summary(video_results)

    if not args.generate_only:
        # Re-build video_results map for captioning if needed
        if args.score_only or not hasattr(video_results, "items"):
            # rebuild from disk
            video_results = {}
            scdg_pl = SCDGPipeline(use_llm=True)
            ad      = DiffusionAdapter(32, 32, 768)
            for entry in TEST_SUITE[:n]:
                tid, _, category, raw = entry[0], entry[1], entry[2], entry[3]
                bundle = ad.prepare(scdg_pl.run(raw))
                video_results[tid] = {
                    "raw_prompt":   raw,
                    "scdg_prompt":  bundle.frames[0].structured_prompt,
                    "scdg_cfg":     bundle.frames[0].cfg_scale,
                    "primitive":    bundle.frames[0].primitive,
                    "baseline_path": os.path.join(VIDEO_OUT_DIR, f"baseline_{tid}.mp4"),
                    "scdg_path":     os.path.join(VIDEO_OUT_DIR, f"scdg_{tid}.mp4"),
                }

        baseline_caps, scdg_caps = caption_all_videos(video_results, args.device)
        save_captions(baseline_caps, scdg_caps, n)
        run_ab_scoring(n)

    print("\n" + "█" * 60)
    print("  Done.")
    print(f"  Videos      → {VIDEO_OUT_DIR}/")
    print(f"  Captions    → baseline_caps.txt  scdg_caps.txt")
    print(f"  A/B results → {RESULTS_JSON}")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
