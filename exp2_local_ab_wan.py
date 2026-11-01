"""
EXP 2: Wan A/B Testing (Alibaba Wan2.1 / Wan2.2)
================================================

Generates 12 test cases × 2 variants (baseline + SCDG-enriched) = 24 videos
using a local Wan text-to-video model. Saves MP4 directly.

Model selection via env var WAN_MODEL:
  - "2.1-1.3B" (default) -> Wan-AI/Wan2.1-T2V-1.3B-Diffusers  (lightweight, ~consumer GPU)
  - "2.1-14B"            -> Wan-AI/Wan2.1-T2V-14B-Diffusers   (heavy)
  - "2.2-A14B"           -> Wan-AI/Wan2.2-T2V-A14B-Diffusers  (MoE, heaviest)
"""

import os
import json
import time
import torch
from pathlib import Path
from typing import Dict
from datetime import datetime

from exp2_local_ab_ltx import TEST_CASES
from exp2_tier_d_cases import TIER_D_CASES

# Merge in Tier D (identity persistence) cases. Wan2.2-A14B's 81-frame/16fps
# setting is already the documented native max for this model -- no change.
TEST_CASES = {**TEST_CASES, **TIER_D_CASES}

MODEL_MAP = {
    # key: (repo, height, width, num_frames, fps, guidance, flow_shift)
    "2.1-1.3B":    ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", 480, 832, 81, 15, 5.0, 3.0),
    "2.1-14B":     ("Wan-AI/Wan2.1-T2V-14B-Diffusers", 720, 1280, 81, 16, 5.0, 5.0),
    "2.2-TI2V-5B": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", 480, 832, 81, 24, 5.0, 5.0),
    "2.2-A14B":    ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", 480, 832, 81, 16, 5.0, 3.0),
}

WAN_KEY = os.environ.get("WAN_MODEL", "2.1-1.3B")
REPO, HEIGHT, WIDTH, NUM_FRAMES, FPS, GUIDANCE, FLOW_SHIFT = MODEL_MAP[WAN_KEY]

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)


class WanGenerator:
    """Generates videos using a Wan text-to-video model (Alibaba)."""

    def __init__(self, output_dir: str = None):
        self.model_name = f"Wan{WAN_KEY}"
        self.output_dir = Path(output_dir or f"exp2_outputs/{self.model_name}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = None
        self.results = []

    def load_model(self):
        print(f"\n⏳ Loading {self.model_name} ({REPO})...")
        try:
            from diffusers import AutoencoderKLWan, WanPipeline
            from diffusers.schedulers import UniPCMultistepScheduler

            # VAE in float32 for stability (recommended by Wan docs)
            vae = AutoencoderKLWan.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.float32)
            self.pipeline = WanPipeline.from_pretrained(REPO, vae=vae, torch_dtype=torch.bfloat16)

            # Recommended flow-shift scheduler setting
            self.pipeline.scheduler = UniPCMultistepScheduler.from_config(
                self.pipeline.scheduler.config, flow_shift=FLOW_SHIFT
            )

            # On GB10 unified memory, CPU offload is counterproductive (shuffles
            # weights CPU<->GPU each step). Keep everything resident except for the
            # huge A14B MoE, where offload genuinely helps fit/manage memory.
            if WAN_KEY == "2.2-A14B":
                try:
                    self.pipeline.enable_model_cpu_offload()
                    print("   ✅ model CPU offload enabled (A14B)")
                except Exception as e:
                    self.pipeline.to("cuda")
                    print(f"   ⚠️ CPU offload unavailable ({e}); moved to cuda")
            else:
                self.pipeline.to("cuda")
                print("   ✅ pipeline resident on cuda (no offload)")
            try:
                self.pipeline.vae.enable_tiling()
            except Exception:
                pass

            print(f"✅ {self.model_name} loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load {self.model_name}: {str(e)}")
            return False

    def generate_video(self, prompt: str, num_inference_steps: int = 30) -> Dict:
        try:
            print(f"   Generating: '{prompt[:60]}...'")
            start_time = time.time()
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                height=HEIGHT,
                width=WIDTH,
                num_frames=NUM_FRAMES,
                num_inference_steps=num_inference_steps,
                guidance_scale=GUIDANCE,
            )
            return {
                "status": "success",
                "frames": output.frames[0],
                "duration_seconds": time.time() - start_time,
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "duration_seconds": time.time() - start_time,
            }

    def save_video(self, frames, output_path: str):
        try:
            from diffusers.utils import export_to_video
            export_to_video(frames, str(output_path), fps=FPS)
            return True
        except Exception as e:
            print(f"   ❌ Failed to save video: {str(e)}")
            return False

    def run_experiment(self):
        print("\n" + "=" * 100)
        print(f"  EXP 2: {self.model_name} A/B TESTING")
        print("=" * 100)
        print(f"\n  Repo: {REPO}")
        print(f"  Test cases: {len(TEST_CASES)} | Variants: 2 | Total: {len(TEST_CASES)*2}")
        print(f"  Resolution: {WIDTH}×{HEIGHT}, {NUM_FRAMES} frames @ {FPS} fps")
        print("=" * 100 + "\n")

        if not self.load_model():
            print("❌ Cannot proceed without model. Exiting.")
            return False

        total = len(TEST_CASES) * 2
        current = 1
        for case_id, case_data in TEST_CASES.items():
            tier = case_data["tier"]
            category = case_data["category"]
            for variant in ["baseline", "scdg_enriched"]:
                prompt = case_data[variant]
                print(f"\n[{current}/{total}] {case_id} ({tier}/{category}) - {variant}")
                print(f"     Prompt: {prompt[:80]}...")

                # Resume: skip if this video already exists
                existing = self.output_dir / f"{case_id}_{variant}.mp4"
                if existing.exists() and existing.stat().st_size > 0:
                    print(f"     ⏭️  Already exists, skipping: {existing.name}")
                    self.results.append({
                        "case_id": case_id, "variant": variant, "prompt": prompt,
                        "output_file": existing.name, "output_path": str(existing),
                        "tier": tier, "category": category, "status": "completed",
                        "duration_seconds": 0, "timestamp": datetime.now().isoformat(),
                    })
                    current += 1
                    continue

                result = self.generate_video(prompt)
                if result["status"] == "success":
                    output_file = f"{case_id}_{variant}.mp4"
                    output_path = self.output_dir / output_file
                    if self.save_video(result["frames"], str(output_path)):
                        print(f"     ✅ Saved: {output_file} ({len(result['frames'])} frames, {result['duration_seconds']:.1f}s)")
                        self.results.append({
                            "case_id": case_id, "variant": variant, "prompt": prompt,
                            "output_file": output_file, "output_path": str(output_path),
                            "tier": tier, "category": category, "status": "completed",
                            "duration_seconds": result["duration_seconds"],
                            "timestamp": datetime.now().isoformat(),
                        })
                    else:
                        print(f"     ❌ Failed to save video")
                else:
                    print(f"     ❌ Generation failed: {result['error']}")
                    self.results.append({
                        "case_id": case_id, "variant": variant, "prompt": prompt,
                        "status": "failed", "error": result["error"],
                        "duration_seconds": result["duration_seconds"],
                        "timestamp": datetime.now().isoformat(),
                    })
                current += 1

        self.save_results()
        self.print_summary()
        return True

    def save_results(self):
        results_file = self.output_dir / "results.json"
        completed = sum(1 for r in self.results if r["status"] == "completed")
        failed = sum(1 for r in self.results if r["status"] == "failed")
        with open(results_file, "w") as f:
            json.dump({
                "exp_id": f"EXP2_WAN_{WAN_KEY}",
                "model": self.model_name,
                "repo": REPO,
                "timestamp": datetime.now().isoformat(),
                "summary": {
                    "total_videos": len(self.results),
                    "completed": completed,
                    "failed": failed,
                    "success_rate": completed / len(self.results) if self.results else 0,
                },
                "results": self.results,
            }, f, indent=2)
        print(f"\n✅ Results saved → {results_file}")

    def print_summary(self):
        completed = sum(1 for r in self.results if r["status"] == "completed")
        failed = sum(1 for r in self.results if r["status"] == "failed")
        total_duration = sum(r.get("duration_seconds", 0) for r in self.results)
        print("\n" + "=" * 100)
        print(f"  SUMMARY: {self.model_name}")
        print("=" * 100)
        print(f"\n  Videos generated: {completed}/{len(self.results)}")
        print(f"  Success rate: {completed/len(self.results)*100:.1f}%")
        print(f"  Failed: {failed}")
        print(f"  Total generation time: {total_duration/60:.1f} minutes")
        print("=" * 100 + "\n")


if __name__ == "__main__":
    WanGenerator().run_experiment()
