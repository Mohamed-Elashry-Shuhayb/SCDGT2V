"""
EXP 2: LTX-2 A/B Testing (Lightricks LTX-2, 22B, video+audio)
============================================================

Generates 12 test cases × 2 variants = 24 videos using the local LTX-2 model
(Lightricks/LTX-2, diffusers format). LTX-2 is a multimodal video+audio model;
we save the muxed mp4 (video+generated audio) via diffusers' encode_video.

Heavy 22B model — uses model CPU offload. Resume logic skips existing mp4s.
"""

import json
import time
import torch
from pathlib import Path
from typing import Dict
from datetime import datetime

from exp2_local_ab_ltx import TEST_CASES
from exp2_tier_d_cases import TIER_D_CASES

# Merge in Tier D (identity persistence) cases. Frame count bumped 97->121
# (native-max decision: conservative bump matching LTX-Video's own proven
# 121-frame setting, since LTX-2 itself has no confirmed hard ceiling).
TEST_CASES = {**TEST_CASES, **TIER_D_CASES}

REPO = "Lightricks/LTX-2"
HEIGHT, WIDTH, NUM_FRAMES, FRAME_RATE = 512, 768, 121, 24.0
GUIDANCE, STEPS = 4.0, 30
NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


class LTX2Generator:
    def __init__(self, output_dir: str = "exp2_outputs/LTX-2"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = "LTX-2"
        self.pipeline = None
        self.encode_video = None
        self.results = []

    def load_model(self):
        print(f"\n⏳ Loading {self.model_name} ({REPO}, bf16) — 22B, may take a while...")
        try:
            from diffusers import LTX2Pipeline
            from diffusers.pipelines.ltx2.export_utils import encode_video
            self.encode_video = encode_video

            self.pipeline = LTX2Pipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16)
            try:
                self.pipeline.enable_model_cpu_offload()
                print("   ✅ model CPU offload enabled")
            except Exception as e:
                self.pipeline.to("cuda")
                print(f"   ⚠️ CPU offload unavailable ({e}); moved to cuda")
            try:
                self.pipeline.vae.enable_tiling()
            except Exception:
                pass
            print(f"✅ {self.model_name} loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load {self.model_name}: {str(e)}")
            return False

    def generate_video(self, prompt: str) -> Dict:
        try:
            print(f"   Generating: '{prompt[:60]}...'")
            start_time = time.time()
            video, audio = self.pipeline(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                width=WIDTH,
                height=HEIGHT,
                num_frames=NUM_FRAMES,
                frame_rate=FRAME_RATE,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                output_type="np",
                return_dict=False,
            )
            return {
                "status": "success",
                "video": video[0],
                "audio": audio[0] if audio is not None else None,
                "duration_seconds": time.time() - start_time,
            }
        except Exception as e:
            return {"status": "error", "error": str(e), "duration_seconds": time.time() - start_time}

    def save_video(self, result, output_path: str):
        try:
            audio = result["audio"]
            kwargs = {}
            if audio is not None:
                kwargs = {
                    "audio": audio.float().cpu(),
                    "audio_sample_rate": self.pipeline.vocoder.config.output_sampling_rate,
                }
            self.encode_video(result["video"], fps=FRAME_RATE, output_path=str(output_path), **kwargs)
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
        print(f"  Resolution: {WIDTH}×{HEIGHT}, {NUM_FRAMES} frames @ {FRAME_RATE} fps (video+audio)")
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
                    if self.save_video(result, str(output_path)):
                        print(f"     ✅ Saved: {output_file} ({result['duration_seconds']:.1f}s)")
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
                "exp_id": "EXP2_LTX2", "model": self.model_name, "repo": REPO,
                "timestamp": datetime.now().isoformat(),
                "summary": {
                    "total_videos": len(self.results), "completed": completed,
                    "failed": failed,
                    "success_rate": completed / len(self.results) if self.results else 0,
                },
                "results": self.results,
            }, f, indent=2)
        print(f"\n✅ Results saved → {results_file}")

    def print_summary(self):
        completed = sum(1 for r in self.results if r["status"] == "completed")
        total_duration = sum(r.get("duration_seconds", 0) for r in self.results)
        print("\n" + "=" * 100)
        print(f"  SUMMARY: {self.model_name}")
        print("=" * 100)
        print(f"\n  Videos generated: {completed}/{len(self.results)}")
        print(f"  Total generation time: {total_duration/60:.1f} minutes")
        print("=" * 100 + "\n")


if __name__ == "__main__":
    LTX2Generator().run_experiment()
