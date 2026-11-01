"""
EXP 2: Mochi-1 A/B Testing
==========================

Generates 12 test cases × 2 variants (baseline + SCDG-enriched) = 24 videos
using the local Mochi-1 model (genmoai/mochi, genmo/mochi-1-preview).

Saves MP4 directly (Mochi native 30 fps). 4th model added to EXP2.
"""

import json
import time
import torch
from pathlib import Path
from typing import Dict
from datetime import datetime

# Reuse the same 12 test cases / prompts as the other models
from exp2_local_ab_ltx import TEST_CASES


class MochiGenerator:
    """Generates videos using the Mochi-1 model (Genmo)."""

    def __init__(self, output_dir: str = "exp2_outputs/Mochi"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = "Mochi"
        self.pipeline = None
        self.results = []

    def load_model(self):
        print(f"\n⏳ Loading {self.model_name} model (genmo/mochi-1-preview, bf16)...")
        try:
            from diffusers import MochiPipeline

            self.pipeline = MochiPipeline.from_pretrained(
                "genmo/mochi-1-preview", variant="bf16", torch_dtype=torch.bfloat16
            )
            # Memory optimizations — Mochi is a 10B model; required on this GPU.
            self.pipeline.enable_vae_tiling()
            try:
                self.pipeline.enable_model_cpu_offload()
                print("   ✅ VAE tiling + model CPU offload enabled")
            except Exception as e:
                self.pipeline.to("cuda")
                print(f"   ⚠️ CPU offload unavailable ({e}); moved to cuda")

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
                height=480,
                width=848,
                num_frames=37,  # 6*6+1, valid for Mochi temporal VAE
                num_inference_steps=num_inference_steps,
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
            export_to_video(frames, str(output_path), fps=30)
            return True
        except Exception as e:
            print(f"   ❌ Failed to save video: {str(e)}")
            return False

    def run_experiment(self):
        print("\n" + "=" * 100)
        print(f"  EXP 2: {self.model_name} A/B TESTING")
        print("=" * 100)
        print(f"\n  Test cases: {len(TEST_CASES)}")
        print(f"  Variants per case: 2 (baseline + SCDG-enriched)")
        print(f"  Total videos: {len(TEST_CASES) * 2}")
        print(f"  Resolution: 848×480, 37 frames @ 30 fps")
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
                "exp_id": "EXP2_MOCHI",
                "model": self.model_name,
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
    MochiGenerator().run_experiment()
