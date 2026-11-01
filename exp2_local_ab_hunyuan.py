"""
EXP 2: HunyuanVideo A/B Testing
================================

Generates 12 test cases × 2 variants (baseline + SCDG-enriched) = 24 videos
using the local HunyuanVideo model (Tencent).

Each video is saved with metadata for later manual scoring.

GPU Requirements: ~14GB VRAM
Estimated Duration: ~30-40 min (faster than CogVideoX due to fewer frames)
"""

import os
import json
import torch
import time
from pathlib import Path
from typing import Dict, List
from datetime import datetime

# Test cases (same as master)
TEST_CASES = {
    "A01": {
        "text": "John throws the ball to Mary. She catches it and throws it to David.",
        "tier": "A",
        "category": "role-binding",
        "baseline": "John throws ball to Mary who catches and throws to David",
        "scdg_enriched": "John propels a ball toward Mary in a smooth pass, who catches it gracefully and immediately throws it to David in a rapid chain of exchanges [tracking shot, bright outdoor lighting]"
    },
    "A02": {
        "text": "Mary passes the book to John, who immediately reads it.",
        "tier": "A",
        "category": "role-binding",
        "baseline": "Mary passes book to John who reads it",
        "scdg_enriched": "Mary hands the book to John with deliberate care, who accepts it and settles in to read it intently, his attention fully absorbed [medium close-up, warm indoor lighting]"
    },
    "A03": {
        "text": "Alice gives Bob a pen. Bob writes with it and gives it back to Alice.",
        "tier": "A",
        "category": "role-binding",
        "baseline": "Alice gives Bob a pen. Bob writes and gives it back",
        "scdg_enriched": "Alice extends a pen toward Bob with a gentle gesture, who accepts it and uses it to write with concentration before returning it to Alice [desk setting, soft natural light]"
    },
    "A04": {
        "text": "David hands Sarah the keys. Sarah unlocks the door and enters.",
        "tier": "A",
        "category": "role-binding",
        "baseline": "David hands Sarah keys. Sarah unlocks door and enters",
        "scdg_enriched": "David places the keys into Sarah's palm, who immediately steps forward and inserts them into the lock, turning decisively to open the door and step inside [entrance, ambient lighting]"
    },
    "B01": {
        "text": "John realizes the time. He calls Mary urgently. Mary arrives quickly.",
        "tier": "B",
        "category": "multi-event",
        "baseline": "John realizes time. He calls Mary urgently. Mary arrives quickly",
        "scdg_enriched": "John suddenly realizes the time with alarm on his face. He quickly dials Mary's number with urgency, speaking intensely into the phone. Mary hears the call, grabs her things, and arrives breathlessly within minutes [multiple locations, dynamic lighting]"
    },
    "B02": {
        "text": "The student studies the material. The teacher reviews the answers. The student corrects them.",
        "tier": "B",
        "category": "multi-event",
        "baseline": "Student studies material. Teacher reviews answers. Student corrects them",
        "scdg_enriched": "The student leans over the desk, studying the material with focused intensity. The teacher circles answers with a pen, providing feedback. The student reads the corrections carefully and amends the errors with renewed understanding [classroom, fluorescent lighting]"
    },
    "B03": {
        "text": "Alice prepares the food. Bob sets the table. They eat together.",
        "tier": "B",
        "category": "multi-event",
        "baseline": "Alice prepares food. Bob sets table. They eat together",
        "scdg_enriched": "Alice moves around the kitchen with practiced ease, preparing an appetizing meal with care. Bob arranges the table with plates and utensils, creating an inviting setting. They sit down together and begin eating, sharing the moment [kitchen and dining room, warm lighting]"
    },
    "B04": {
        "text": "Mary writes the letter. John reads it. David replies to it.",
        "tier": "B",
        "category": "multi-event",
        "baseline": "Mary writes letter. John reads it. David replies to it",
        "scdg_enriched": "Mary sits at a desk and writes a letter with a pen, her words flowing thoughtfully onto the page. John receives it, opens it carefully, and reads with growing interest. David then writes his own response, composing a reply with equal thoughtfulness [multiple locations, period lighting]"
    },
    "C01": {
        "text": "John hit Mary by throwing a stick at her.",
        "tier": "C",
        "category": "instrumental",
        "baseline": "John throws stick at Mary",
        "scdg_enriched": "John grasps a stick firmly and with force throws it at Mary, the impact evident in her reaction as the stick reaches her [outdoor, overcast lighting]"
    },
    "C02": {
        "text": "Mary breaks the window by hitting it with a hammer.",
        "tier": "C",
        "category": "instrumental",
        "baseline": "Mary breaks window with hammer",
        "scdg_enriched": "Mary grasps a hammer firmly and swings it with controlled force toward the window, her arm extended in a decisive arc, the glass shattering upon impact [wide shot, high contrast lighting]"
    },
    "C03": {
        "text": "Alice cuts the paper by using a knife carefully.",
        "tier": "C",
        "category": "instrumental",
        "baseline": "Alice cuts paper with knife carefully",
        "scdg_enriched": "Alice holds the paper steady with one hand while carefully guiding a sharp knife along its edge, making a precise cut with focused concentration [close-up, bright overhead lighting]"
    },
    "C05": {
        "text": "David catches the ball by jumping and extending his arm.",
        "tier": "C",
        "category": "instrumental",
        "baseline": "David catches ball by jumping",
        "scdg_enriched": "David watches the ball arc toward him, then propels his body upward in a powerful jump, extending his arm fully to intercept the ball mid-air with a swift, decisive catch [outdoor stadium, dynamic lighting]"
    },
}

# Merge in Tier D (identity persistence) cases.
from exp2_tier_d_cases import TIER_D_CASES
TEST_CASES = {**TEST_CASES, **TIER_D_CASES}


class HunyuanVideoGenerator:
    """Generates videos using HunyuanVideo model."""

    def __init__(self, output_dir: str = "exp2_outputs/HunyuanVideo"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = "HunyuanVideo"
        self.pipeline = None
        self.results = []

    def load_model(self):
        """Load HunyuanVideo model."""
        print(f"\n⏳ Loading {self.model_name} model...")
        print("   This may take 2-3 minutes on first load...")

        try:
            from diffusers import HunyuanVideoPipeline
            import torch

            self.pipeline = HunyuanVideoPipeline.from_pretrained(
                "hunyuanvideo-community/HunyuanVideo",
                torch_dtype=torch.float16,
            )
            self.pipeline.to("cuda")

            # Enable memory optimization — critical for HunyuanVideo (13B) to avoid
            # memory thrashing that makes generation ~30x slower.
            try:
                self.pipeline.vae.enable_tiling()
                print("   ✅ VAE tiling enabled")
            except Exception as e:
                print(f"   ⚠️ VAE tiling unavailable: {e}")

            print(f"✅ {self.model_name} loaded successfully")
            return True

        except Exception as e:
            print(f"❌ Failed to load {self.model_name}: {str(e)}")
            print("\n   Troubleshooting:")
            print("   1. Install: pip install diffusers transformers accelerate")
            print("   2. Check CUDA: python -c \"import torch; print(torch.cuda.is_available())\"")
            print("   3. Check VRAM: nvidia-smi")
            print("   4. If model not found, try: huggingface-cli login")
            return False

    def generate_video(self, prompt: str, num_inference_steps: int = 25) -> Dict:
        """
        Generate a single video from prompt.

        Returns:
            Dict with frames list or error message
        """
        try:
            print(f"   Generating: '{prompt[:60]}...'")
            start_time = time.time()

            # Frame count bumped 61->97 for Tier D (long-horizon identity). Resolution
            # kept at 640x480 (not the 720x1280 native default) -- bumping resolution
            # too was found to trigger ~30x-slower memory thrashing on this 13B model.
            output = self.pipeline(
                prompt=prompt,
                height=480,
                width=640,
                num_frames=97,
                num_inference_steps=num_inference_steps,
                guidance_scale=6.0,
            )

            duration = time.time() - start_time

            return {
                "status": "success",
                "frames": output.frames[0],
                "duration_seconds": duration,
            }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "duration_seconds": time.time() - start_time,
            }

    def save_video(self, frames, output_path: str):
        """Save frames as video file."""
        try:
            import imageio

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert frames to list of numpy arrays if needed
            if not isinstance(frames, list):
                frames = [f for f in frames]

            # Save as MP4 at 24 fps (HunyuanVideo native)
            imageio.mimsave(str(output_path), frames, fps=24)
            return True

        except Exception as e:
            print(f"   ❌ Failed to save video: {str(e)}")
            return False

    def run_experiment(self):
        """Run full experiment: generate all 12 cases × 2 variants."""

        print("\n" + "="*100)
        print(f"  EXP 2: {self.model_name} A/B TESTING")
        print("="*100)
        print(f"\n  Test cases: {len(TEST_CASES)}")
        print(f"  Variants per case: 2 (baseline + SCDG-enriched)")
        print(f"  Total videos: {len(TEST_CASES) * 2}")
        print(f"  Estimated duration: ~30-40 minutes (Tiers A-C), longer for Tier D")
        print(f"  Resolution: 640×480, 97 frames @ 24 fps (~4s per video)")
        print("="*100 + "\n")

        # Load model
        if not self.load_model():
            print("❌ Cannot proceed without model. Exiting.")
            return False

        # Generate videos
        total = len(TEST_CASES) * 2
        current = 1

        for case_id, case_data in TEST_CASES.items():
            tier = case_data["tier"]
            category = case_data["category"]

            for variant in ["baseline", "scdg_enriched"]:
                prompt = case_data[variant]

                print(f"\n[{current}/{total}] {case_id} ({tier}/{category}) - {variant}")
                print(f"     Prompt: {prompt[:80]}...")

                # Generate video
                result = self.generate_video(prompt)

                if result["status"] == "success":
                    # Save video
                    output_file = f"{case_id}_{variant}.mp4"
                    output_path = self.output_dir / output_file

                    if self.save_video(result["frames"], str(output_path)):
                        print(f"     ✅ Saved: {output_file} ({result['duration_seconds']:.1f}s generation)")

                        # Record result
                        self.results.append({
                            "case_id": case_id,
                            "variant": variant,
                            "prompt": prompt,
                            "output_file": output_file,
                            "output_path": str(output_path),
                            "tier": tier,
                            "category": category,
                            "status": "completed",
                            "duration_seconds": result["duration_seconds"],
                            "timestamp": datetime.now().isoformat(),
                        })
                    else:
                        print(f"     ❌ Failed to save video")

                else:
                    print(f"     ❌ Generation failed: {result['error']}")
                    self.results.append({
                        "case_id": case_id,
                        "variant": variant,
                        "prompt": prompt,
                        "status": "failed",
                        "error": result["error"],
                        "duration_seconds": result["duration_seconds"],
                        "timestamp": datetime.now().isoformat(),
                    })

                current += 1

        # Save results metadata
        self.save_results()

        # Print summary
        self.print_summary()

        return True

    def save_results(self):
        """Save experiment results to JSON."""
        results_file = self.output_dir / "results.json"

        completed = sum(1 for r in self.results if r["status"] == "completed")
        failed = sum(1 for r in self.results if r["status"] == "failed")

        with open(results_file, "w") as f:
            json.dump({
                "exp_id": "EXP2_HUNYUANVIDEO",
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
        """Print execution summary."""
        completed = sum(1 for r in self.results if r["status"] == "completed")
        failed = sum(1 for r in self.results if r["status"] == "failed")
        total_duration = sum(r.get("duration_seconds", 0) for r in self.results)

        print("\n" + "="*100)
        print(f"  SUMMARY: {self.model_name}")
        print("="*100)
        print(f"\n  Videos generated: {completed}/{len(self.results)}")
        print(f"  Success rate: {completed/len(self.results)*100:.1f}%")
        print(f"  Failed: {failed}")
        print(f"  Total generation time: {total_duration/60:.1f} minutes")
        print(f"  Average per video: {total_duration/len(self.results) if self.results else 0:.1f} seconds")
        print(f"\n  Output directory: {self.output_dir}")
        print(f"  Results metadata: {self.output_dir / 'results.json'}")
        print("="*100 + "\n")


if __name__ == "__main__":
    generator = HunyuanVideoGenerator()
    generator.run_experiment()
