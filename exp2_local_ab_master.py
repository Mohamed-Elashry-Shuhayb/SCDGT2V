"""
EXP 2: Local Model A/B Testing (CogVideoX_5B, HunyuanVideo, LTX-Video)
======================================================================

Master orchestrator for running 12 compositional test cases across 3 local models.
Generates baseline vs SCDG-enriched prompts and calls local model APIs.

Models:
  1. CogVideoX_5B (Open-source, ~5B params)
  2. HunyuanVideo (Tencent's video gen)
  3. LTX-Video (Open-source)

Structure:
  - 12 test cases (Tier A-C: role-binding, multi-event, instrumental)
  - 2 variants per case: baseline (simple) vs SCDG-enriched
  - Total: 12 × 3 models × 2 variants = 72 video generations

Duration: ~2-4 hours (depending on GPU)
GPU Required: 12GB+ VRAM per model
"""

import json
import time
import os
from dataclasses import dataclass
from typing import Dict, List
from pathlib import Path

# Test cases from compositional set (12 hardest cases: Tier A-C)
TEST_CASES = {
    # TIER A: Role-Binding (4 cases)
    "A01": {
        "text": "John throws the ball to Mary. She catches it and throws it to David.",
        "tier": "A",
        "category": "role-binding",
        "roles": {"actor": "John", "recipient": "Mary", "object": "ball"},
        "baseline": "John throws ball to Mary who catches and throws to David",
        "scdg_enriched": "John propels a ball toward Mary in a smooth pass, who catches it gracefully and immediately throws it to David in a rapid chain of exchanges [tracking shot, bright outdoor lighting]"
    },
    "A02": {
        "text": "Mary passes the book to John, who immediately reads it.",
        "tier": "A",
        "category": "role-binding",
        "roles": {"actor": "Mary", "recipient": "John", "object": "book"},
        "baseline": "Mary passes book to John who reads it",
        "scdg_enriched": "Mary hands the book to John with deliberate care, who accepts it and settles in to read it intently, his attention fully absorbed [medium close-up, warm indoor lighting]"
    },
    "A03": {
        "text": "Alice gives Bob a pen. Bob writes with it and gives it back to Alice.",
        "tier": "A",
        "category": "role-binding",
        "roles": {"actor": "Alice", "recipient": "Bob", "object": "pen"},
        "baseline": "Alice gives Bob a pen. Bob writes and gives it back",
        "scdg_enriched": "Alice extends a pen toward Bob with a gentle gesture, who accepts it and uses it to write with concentration before returning it to Alice [desk setting, soft natural light]"
    },
    "A04": {
        "text": "David hands Sarah the keys. Sarah unlocks the door and enters.",
        "tier": "A",
        "category": "role-binding",
        "roles": {"actor": "David", "recipient": "Sarah", "object": "keys"},
        "baseline": "David hands Sarah keys. Sarah unlocks door and enters",
        "scdg_enriched": "David places the keys into Sarah's palm, who immediately steps forward and inserts them into the lock, turning decisively to open the door and step inside [entrance, ambient lighting]"
    },

    # TIER B: Multi-Event Ordering (4 cases)
    "B01": {
        "text": "John realizes the time. He calls Mary urgently. Mary arrives quickly.",
        "tier": "B",
        "category": "multi-event",
        "roles": {"actor": "John", "recipient": "Mary", "manner": "urgently"},
        "baseline": "John realizes time. He calls Mary urgently. Mary arrives quickly",
        "scdg_enriched": "John suddenly realizes the time with alarm on his face. He quickly dials Mary's number with urgency, speaking intensely into the phone. Mary hears the call, grabs her things, and arrives breathlessly within minutes [multiple locations, dynamic lighting]"
    },
    "B02": {
        "text": "The student studies the material. The teacher reviews the answers. The student corrects them.",
        "tier": "B",
        "category": "multi-event",
        "roles": {"actor": "student", "recipient": "material", "co_actor": "teacher"},
        "baseline": "Student studies material. Teacher reviews answers. Student corrects them",
        "scdg_enriched": "The student leans over the desk, studying the material with focused intensity. The teacher circles answers with a pen, providing feedback. The student reads the corrections carefully and amends the errors with renewed understanding [classroom, fluorescent lighting]"
    },
    "B03": {
        "text": "Alice prepares the food. Bob sets the table. They eat together.",
        "tier": "B",
        "category": "multi-event",
        "roles": {"actor": "Alice", "co_actor": "Bob", "object": "food"},
        "baseline": "Alice prepares food. Bob sets table. They eat together",
        "scdg_enriched": "Alice moves around the kitchen with practiced ease, preparing an appetizing meal with care. Bob arranges the table with plates and utensils, creating an inviting setting. They sit down together and begin eating, sharing the moment [kitchen and dining room, warm lighting]"
    },
    "B04": {
        "text": "Mary writes the letter. John reads it. David replies to it.",
        "tier": "B",
        "category": "multi-event",
        "roles": {"actor": "Mary", "recipient": "John", "secondary": "David"},
        "baseline": "Mary writes letter. John reads it. David replies to it",
        "scdg_enriched": "Mary sits at a desk and writes a letter with a pen, her words flowing thoughtfully onto the page. John receives it, opens it carefully, and reads with growing interest. David then writes his own response, composing a reply with equal thoughtfulness [multiple locations, period lighting]"
    },

    # TIER C: Instrumental Causality (4 cases)
    "C01": {
        "text": "John hit Mary by throwing a stick at her.",
        "tier": "C",
        "category": "instrumental",
        "roles": {"actor": "John", "patient": "Mary", "instrument": "stick"},
        "baseline": "John throws stick at Mary",
        "scdg_enriched": "John grasps a stick firmly and with force throws it at Mary, the impact evident in her reaction as the stick reaches her [outdoor, overcast lighting]"
    },
    "C02": {
        "text": "Mary breaks the window by hitting it with a hammer.",
        "tier": "C",
        "category": "instrumental",
        "roles": {"actor": "Mary", "patient": "window", "instrument": "hammer"},
        "baseline": "Mary breaks window with hammer",
        "scdg_enriched": "Mary grasps a hammer firmly and swings it with controlled force toward the window, her arm extended in a decisive arc, the glass shattering upon impact [wide shot, high contrast lighting]"
    },
    "C03": {
        "text": "Alice cuts the paper by using a knife carefully.",
        "tier": "C",
        "category": "instrumental",
        "roles": {"actor": "Alice", "patient": "paper", "instrument": "knife", "manner": "carefully"},
        "baseline": "Alice cuts paper with knife carefully",
        "scdg_enriched": "Alice holds the paper steady with one hand while carefully guiding a sharp knife along its edge, making a precise cut with focused concentration [close-up, bright overhead lighting]"
    },
    "C05": {
        "text": "David catches the ball by jumping and extending his arm.",
        "tier": "C",
        "category": "instrumental",
        "roles": {"actor": "David", "object": "ball", "manner": "jumping"},
        "baseline": "David catches ball by jumping",
        "scdg_enriched": "David watches the ball arc toward him, then propels his body upward in a powerful jump, extending his arm fully to intercept the ball mid-air with a swift, decisive catch [outdoor stadium, dynamic lighting]"
    },
}

@dataclass
class ExperimentResult:
    """Result for a single video generation."""
    case_id: str
    model: str
    variant: str  # "baseline" or "scdg_enriched"
    prompt: str
    output_path: str
    timestamp: str
    status: str  # "pending", "running", "completed", "failed"
    error: str = None
    duration_seconds: float = None


class LocalModelExperiment:
    """Orchestrates experiments across local models."""

    def __init__(self, output_dir: str = "exp2_outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
        self.model_configs = {
            "CogVideoX_5B": self._get_cogvideox_config(),
            "HunyuanVideo": self._get_hunyuan_config(),
            "LTX-Video": self._get_ltx_config(),
        }

    def _get_cogvideox_config(self) -> Dict:
        """Configuration for CogVideoX_5B."""
        return {
            "model_name": "CogVideoX_5B",
            "hf_model": "THUDM/CogVideoX-5B",
            "device": "cuda",
            "dtype": "fp16",
            "num_frames": 169,
            "frame_rate": 8,
            "resolution": (1360, 768),
            "duration": 21.125,  # seconds
            "notes": "Open-source, 5B params, requires ~12GB VRAM"
        }

    def _get_hunyuan_config(self) -> Dict:
        """Configuration for HunyuanVideo."""
        return {
            "model_name": "HunyuanVideo",
            "hf_model": "tencent/HunyuanVideo",
            "device": "cuda",
            "dtype": "fp16",
            "num_frames": 129,
            "frame_rate": 24,
            "resolution": (1280, 720),
            "duration": 5.375,  # seconds
            "notes": "Tencent model, ~10B params, requires ~14GB VRAM"
        }

    def _get_ltx_config(self) -> Dict:
        """Configuration for LTX-Video."""
        return {
            "model_name": "LTX-Video",
            "hf_model": "Lightricks/LTX-Video",
            "device": "cuda",
            "dtype": "fp16",
            "num_frames": 121,
            "frame_rate": 24,
            "resolution": (848, 480),
            "duration": 5.0,  # seconds
            "notes": "Open-source, lightweight, requires ~8GB VRAM"
        }

    def generate_plan(self) -> List[Dict]:
        """Create execution plan: 12 cases × 3 models × 2 variants = 72 videos."""
        plan = []
        for model_name in self.model_configs.keys():
            for case_id, case_data in TEST_CASES.items():
                for variant in ["baseline", "scdg_enriched"]:
                    plan.append({
                        "case_id": case_id,
                        "model": model_name,
                        "variant": variant,
                        "prompt": case_data[variant],
                        "tier": case_data["tier"],
                        "category": case_data["category"],
                        "text": case_data["text"],
                    })
        return plan

    def print_execution_plan(self):
        """Print the execution plan."""
        plan = self.generate_plan()
        print("\n" + "="*100)
        print("  EXP 2: LOCAL MODEL A/B TESTING - EXECUTION PLAN")
        print("="*100)
        print(f"\n  Total videos to generate: {len(plan)}")
        print(f"  Models: {len(self.model_configs)} (CogVideoX_5B, HunyuanVideo, LTX-Video)")
        print(f"  Test cases: {len(TEST_CASES)} (Tier A-C, 4 per tier)")
        print(f"  Variants per case: 2 (baseline + SCDG-enriched)")
        print(f"  Structure: 12 cases × 3 models × 2 variants = 72 videos\n")

        print("  MODEL SPECIFICATIONS:")
        for model_name, config in self.model_configs.items():
            print(f"\n    {model_name}:")
            print(f"      HF Model: {config['hf_model']}")
            print(f"      Frames: {config['num_frames']} @ {config['frame_rate']} fps ({config['duration']}s)")
            print(f"      Resolution: {config['resolution']}")
            print(f"      VRAM needed: {config['notes']}")

        print("\n  TEST CASES BREAKDOWN:")
        tier_counts = {}
        for case_id, case in TEST_CASES.items():
            tier = case["tier"]
            if tier not in tier_counts:
                tier_counts[tier] = 0
            tier_counts[tier] += 1

        for tier in sorted(tier_counts.keys()):
            print(f"    Tier {tier}: {tier_counts[tier]} cases × 3 models × 2 variants = {tier_counts[tier]*3*2} videos")

        print("\n  EXECUTION ORDER (Sequential by model, then case, then variant):")
        for i, item in enumerate(plan[:12], 1):  # Show first 12 as example
            print(f"    {i}. {item['model']:15s} | {item['case_id']} ({item['tier']}) | {item['variant']:15s}")
        if len(plan) > 12:
            print(f"    ... ({len(plan)-12} more)")

        print("\n  ESTIMATED DURATION:")
        avg_secs_per_video = 120  # ~2 min per video generation (varies by model)
        total_hours = (len(plan) * avg_secs_per_video) / 3600
        print(f"    ~{avg_secs_per_video}s per video × {len(plan)} videos = {total_hours:.1f} hours")
        print(f"    (Can run models in parallel if GPU memory allows)\n")

        print("="*100 + "\n")


def setup_cogvideox():
    """Setup code for CogVideoX_5B."""
    setup_code = '''
# SETUP: CogVideoX_5B
# ==================

# 1. Install dependencies
# pip install diffusers transformers accelerate opencv-python pillow

# 2. Test import
from diffusers import CogVideoXPipeline
from transformers import T5EncoderModel, AutoTokenizer
import torch

# 3. Load model
model_id = "THUDM/CogVideoX-5B"
pipeline = CogVideoXPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="cuda",
)

# 4. Generate video
prompt = "John propels a ball toward Mary who catches it gracefully"
video_frames = pipeline(
    prompt=prompt,
    num_inference_steps=50,
    guidance_scale=7.5,
).frames[0]

# 5. Save video
from PIL import Image
import imageio
imageio.mimsave("output.mp4", video_frames)
    '''
    return setup_code


def setup_hunyuan():
    """Setup code for HunyuanVideo."""
    setup_code = '''
# SETUP: HunyuanVideo
# ==================

# 1. Install dependencies
# pip install diffusers torch transformers accelerate

# 2. Test import
from diffusers import HunyuanVideoPipeline
import torch

# 3. Load model
pipeline = HunyuanVideoPipeline.from_pretrained(
    "tencent/HunyuanVideo",
    torch_dtype=torch.float16,
    device_map="cuda",
)

# 4. Generate video
prompt = "Mary hands the book to John who reads it intently"
output = pipeline(
    prompt=prompt,
    height=720,
    width=1280,
    num_frames=129,
    num_inference_steps=30,
)

# 5. Save video
output.frames[0].save("output.mp4")
    '''
    return setup_code


def setup_ltx():
    """Setup code for LTX-Video."""
    setup_code = '''
# SETUP: LTX-Video
# ===============

# 1. Install dependencies
# pip install diffusers torch transformers accelerate

# 2. Test import
from diffusers import LTXVideoPipeline
import torch

# 3. Load model
pipeline = LTXVideoPipeline.from_pretrained(
    "Lightricks/LTX-Video",
    torch_dtype=torch.float16,
    device_map="cuda",
)

# 4. Generate video
prompt = "Alice extends a pen toward Bob who accepts it and uses it to write"
output = pipeline(
    prompt=prompt,
    height=480,
    width=848,
    num_frames=121,
    num_inference_steps=40,
)

# 5. Save video
output.frames[0].save("output.mp4")
    '''
    return setup_code


if __name__ == "__main__":
    # Initialize experiment
    exp = LocalModelExperiment(output_dir="exp2_outputs")

    # Print execution plan
    exp.print_execution_plan()

    # Save plan to JSON
    plan = exp.generate_plan()
    os.makedirs("exp2_outputs", exist_ok=True)

    with open("exp2_outputs/execution_plan.json", "w") as f:
        json.dump({
            "exp_id": "EXP2_LOCAL_MODELS",
            "total_videos": len(plan),
            "models": list(exp.model_configs.keys()),
            "test_cases": len(TEST_CASES),
            "variants_per_case": 2,
            "plan": plan,
        }, f, indent=2)

    print("\n📋 Execution plan saved → exp2_outputs/execution_plan.json")

    # Print setup instructions
    print("\n" + "="*100)
    print("  SETUP INSTRUCTIONS FOR EACH MODEL")
    print("="*100)

    print("\n[1] CogVideoX_5B Setup:")
    print(setup_cogvideox())

    print("\n[2] HunyuanVideo Setup:")
    print(setup_hunyuan())

    print("\n[3] LTX-Video Setup:")
    print(setup_ltx())

    print("\n" + "="*100)
    print("  NEXT STEPS")
    print("="*100)
    print("""
1. Choose which model to start with (suggest: LTX-Video first—smallest, fastest)
2. Run the setup code for that model
3. Run exp2_local_ab_{model}.py to generate videos for all 12 cases × 2 variants
4. Videos will be saved to: exp2_outputs/{model}/{case_id}_{variant}.mp4
5. Repeat for other models (can run in parallel if GPU memory allows)
6. After all videos generated, run exp2_local_score_manual.py to prepare scoring interface

Estimated Total Time: 2-4 hours depending on GPU speed and parallelization
    """)
    print("="*100 + "\n")
