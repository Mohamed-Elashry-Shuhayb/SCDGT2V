"""
run_pipeline.py — Automated SCDG-T2V Generation & Evaluation Pipeline
======================================================================
Single-command execution: generate → caption (multi-frame) → score → report.

Usage:
  python run_pipeline.py --device cuda --level L1_SIMPLE --n 5
  python run_pipeline.py --device cuda --all
  python run_pipeline.py --score-only
"""

import os, sys, json, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_sentences import (
    TEST_SUITE_100, TESTS_BY_LEVEL, ALL_LEVELS, get_tests,
)
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter

VIDEO_DIR   = os.path.join(HERE, "output_videos")
OUTPUT_DIR  = os.path.join(HERE, "output")
RESULTS_JSON = os.path.join(OUTPUT_DIR, "pipeline_results.json")


# ── Video Generation ─────────────────────────────────────────────────────────

def _load_t2v_model(device):
    from real_video_generation import load_model
    return load_model(device)


def _generate_video(pipe, prompt, path, cfg, seed, device):
    from real_video_generation import generate_video, SEED
    return generate_video(pipe, prompt, path, cfg_scale=cfg, seed=seed, device=device)


def generate_videos(tests, pipe, device, skip_existing=True):
    """Generate baseline + SCDG video pairs for all tests."""
    scdg_pipeline = SCDGPipeline()
    adapter = DiffusionAdapter(32, 32, 768)
    results = {}
    total = len(tests)

    for i, entry in enumerate(tests):
        tid = entry[0]
        raw_prompt = entry[3]
        print(f"\n  [{i+1}/{total}] {tid}: {raw_prompt[:60]}...")

        pipeline_result = scdg_pipeline.run(raw_prompt)
        bundle = adapter.prepare(pipeline_result)
        
        if not bundle.frames:
            # Fallback for empty frame parsing (e.g., unknown verbs)
            frame = type("DummyFrame", (), {
                "structured_prompt": raw_prompt,
                "cfg_scale": 7.5,
                "primitive": "UNKNOWN"
            })()
        else:
            frame = bundle.frames[0]

        base_path = os.path.join(VIDEO_DIR, f"baseline_{tid}.mp4")
        scdg_path = os.path.join(VIDEO_DIR, f"scdg_{tid}.mp4")

        # Baseline
        if skip_existing and os.path.exists(base_path):
            print(f"    [skip] baseline exists")
        else:
            _generate_video(pipe, raw_prompt, base_path, 7.5, 42, device)

        # SCDG
        if skip_existing and os.path.exists(scdg_path):
            print(f"    [skip] scdg exists")
        else:
            _generate_video(pipe, frame.structured_prompt, scdg_path,
                           frame.cfg_scale, 42, device)

        results[tid] = {
            "raw_prompt": raw_prompt,
            "scdg_prompt": frame.structured_prompt,
            "scdg_cfg": frame.cfg_scale,
            "primitive": frame.primitive,
            "level": entry[1],
            "category": entry[2],
            "baseline_path": base_path,
            "scdg_path": scdg_path,
        }

    return results


# ── Multi-Frame Captioning ───────────────────────────────────────────────────

def extract_patch_frames(video_path, n_frames=5):
    """Extract N evenly-spaced frames from a video for analysis."""
    try:
        import imageio
        from PIL import Image
    except ImportError:
        return []

    reader = imageio.get_reader(video_path)
    all_frames = [f for f in reader]
    reader.close()

    if not all_frames:
        return []

    indices = np.linspace(0, len(all_frames)-1, n_frames, dtype=int)
    return [Image.fromarray(all_frames[i]) for i in indices]


def caption_multi_frame(captioner, video_path, n_frames=3):
    """Caption multiple frames and combine into a richer description."""
    frames = extract_patch_frames(video_path, n_frames)
    if not frames:
        return ""

    captions = []
    prompt = "Question: Describe what is happening in this scene in one sentence. Answer:"
    for pil_frame in frames:
        try:
            out = captioner(pil_frame, text=prompt, return_full_text=False)
            if isinstance(out, list):
                out = out[0]
            cap = out.get("generated_text", "").strip()
            if cap and cap not in captions:
                captions.append(cap)
        except Exception:
            try:
                out = captioner(pil_frame)
                if isinstance(out, list):
                    out = out[0]
                cap = out.get("generated_text", "").strip()
                if cap and cap not in captions:
                    captions.append(cap)
            except Exception:
                pass

    return " ".join(captions) if captions else ""


def caption_all(video_results, device):
    """Caption all videos using multi-frame analysis."""
    from real_video_generation import load_captioner
    captioner = load_captioner(device)

    baseline_caps, scdg_caps = [], []
    for tid, d in video_results.items():
        print(f"  [{tid}] captioning...")
        bc = caption_multi_frame(captioner, d["baseline_path"])
        sc = caption_multi_frame(captioner, d["scdg_path"])
        baseline_caps.append(bc)
        scdg_caps.append(sc)
        print(f"    base: {bc[:70]}")
        print(f"    scdg: {sc[:70]}")

    return baseline_caps, scdg_caps


# ── Scoring ──────────────────────────────────────────────────────────────────

def score_results(tests, video_results, baseline_caps, scdg_caps):
    """Run SRPS + CLIP scoring, grouped by complexity level."""
    from ab_test_video_generation import ABTestRunner
    runner = ABTestRunner()

    prompts = [video_results[t[0]]["raw_prompt"] for t in tests]
    results = runner.run_with_real_captions(prompts, baseline_caps, scdg_caps)

    # Attach level metadata
    level_results = {}
    for i, r in enumerate(results):
        level = tests[i][1]
        if level not in level_results:
            level_results[level] = []
        level_results[level].append(r)

    return results, level_results


def print_level_report(level_results):
    """Print per-level summary."""
    print(f"\n{'='*60}")
    print(f"  PER-LEVEL SUMMARY")
    print(f"{'='*60}")
    for level in ALL_LEVELS:
        rs = level_results.get(level, [])
        if not rs:
            continue
        avg_srps_b = np.mean([r.srps_baseline for r in rs])
        avg_srps_s = np.mean([r.srps_scdg for r in rs])
        avg_clip_b = np.mean([r.clip_baseline for r in rs])
        avg_clip_s = np.mean([r.clip_scdg for r in rs])
        n_reg = sum(1 for r in rs if r.delta_srps < 0)
        print(f"\n  {level} ({len(rs)} tests)")
        print(f"    SRPS: {avg_srps_b:.3f} → {avg_srps_s:.3f} (Δ{avg_srps_s-avg_srps_b:+.3f})")
        print(f"    CLIP: {avg_clip_b:.3f} → {avg_clip_s:.3f} (Δ{avg_clip_s-avg_clip_b:+.3f})")
        print(f"    Regressions: {n_reg}/{len(rs)}")


def save_results(results, level_results, output_path):
    """Save comprehensive results JSON."""
    from dataclasses import asdict

    summary = {
        "n_tests": len(results),
        "avg_srps_baseline": round(float(np.mean([r.srps_baseline for r in results])), 3),
        "avg_srps_scdg": round(float(np.mean([r.srps_scdg for r in results])), 3),
        "avg_clip_baseline": round(float(np.mean([r.clip_baseline for r in results])), 3),
        "avg_clip_scdg": round(float(np.mean([r.clip_scdg for r in results])), 3),
    }

    per_level = {}
    for level, rs in level_results.items():
        per_level[level] = {
            "n": len(rs),
            "avg_srps_b": round(float(np.mean([r.srps_baseline for r in rs])), 3),
            "avg_srps_s": round(float(np.mean([r.srps_scdg for r in rs])), 3),
            "avg_clip_b": round(float(np.mean([r.clip_baseline for r in rs])), 3),
            "avg_clip_s": round(float(np.mean([r.clip_scdg for r in rs])), 3),
        }

    data = {
        "summary": summary,
        "per_level": per_level,
        "results": [asdict(r) for r in results],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n  Results saved → {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SCDG-T2V Automated Pipeline")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--level", default=None,
                        help="Run only one level: L1_SIMPLE, L2_MODERATE, etc.")
    parser.add_argument("--n", type=int, default=None,
                        help="Max number of tests to run")
    parser.add_argument("--all", action="store_true",
                        help="Run all 100 tests")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Select tests
    tests = get_tests(level=args.level, n=args.n)
    if not args.all and args.n is None and args.level is None:
        tests = tests[:12]  # default: first 12

    print(f"\n{'█'*60}")
    print(f"  SCDG-T2V Automated Pipeline")
    print(f"  Tests: {len(tests)}  Device: {args.device}")
    print(f"{'█'*60}")

    if not args.score_only:
        pipe = _load_t2v_model(args.device)
        video_results = generate_videos(tests, pipe, args.device,
                                       skip_existing=not args.no_skip)

        if args.generate_only:
            print("\n  Generation complete.")
            return

        baseline_caps, scdg_caps = caption_all(video_results, args.device)
        results, level_results = score_results(tests, video_results,
                                               baseline_caps, scdg_caps)
    else:
        print("  [score-only mode not yet implemented for new pipeline]")
        return

    from ab_test_video_generation import ABTestRunner
    runner = ABTestRunner()
    runner.print_report(results)
    print_level_report(level_results)
    save_results(results, level_results, RESULTS_JSON)

    print(f"\n{'█'*60}")
    print(f"  Done. Videos → {VIDEO_DIR}/")
    print(f"  Results → {RESULTS_JSON}")
    print(f"{'█'*60}\n")


if __name__ == "__main__":
    main()
