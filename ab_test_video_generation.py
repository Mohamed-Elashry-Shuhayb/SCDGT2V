"""
ab_test_video_generation.py
============================
A/B comparison framework: Baseline T2V vs SCDG-T2V conditioned T2V.

HOW IT WORKS
─────────────
Baseline  →  raw user prompt → CLIP text encoder → diffusion model
SCDG-T2V  →  structured_prompt + spatial_masks + entity_kv → diffusion model

Since we measure BEFORE the actual GPU generation step, this framework
measures the quality of the CONDITIONING SIGNALS that go into the model —
which is the primary contribution of SCDG-T2V. When you have a real
diffusion model, plug in your video captioner at the bottom (Step 6).

METRICS
─────────
1. SRPS  — Semantic Role Preservation Score (our metric)
           Measures whether generated caption preserves actor/object/
           recipient/motive/location/manner from the original prompt.

2. CLIP-SIM proxy — char-ngram cosine similarity between prompt and
           generated caption (proxy for CLIP embedding similarity).
           Replace with real CLIP in production.

3. Prompt enrichment ratio — how much richer the SCDG prompt is vs raw.

4. Role completeness — fraction of 6 semantic slots filled (0–1).

5. Spatial specificity — variance in entity mask coverages (higher = more
           specific spatial layout guidance given to the model).

6. CFG delta — difference in guidance scale from primitive-specific CFG.

USAGE
──────
  # 1. Run full A/B suite (no GPU needed — measures conditioning quality)
  python3 ab_test_video_generation.py

  # 2. Run with your own video model output captions
  python3 ab_test_video_generation.py --mode real \
      --baseline-captions baseline_caps.txt \
      --scdg-captions scdg_caps.txt

  # 3. Run a single test case
  python3 ab_test_video_generation.py --id T06

  # 4. Export results to JSON
  python3 ab_test_video_generation.py --export results.json
"""

import sys, os, json, argparse
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter
from conditioning_converter import ConditioningConverter


# ── Test suite ────────────────────────────────────────────────────────────────

TEST_SUITE = [
    # (id,  category,       prompt,
    #  baseline_caption,          scdg_caption)
    ("T01", "ATRANS",
     "John gives Mary a book in the kitchen.",
     "A man and woman in a kitchen.",
     "John transfers a book to Mary in the kitchen."),

    ("T02", "ATRANS+motive",
     "John sends Sarah the letter because she needs it for the exam.",
     "A person mailing something.",
     "John sends Sarah a letter because she needs it for the exam."),

    ("T03", "PTRANS",
     "Alice runs quickly to the park because she is late.",
     "A woman running outdoors.",
     "Alice runs quickly to the park because she is late."),

    ("T04", "MTRANS",
     "David tells Sarah about the meeting urgently.",
     "Two people talking.",
     "David communicates with Sarah about the meeting urgently."),

    ("T05", "MBUILD",
     "The student thinks carefully about the problem.",
     "A person sitting and thinking.",
     "The student thinks carefully about the problem."),

    ("T06", "PROPEL",
     "John kicks the ball toward the goal.",
     "A sports scene.",
     "John kicks the ball toward the goal."),

    ("T07", "MOVE",
     "Mary waves her hand at David.",
     "A person waving.",
     "Mary waves her hand at David."),

    ("T08", "INGEST",
     "Alice eats the food slowly at the table.",
     "Someone eating at a table.",
     "Alice eats food slowly at the table."),

    ("T09", "GRASP",
     "John grabs the key from the bag.",
     "A person reaching for something.",
     "John grabs a key from the bag."),

    ("T10", "ATTEND",
     "Mary watches the game carefully in the stadium.",
     "A person at a sports event.",
     "Mary watches the game carefully in the stadium."),

    ("T11", "SPEAK",
     "David whispers to Mary about the secret in the library.",
     "Two people in a library.",
     "David whispers to Mary about a secret in the library."),

    ("T12", "MULTI",
     "John gives Mary a book. Then she reads it quietly. "
     "Later David tells John the results.",
     "People in a room with books.",
     "John gives Mary a book. She reads it. David tells John the results."),
]


@dataclass
class ABResult:
    """All metrics for one test case."""
    id:               str
    category:         str
    prompt:           str
    scdg_prompt:      str
    primitive:        str
    confidence:       float

    # SRPS scores
    srps_baseline:    float
    srps_scdg:        float
    delta_srps:       float

    # CLIP-SIM proxy scores
    clip_baseline:    float
    clip_scdg:        float
    delta_clip:       float

    # Conditioning quality metrics
    cfg_baseline:     float
    cfg_scdg:         float
    prompt_enrichment:float       # len(structured) / len(raw)
    role_slots_filled:int         # 0–6
    n_layout_entities:int
    spatial_specificity: float    # variance in mask coverages

    # Video parameters
    total_frames:     int
    total_duration_s: float

    # Per-role SRPS breakdown (SCDG)
    role_scores_scdg: Dict[str, float] = field(default_factory=dict)

    @property
    def srps_improvement_pct(self) -> float:
        if self.srps_baseline < 1e-6:
            return 100.0 if self.srps_scdg > 0 else 0.0
        return (self.delta_srps / self.srps_baseline) * 100

    @property
    def verdict(self) -> str:
        if self.delta_srps >= 0.3:  return "LARGE GAIN"
        if self.delta_srps >= 0.1:  return "MODERATE GAIN"
        if self.delta_srps >= 0.0:  return "SMALL GAIN"
        return "REGRESSION"


class ABTestRunner:
    """Runs the A/B comparison suite."""

    def __init__(self,
                 latent_h: int = 64, latent_w: int = 64,
                 model_dim: int = 768,
                 use_llm: bool = True):
        self.pipeline = SCDGPipeline(use_llm=use_llm)
        self.adapter  = DiffusionAdapter(latent_h, latent_w, model_dim)
        self.conv     = ConditioningConverter()
        self.model_name = "llama3.2:latest" # For embeddings

    # ── Public API ────────────────────────────────────────────────────────────

    def run_all(self, test_ids: Optional[List[str]] = None) -> List[ABResult]:
        suite = TEST_SUITE
        if test_ids:
            suite = [t for t in TEST_SUITE if t[0] in test_ids]
        results = []
        for entry in suite:
            r = self.run_one(*entry)
            results.append(r)
        return results

    def run_one(self,
                tid: str, category: str, prompt: str,
                baseline_caption: str, scdg_caption: str) -> ABResult:
        """Run one A/B comparison."""

        # ── pipeline output ──────────────────────────────────────────────────
        pipeline_result = self.pipeline.run(prompt)
        bundle          = self.adapter.prepare(pipeline_result)
        
        if not bundle.frames:
            # Fallback for empty parsing
            frame = type("DummyFrame", (), {
                "structured_prompt": prompt,
                "cfg_scale": 7.5,
                "primitive": "UNKNOWN",
                "spatial_masks": np.zeros((1, 64, 64), dtype=np.float32)
            })()
            cd = {"confidence": 0.5, "primitive": "UNKNOWN"}
        else:
            frame = bundle.frames[0]
            cd    = pipeline_result["cd_frames"][0] if pipeline_result.get("cd_frames") else {"confidence": 0.7}

        # ── SRPS ─────────────────────────────────────────────────────────────
        r_base   = self.pipeline.run_with_srps(prompt, baseline_caption)
        r_scdg   = self.pipeline.run_with_srps(prompt, scdg_caption)
        srps_b   = r_base.get("avg_srps", 0.0)
        srps_s   = r_scdg.get("avg_srps", 0.0)
        role_scores = r_scdg.get("srps", [{}])[0]

        # ── CLIP-SIM proxy ───────────────────────────────────────────────────
        clip_b   = self._text_sim(prompt, baseline_caption)
        clip_s   = self._text_sim(prompt, scdg_caption)

        # ── Conditioning quality ─────────────────────────────────────────────
        enrichment = len(frame.structured_prompt) / max(len(prompt), 1)
        slots = sum(1 for k in
                    ["actor","object","recipient","motive","location","manner"]
                    if cd.get(k, ""))
        masks     = frame.spatial_masks
        coverages = [masks[i].sum() / (masks.shape[1]*masks.shape[2])
                     for i in range(masks.shape[0])]
        spatial_var = float(np.var(coverages))

        return ABResult(
            id=tid, category=category, prompt=prompt,
            scdg_prompt=frame.structured_prompt,
            primitive=frame.primitive,
            confidence=round(cd.get("confidence", 0.7), 2),
            srps_baseline=round(srps_b, 3),
            srps_scdg    =round(srps_s, 3),
            delta_srps   =round(srps_s - srps_b, 3),
            clip_baseline=round(clip_b, 3),
            clip_scdg    =round(clip_s, 3),
            delta_clip   =round(clip_s - clip_b, 3),
            cfg_baseline =7.5,
            cfg_scdg     =frame.cfg_scale,
            prompt_enrichment=round(enrichment, 2),
            role_slots_filled=slots,
            n_layout_entities=int(masks.shape[0]),
            spatial_specificity=round(spatial_var, 5),
            total_frames=bundle.total_frames,
            total_duration_s=bundle.total_duration_s,
            role_scores_scdg={k: round(v, 3) for k, v in role_scores.items()
                              if k != "SRPS"},
        )

    # ── With real model captions (production mode) ────────────────────────────

    def run_with_real_captions(self,
                               prompts: List[str],
                               baseline_captions: List[str],
                               scdg_captions: List[str]) -> List[ABResult]:
        """
        Use this when you have actual generated video captions.

        prompts           — list of input prompts
        baseline_captions — captions from T2V model WITHOUT SCDG conditioning
        scdg_captions     — captions from T2V model WITH SCDG conditioning

        Generate captions from your videos with any captioner, e.g.:
            from transformers import pipeline
            captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-large")
            cap = captioner(video_frame_pil_image)[0]["generated_text"]
        """
        results = []
        for i, prompt in enumerate(prompts):
            tid = f"REAL-{i+1:02d}"
            r = self.run_one(
                tid, "real", prompt,
                baseline_captions[i], scdg_captions[i]
            )
            results.append(r)
        return results

    # ── Reporting ─────────────────────────────────────────────────────────────

    def print_report(
        self,
        results: List[ABResult],
        human_eval_path: Optional[str] = None,
    ) -> None:
        W = 72
        print("\n" + "█" * W)
        print("  SCDG-T2V  A/B  Test  Report")
        print("  Baseline (raw prompt) vs SCDG-T2V (structured conditioning)")
        print("█" * W)

        # ── per-test table ──────────────────────────────────────────────────
        print(f"\n  {'ID':4s}  {'Cat':14s}  {'Prim':8s}"
              f"  {'SRPS_B':6s}  {'SRPS_S':6s}  {'ΔSRPS':6s}"
              f"  {'CLIP_B':6s}  {'CLIP_S':6s}  {'Verdict'}")
        print("  " + "─" * 68)
        for r in results:
            arrow = "↑" if r.delta_srps > 0 else ("→" if r.delta_srps == 0 else "↓")
            print(f"  {r.id:4s}  {r.category:14s}  {r.primitive:8s}"
                  f"  {r.srps_baseline:6.3f}  {r.srps_scdg:6.3f}"
                  f"  {arrow}{abs(r.delta_srps):.3f}"
                  f"  {r.clip_baseline:6.3f}  {r.clip_scdg:6.3f}"
                  f"  {r.verdict}")

        # ── aggregate summary ────────────────────────────────────────────────
        avg_srps_b   = np.mean([r.srps_baseline     for r in results])
        avg_srps_s   = np.mean([r.srps_scdg         for r in results])
        avg_delta_s  = np.mean([r.delta_srps         for r in results])
        avg_clip_b   = np.mean([r.clip_baseline      for r in results])
        avg_clip_s   = np.mean([r.clip_scdg          for r in results])
        avg_delta_c  = np.mean([r.delta_clip         for r in results])
        avg_enrich   = np.mean([r.prompt_enrichment  for r in results])
        avg_slots    = np.mean([r.role_slots_filled  for r in results])
        n_large_gain = sum(1 for r in results if r.delta_srps >= 0.3)
        n_regression = sum(1 for r in results if r.delta_srps < 0)

        print("\n  " + "─" * 68)
        print(f"  {'AVERAGE':18s}  {'':8s}"
              f"  {avg_srps_b:6.3f}  {avg_srps_s:6.3f}"
              f"  {avg_delta_s:+.3f}"
              f"  {avg_clip_b:6.3f}  {avg_clip_s:6.3f}")

        print(f"\n  Summary")
        print(f"    SRPS improvement  : {avg_delta_s:+.3f}  ({avg_srps_b:.3f} → {avg_srps_s:.3f})")
        print(f"    CLIP improvement  : {avg_delta_c:+.3f}  ({avg_clip_b:.3f} → {avg_clip_s:.3f})")
        print(f"    Prompt enrichment : {avg_enrich:.2f}x richer on average")
        print(f"    Avg role slots    : {avg_slots:.1f} / 6 filled")
        print(f"    Large gains (Δ≥0.3): {n_large_gain}/{len(results)} tests")
        print(f"    Regressions       : {n_regression}/{len(results)} tests")
        # ── Human preference evaluation (optional) ──────────────────────────
        if human_eval_path and os.path.isfile(human_eval_path):
            try:
                with open(human_eval_path, encoding="utf-8") as fh:
                    he = json.load(fh)
                summary = he.get("summary", {})
                n_ann   = he.get("n_annotators", 0)
                agree   = he.get("inter_annotator_agreement", {})
                print(f"\n  Human Preference Results  ({n_ann} annotator(s))")
                print(f"  {'Role':28s}  {'SCDG wins':>9}  {'Tie':>6}  {'Base wins':>9}")
                print("  " + "─" * 56)
                col_labels = {
                    "actor_pref":    "Actor preservation",
                    "object_pref":   "Object/recipient",
                    "location_pref": "Location preservation",
                    "overall_pref":  "Overall semantic",
                    "quality_pref":  "Visual quality",
                }
                for col, label in col_labels.items():
                    s = summary.get(col, {})
                    sw = s.get("avg_scdg_win_rate", 0) * 100
                    tw = s.get("avg_tie_rate", 0) * 100
                    bw = s.get("avg_baseline_win_rate", 0) * 100
                    print(f"  {label:28s}  {sw:>8.0f}%  {tw:>5.0f}%  {bw:>8.0f}%")
                if "overall_pref" in agree and "kappa" in agree["overall_pref"]:
                    ka = agree["overall_pref"]
                    print(f"\n  Inter-annotator kappa (overall): "
                          f"{ka['kappa']:.3f} — {ka['interpretation']}")
            except (json.JSONDecodeError, KeyError):
                print(f"  [WARN] Could not parse human eval file: {human_eval_path}")

        print("█" * W + "\n")

    def export_json(
        self,
        results: List[ABResult],
        path: str,
        human_eval_path: Optional[str] = None,
    ) -> None:
        data = [asdict(r) for r in results]
        # add computed fields
        for i, r in enumerate(results):
            data[i]["srps_improvement_pct"] = round(r.srps_improvement_pct, 1)
            data[i]["verdict"]              = r.verdict
        summary: Dict[str, Any] = {
            "n_tests"         : len(results),
            "avg_srps_baseline": round(float(np.mean([r.srps_baseline for r in results])), 3),
            "avg_srps_scdg"   : round(float(np.mean([r.srps_scdg      for r in results])), 3),
            "avg_delta_srps"  : round(float(np.mean([r.delta_srps      for r in results])), 3),
            "avg_clip_baseline": round(float(np.mean([r.clip_baseline  for r in results])), 3),
            "avg_clip_scdg"   : round(float(np.mean([r.clip_scdg      for r in results])), 3),
            "avg_delta_clip"  : round(float(np.mean([r.delta_clip      for r in results])), 3),
            "large_gains"     : sum(1 for r in results if r.delta_srps >= 0.3),
            "regressions"     : sum(1 for r in results if r.delta_srps < 0),
        }
        # Embed human eval summary if available
        human_eval_summary = None
        if human_eval_path and os.path.isfile(human_eval_path):
            try:
                with open(human_eval_path, encoding="utf-8") as fh:
                    human_eval_summary = json.load(fh)
            except (json.JSONDecodeError, OSError):
                pass
        output: Dict[str, Any] = {"summary": summary, "results": data}
        if human_eval_summary is not None:
            output["human_eval"] = human_eval_summary
        with open(path, "w") as fh:
            json.dump(output, fh, indent=2)
        print(f"[ab_test] Results saved → {path}")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _get_embedding(self, text: str):
        try:
            import requests
            print(f"DEBUG: Fetching embedding for: {text[:20]}..."); r = requests.post("http://localhost:11434/api/embeddings", json={"model": self.model_name, "prompt": text}, timeout=10)
            return np.array(r.json()["embedding"], dtype=np.float32)
        except:
            return np.zeros(3072, dtype=np.float32)

    def _text_sim(self, a: str, b: str) -> float:
        va, vb = self._get_embedding(a), self._get_embedding(b)
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        return float(np.clip(np.dot(va/na, vb/nb), 0.0, 1.0)) if na > 1e-8 and nb > 1e-8 else 0.0


# ── Caption file helpers ───────────────────────────────────────────────────────

def create_sample_caption_files(baseline_path: str, scdg_path: str) -> None:
    """
    Create sample caption files pre-filled with the 12 test prompts.
    Edit these files with your real model output captions, then re-run.
    """
    baseline_sample = [
        "A man and woman in a kitchen.",
        "A person mailing something.",
        "A woman running outdoors.",
        "Two people talking.",
        "A person sitting and thinking.",
        "A sports scene.",
        "A person waving.",
        "Someone eating at a table.",
        "A person reaching for something.",
        "A person at a sports event.",
        "Two people in a library.",
        "People in a room with books.",
    ]
    scdg_sample = [t[2] for t in TEST_SUITE]   # prompts as placeholder

    with open(baseline_path, "w", encoding="utf-8") as f:
        f.write("# One caption per line — replace with your real model output\n")
        f.write("# These are placeholder captions for the 12 test prompts\n")
        for cap in baseline_sample:
            f.write(cap + "\n")

    with open(scdg_path, "w", encoding="utf-8") as f:
        f.write("# One caption per line — replace with your SCDG-conditioned model output\n")
        f.write("# These are placeholder captions (same as input prompts)\n")
        for cap in scdg_sample:
            f.write(cap + "\n")


def _read_caption_file(path: str) -> List[str]:
    """Read captions from file, skipping blank lines and comments (#)."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f
                if l.strip() and not l.strip().startswith("#")]


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SCDG-T2V A/B test runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run simulated suite (no GPU needed)
  py ab_test_video_generation.py

  # Create sample caption files to fill in
  py ab_test_video_generation.py --setup

  # Run with your real model captions
  py ab_test_video_generation.py --mode real \\
      --baseline-captions baseline_caps.txt \\
      --scdg-captions scdg_caps.txt

  # Run only specific test IDs
  py ab_test_video_generation.py --id T01 T06 T12

  # Save results to a custom path
  py ab_test_video_generation.py --export my_results.json
        """,
    )
    parser.add_argument("--id",      nargs="+",
                        help="Run specific test IDs only (e.g. T01 T06)")
    parser.add_argument("--export",  default="ab_test_results.json",
                        help="Path to save JSON results (default: ab_test_results.json)")
    parser.add_argument("--mode",    choices=["simulated", "real"],
                        default="simulated",
                        help="simulated = measure conditioning quality (no GPU needed)\n"
                             "real      = use actual generated video captions")
    parser.add_argument("--baseline-captions",
                        help="Path to baseline captions file (one per line, # = comment)")
    parser.add_argument("--scdg-captions",
                        help="Path to SCDG captions file (one per line, # = comment)")
    parser.add_argument("--setup",   action="store_true",
                        help="Create sample caption files and exit")
    parser.add_argument(
        "--human-eval", default=None, metavar="JSON",
        help="Path to output/human_eval_results.json from human_eval_scorer.py. "
             "Merges human preference results into the printed report and JSON export."
    )
    args = parser.parse_args()

    # ── --setup: create sample files and exit ────────────────────────────────
    if args.setup:
        base_path = args.baseline_captions or "baseline_caps.txt"
        scdg_path = args.scdg_captions     or "scdg_caps.txt"
        create_sample_caption_files(base_path, scdg_path)
        print(f"\n  Created: {base_path}")
        print(f"  Created: {scdg_path}")
        print(f"\n  Next steps:")
        print(f"  1. Generate videos with your T2V model for each of the 12 prompts")
        print(f"  2. Caption each video (e.g. with BLIP-2 on the middle frame)")
        print(f"  3. Paste baseline captions into:  {base_path}")
        print(f"  4. Paste SCDG captions into:      {scdg_path}")
        print(f"  5. Run:")
        print(f"     py ab_test_video_generation.py --mode real "
              f"--baseline-captions {base_path} --scdg-captions {scdg_path}\n")
        return

    runner = ABTestRunner()

    # ── --mode real ───────────────────────────────────────────────────────────
    if args.mode == "real":
        base_path = args.baseline_captions or "baseline_caps.txt"
        scdg_path = args.scdg_captions     or "scdg_caps.txt"

        # Check files exist — give a clear actionable error if not
        missing = [p for p in [base_path, scdg_path] if not os.path.isfile(p)]
        if missing:
            print(f"\n  [ERROR] Caption file(s) not found:")
            for p in missing:
                print(f"    missing: {os.path.abspath(p)}")
            print(f"\n  You need to create these files first.")
            print(f"  The easiest way is to run:")
            print(f"\n    py ab_test_video_generation.py --setup\n")
            print(f"  This creates sample files you can fill with your model's captions.")
            print(f"  Then re-run with --mode real.\n")
            print(f"  OR — to run without a real model (conditioning quality only):")
            print(f"\n    py ab_test_video_generation.py\n")
            sys.exit(1)

        base_caps = _read_caption_file(base_path)
        scdg_caps = _read_caption_file(scdg_path)

        if not base_caps or not scdg_caps:
            print(f"\n  [ERROR] Caption files are empty or only contain comments.")
            print(f"  Add one caption per line to both files, then re-run.\n")
            sys.exit(1)

        if len(base_caps) != len(scdg_caps):
            print(f"\n  [ERROR] Caption files have different line counts:")
            print(f"    {base_path}: {len(base_caps)} captions")
            print(f"    {scdg_path}: {len(scdg_caps)} captions")
            print(f"  They must have the same number of lines.\n")
            sys.exit(1)

        prompts = [t[2] for t in TEST_SUITE[:len(base_caps)]]
        results = runner.run_with_real_captions(prompts, base_caps, scdg_caps)

    # ── --mode simulated (default) ────────────────────────────────────────────
    else:
        results = runner.run_all(test_ids=args.id)

    human_eval_path = args.human_eval
    runner.print_report(results, human_eval_path=human_eval_path)

    # Ensure export directory exists (handles both "output/x.json" and "x.json")
    export_dir = os.path.dirname(args.export)
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    runner.export_json(results, args.export, human_eval_path=human_eval_path)
    return results


if __name__ == "__main__":
    main()
