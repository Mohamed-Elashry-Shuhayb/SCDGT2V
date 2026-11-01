"""
setup_ab_test.py
-----------------
Run this ONCE to:
  1. Create baseline_caps.txt        (placeholder baseline captions for SRPS)
  2. Create scdg_caps.txt            (placeholder SCDG captions for SRPS)
  3. Create human_eval_template.csv  (blind A/B sheet for human evaluators)
  4. Patch ab_test_video_generation.py with the --setup flag + better error handling

Usage:
    py setup_ab_test.py
"""

import os, sys, re, csv, random

# ── 12 test prompts (must match TEST_SUITE in ab_test_video_generation.py) ──

TEST_PROMPTS = [
    "John gives Mary a book in the kitchen.",
    "John sends Sarah the letter because she needs it for the exam.",
    "Alice runs quickly to the park because she is late.",
    "David tells Sarah about the meeting urgently.",
    "The student thinks carefully about the problem.",
    "John kicks the ball toward the goal.",
    "Mary waves her hand at David.",
    "Alice eats the food slowly at the table.",
    "John grabs the key from the bag.",
    "Mary watches the game carefully in the stadium.",
    "David whispers to Mary about the secret in the library.",
    "John gives Mary a book. Then she reads it quietly. Later David tells John the results.",
]

BASELINE_PLACEHOLDERS = [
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

TEST_CATEGORIES = [
    "ATRANS", "ATRANS+motive", "PTRANS", "MTRANS", "MBUILD",
    "PROPEL", "MOVE", "INGEST", "GRASP", "ATTEND", "SPEAK", "MULTI",
]

# ── Step 1: Create caption files ─────────────────────────────────────────────

def create_caption_files():
    base_path = "baseline_caps.txt"
    scdg_path = "scdg_caps.txt"

    with open(base_path, "w", encoding="utf-8") as f:
        f.write("# baseline_caps.txt\n")
        f.write("# One caption per line.\n")
        f.write("# Replace each line with the caption from your BASELINE model output.\n")
        f.write("# Lines starting with # are ignored.\n")
        f.write("#\n")
        f.write("# Prompt the baseline model with the raw sentence (no SCDG conditioning).\n")
        f.write("# Then run a video captioner on the output video middle frame.\n")
        f.write("#\n")
        for i, (prompt, cap) in enumerate(zip(TEST_PROMPTS, BASELINE_PLACEHOLDERS), 1):
            f.write(f"# T{i:02d} prompt: {prompt}\n")
            f.write(cap + "\n")

    with open(scdg_path, "w", encoding="utf-8") as f:
        f.write("# scdg_caps.txt\n")
        f.write("# One caption per line.\n")
        f.write("# Replace each line with the caption from your SCDG-CONDITIONED model output.\n")
        f.write("# Lines starting with # are ignored.\n")
        f.write("#\n")
        f.write("# Use diffusion_adapter.py to get structured_prompt + masks + entity_kv,\n")
        f.write("# feed those into your model, then caption the output video middle frame.\n")
        f.write("#\n")
        for i, prompt in enumerate(TEST_PROMPTS, 1):
            f.write(f"# T{i:02d} prompt: {prompt}\n")
            f.write(prompt + "\n")          # placeholder = same as prompt

    print(f"  [OK] Created: {os.path.abspath(base_path)}")
    print(f"  [OK] Created: {os.path.abspath(scdg_path)}")
    return base_path, scdg_path

# ── Step 2: Create human evaluation template CSV ─────────────────────────────

def create_human_eval_template(seed: int = 42) -> str:
    """
    Create human_eval_template.csv — a blind A/B evaluation sheet.

    Columns
    -------
    prompt_id   : T01 … T12
    category    : CD primitive label
    prompt_text : raw sentence shown to evaluator
    video_A     : path to one video (randomly assigned baseline or scdg)
    video_B     : path to the other video
    actor_pref  : evaluator fills in  A | Tie | B
    object_pref : evaluator fills in  A | Tie | B
    location_pref : evaluator fills in  A | Tie | B
    overall_pref  : evaluator fills in  A | Tie | B
    quality_pref  : evaluator fills in  A | Tie | B   (visual quality)
    notes       : free text

    The CSV has a hidden 'assignment' column (baseline_is_A / scdg_is_A)
    that human_eval_scorer.py uses to de-blind results.  Evaluators
    never see this column — tell them to open the file in any text editor
    or spreadsheet app and fill in the *_pref columns only.
    """
    rng = random.Random(seed)
    out_path = "human_eval_template.csv"

    fieldnames = [
        "prompt_id", "category", "prompt_text",
        "video_A", "video_B",
        "actor_pref", "object_pref", "location_pref",
        "overall_pref", "quality_pref",
        "notes",
        # hidden blinding column — scorer reads this, evaluators ignore it
        "_assignment",
    ]

    rows = []
    for i, (prompt, category) in enumerate(zip(TEST_PROMPTS, TEST_CATEGORIES), 1):
        tid = f"T{i:02d}"
        baseline_video = f"output/videos/{tid}_baseline.mp4"
        scdg_video     = f"output/videos/{tid}_scdg.mp4"

        # Randomly assign which video is A and which is B per prompt
        if rng.random() < 0.5:
            video_a, video_b, assignment = baseline_video, scdg_video, "baseline_is_A"
        else:
            video_a, video_b, assignment = scdg_video, baseline_video, "scdg_is_A"

        rows.append({
            "prompt_id":     tid,
            "category":      category,
            "prompt_text":   prompt,
            "video_A":       video_a,
            "video_B":       video_b,
            "actor_pref":    "",
            "object_pref":   "",
            "location_pref": "",
            "overall_pref":  "",
            "quality_pref":  "",
            "notes":         "",
            "_assignment":   assignment,
        })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Write instructions as a comment row
        f.write("# HOW TO FILL IN THIS SHEET\n")
        f.write("# 1. Open each video_A and video_B side by side (VLC, etc.).\n")
        f.write("# 2. Watch both WITHOUT knowing which used SCDG conditioning.\n")
        f.write("# 3. Fill in *_pref columns:  A  |  Tie  |  B\n")
        f.write("#    actor_pref    : which video better shows the correct actor?\n")
        f.write("#    object_pref   : which video better shows the object/recipient?\n")
        f.write("#    location_pref : which video better preserves the location?\n")
        f.write("#    overall_pref  : overall semantic fidelity to the sentence?\n")
        f.write("#    quality_pref  : which video looks better visually?\n")
        f.write("# 4. Save the file with your name, e.g. human_eval_alice.csv\n")
        f.write("# 5. DO NOT edit the _assignment column — scorer needs it.\n")
        f.write("#\n")
        writer.writerows(rows)

    print(f"  [OK] Created: {os.path.abspath(out_path)}")
    print(f"       {len(rows)} prompts — A/B order randomly blinded (seed={seed})")
    print(f"       Give a copy to each human evaluator.")
    print(f"       Collect filled copies as: human_eval_<name>.csv")
    print(f"       Then run: py human_eval_scorer.py human_eval_*.csv")
    return out_path


# ── Step 3: Patch ab_test_video_generation.py ────────────────────────────────

PATCH_OLD = '''def main():
    parser = argparse.ArgumentParser(description="SCDG-T2V A/B test runner")
    parser.add_argument("--id",      nargs="+", help="Run specific test IDs (e.g. T01 T06)")
    parser.add_argument("--export",  default="output/ab_test_results.json")
    parser.add_argument("--mode",    choices=["simulated","real"], default="simulated")
    parser.add_argument("--baseline-captions", help="Path to baseline caption file (one per line)")
    parser.add_argument("--scdg-captions",     help="Path to SCDG caption file (one per line)")
    args = parser.parse_args()

    runner = ABTestRunner()

    if args.mode == "real" and args.baseline_captions and args.scdg_captions:
        # ── Real model output mode ───────────────────────────────────────────
        with open(args.baseline_captions) as f:
            base_caps = [l.strip() for l in f if l.strip()]
        with open(args.scdg_captions) as f:
            scdg_caps = [l.strip() for l in f if l.strip()]
        prompts = [t[2] for t in TEST_SUITE[:len(base_caps)]]
        results = runner.run_with_real_captions(prompts, base_caps, scdg_caps)
    else:
        # ── Simulated mode (conditioning quality) ───────────────────────────
        results = runner.run_all(test_ids=args.id)

    runner.print_report(results)
    os.makedirs(os.path.dirname(args.export), exist_ok=True)
    runner.export_json(results, args.export)
    return results


if __name__ == "__main__":
    main()'''

PATCH_NEW = '''def _read_caption_file(path):
    """Read captions, skipping blank lines and # comments."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f
                if l.strip() and not l.strip().startswith("#")]


def main():
    parser = argparse.ArgumentParser(description="SCDG-T2V A/B test runner")
    parser.add_argument("--id",      nargs="+", help="Run specific test IDs (e.g. T01 T06)")
    parser.add_argument("--export",  default="ab_test_results.json")
    parser.add_argument("--mode",    choices=["simulated","real"], default="simulated")
    parser.add_argument("--baseline-captions", default="baseline_caps.txt")
    parser.add_argument("--scdg-captions",     default="scdg_caps.txt")
    parser.add_argument("--setup",   action="store_true",
                        help="Create sample caption files and exit")
    args = parser.parse_args()

    # --setup: just print instructions (files already created by setup_ab_test.py)
    if args.setup:
        print("\\n  Run setup_ab_test.py to create caption files:")
        print("    py setup_ab_test.py\\n")
        return

    runner = ABTestRunner()

    if args.mode == "real":
        base_path = args.baseline_captions
        scdg_path = args.scdg_captions
        missing = [p for p in [base_path, scdg_path] if not os.path.isfile(p)]
        if missing:
            print("\\n  [ERROR] Caption file(s) not found:")
            for p in missing:
                print(f"    missing: {os.path.abspath(p)}")
            print("\\n  Fix: run   py setup_ab_test.py")
            print("  This creates the files. Fill them in, then re-run.\\n")
            sys.exit(1)

        base_caps = _read_caption_file(base_path)
        scdg_caps = _read_caption_file(scdg_path)

        if not base_caps or not scdg_caps:
            print("\\n  [ERROR] Caption files are empty (or only have # comments).")
            print("  Add your model captions to both files, then re-run.\\n")
            sys.exit(1)

        if len(base_caps) != len(scdg_caps):
            print(f"\\n  [ERROR] Line count mismatch:")
            print(f"    {base_path}: {len(base_caps)} captions")
            print(f"    {scdg_path}: {len(scdg_caps)} captions")
            print("  Both files must have the same number of caption lines.\\n")
            sys.exit(1)

        prompts = [t[2] for t in TEST_SUITE[:len(base_caps)]]
        results = runner.run_with_real_captions(prompts, base_caps, scdg_caps)
    else:
        results = runner.run_all(test_ids=args.id)

    runner.print_report(results)
    export_dir = os.path.dirname(args.export)
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    runner.export_json(results, args.export)
    return results


if __name__ == "__main__":
    main()'''


def patch_ab_test():  # noqa: C901
    target = "ab_test_video_generation.py"
    if not os.path.isfile(target):
        print(f"  [SKIP] {target} not found — skipping patch")
        return False

    with open(target, "r", encoding="utf-8") as f:
        src = f.read()

    if "_read_caption_file" in src:
        print(f"  [SKIP] {target} already patched")
        return True

    if PATCH_OLD not in src:
        print(f"  [WARN] Could not find patch target in {target}")
        print(f"         You may have a different version — re-download ab_test_video_generation.py")
        return False

    patched = src.replace(PATCH_OLD, PATCH_NEW)
    with open(target, "w", encoding="utf-8") as f:
        f.write(patched)
    print(f"  [OK]  Patched: {os.path.abspath(target)}")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  SCDG-T2V Setup\n  " + "─" * 40)

    print("\n  Step 1 — Creating SRPS caption files...")
    base_path, scdg_path = create_caption_files()

    print("\n  Step 2 — Creating human evaluation template...")
    human_path = create_human_eval_template()

    print("\n  Step 3 — Patching ab_test_video_generation.py...")
    patched = patch_ab_test()

    print("\n  " + "─" * 40)
    print("  Done.\n")
    print("  ┌─ AUTOMATED EVALUATION (SRPS) ──────────────────────────────")
    print("  │")
    print("  │  A) Run simulated mode right now (no GPU needed):")
    print("  │       py ab_test_video_generation.py")
    print("  │")
    print("  │  B) Generate real videos, caption them, fill the files, then:")
    print(f"  │       Edit: {os.path.abspath(base_path)}")
    print(f"  │       Edit: {os.path.abspath(scdg_path)}")
    print("  │       Run:  py ab_test_video_generation.py --mode real")
    print("  │")
    print("  │  Caption format — one caption per line, # = comment:")
    print("  │       # T01 prompt: John gives Mary a book...")
    print("  │       A man handing a book to a woman in a kitchen.")
    print("  │")
    print("  ├─ HUMAN PREFERENCE EVALUATION ─────────────────────────────")
    print("  │")
    print("  │  C) Generate 24 videos (12 pairs): output/videos/T01_baseline.mp4 etc.")
    print(f"  │  D) Give {os.path.abspath(human_path)} to each evaluator.")
    print("  │       They fill in *_pref columns (A | Tie | B) blind.")
    print("  │       Each saves their copy as: human_eval_<name>.csv")
    print("  │")
    print("  │  E) Score all evaluators at once:")
    print("  │       py human_eval_scorer.py human_eval_alice.csv human_eval_bob.csv")
    print("  │       (or with a glob: py human_eval_scorer.py human_eval_*.csv)")
    print("  │")
    print("  └────────────────────────────────────────────────────────────")
    print()
