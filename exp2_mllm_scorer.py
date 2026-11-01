"""
EXP 2 — MLLM-based Role-Preservation Scorer (T2V-CompBench methodology)
======================================================================

Replaces the broken SRPS metric (EXP4) with an automated, video-LLM-based
role-preservation score. For each generated video we:
  1. Auto-derive role-binding checks from `semantic_roles_to_preserve`.
  2. Ask Qwen2.5-VL (video input) to judge each check from the video.
  3. Score = mean over checks  (1=clearly shown, 0.5=partial/ambiguous, 0=absent/wrong).

Outputs per (model, case, variant) and a baseline-vs-SCDG comparison per model.

Usage:
  python exp2_mllm_scorer.py                 # score all models
  python exp2_mllm_scorer.py --models LTX-Video Mochi
  python exp2_mllm_scorer.py --smoke         # one pair only (sanity check)
"""

import os, json, argparse, re
from pathlib import Path
from datetime import datetime

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def sample_frames(path, num=12):
    """Evenly sample `num` PIL frames from an mp4 using PyAV (no torchvision)."""
    import av
    from PIL import Image
    container = av.open(str(path))
    stream = container.streams.video[0]
    total = stream.frames or 0
    frames = []
    if total > 0:
        targets = set(int(i * (total - 1) / max(1, num - 1)) for i in range(num))
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in targets:
                frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
            if len(frames) >= num:
                break
    else:  # unknown length: decode all, then subsample
        allf = [Image.fromarray(f.to_ndarray(format="rgb24")) for f in container.decode(video=0)]
        if allf:
            step = max(1, len(allf) // num)
            frames = allf[::step][:num]
    container.close()
    return frames

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
OUT_DIR = Path("exp2_outputs")
MODELS = ["LTX-Video", "HunyuanVideo", "CogVideoX_5B", "Mochi",
          "Wan2.1-1.3B", "Wan2.2-TI2V-5B", "Wan2.2-A14B", "LTX-2"]
VARIANTS = ["baseline", "scdg_enriched"]


# Curated, transparent role-binding checks per case — grounded in the ACTUAL
# generation prompts (exp2_local_ab_ltx.TEST_CASES), capturing the role bindings,
# temporal ordering, and instrumental causality a faithful video must show.
CURATED_CHECKS = {
    "A01": ["John throws a ball to Mary.",
            "Mary catches the ball and then throws it to David.",
            "The actions happen in order: John to Mary first, then Mary to David."],
    "A02": ["Mary passes a book to John.",
            "John receives the book and reads it."],
    "A03": ["Alice gives a pen to Bob.",
            "Bob writes with the pen.",
            "Bob gives the pen back to Alice."],
    "A04": ["David hands keys to Sarah.",
            "Sarah uses the keys to unlock a door and enters."],
    "B01": ["A man (John) reacts as if realizing the time.",
            "John makes a phone call.",
            "Another person (Mary) arrives afterward.",
            "The events occur in order: realize, then call, then arrive."],
    "B02": ["A student studies material.",
            "A teacher reviews or checks the answers.",
            "The student then corrects the work.",
            "The events occur in that order."],
    "B03": ["Alice prepares food.",
            "Bob sets the table.",
            "They eat together afterward."],
    "B04": ["Mary writes a letter.",
            "John reads the letter.",
            "David writes a reply.",
            "The events occur in that order."],
    "C01": ["A person (John) throws a stick.",
            "The thrown stick hits Mary — the throwing is the means of hitting."],
    "C02": ["Mary swings a hammer.",
            "The hammer strikes the window and the window breaks."],
    "C03": ["Alice holds a knife.",
            "Alice uses the knife to cut paper."],
    "C05": ["David jumps and extends his arm.",
            "David catches the ball — the jump and reach are the means of catching."],
}


def load_cases():
    """case_id -> {text, tier, category} from the ACTUAL generation prompts."""
    from exp2_local_ab_ltx import TEST_CASES
    return {cid: {"text": c["text"], "tier": c["tier"], "category": c["category"]}
            for cid, c in TEST_CASES.items()}


def build_checks(case_id, case):
    """Return curated checks for the case (falls back to the scene text)."""
    return CURATED_CHECKS.get(case_id, [f"The video depicts: {case['text']}"])


def build_prompt(case, checks):
    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(checks))
    return (
        "You are an expert evaluator of text-to-video role/compositional fidelity.\n"
        f"Intended scene description: \"{case['text']}\"\n\n"
        "For the video, judge each statement below STRICTLY from what is visually shown.\n"
        "Score each: 1.0 = clearly and correctly shown; 0.5 = partially/ambiguously shown "
        "or roles unclear; 0.0 = absent, wrong, or roles swapped.\n\n"
        f"Statements:\n{numbered}\n\n"
        "Respond with ONLY a JSON object mapping each statement number (as string) to its "
        'score, e.g. {"1": 1.0, "2": 0.5}. No other text.'
    )


def parse_scores(text, n):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except Exception:
        d = {}
    vals = []
    for i in range(1, n + 1):
        v = d.get(str(i), d.get(i))
        try:
            vals.append(max(0.0, min(1.0, float(v))))
        except Exception:
            vals.append(None)
    got = [v for v in vals if v is not None]
    return (sum(got) / len(got) if got else None), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--frames", type=int, default=12)
    args = ap.parse_args()

    cases = load_cases()
    print(f"⏳ Loading {MODEL_ID} ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("✅ Qwen2.5-VL loaded")

    results = []
    for model_name in args.models:
        mdir = OUT_DIR / model_name
        if not mdir.exists():
            print(f"⚠️  skip {model_name} (no dir)")
            continue
        for vid in sorted(mdir.glob("*.mp4")):
            stem = vid.stem
            variant = next((v for v in VARIANTS if stem.endswith(v)), None)
            if not variant:
                continue
            case_id = stem[: -(len(variant) + 1)]
            case = cases.get(case_id)
            if not case:
                continue
            checks = build_checks(case_id, case)
            prompt = build_prompt(case, checks)
            frames = sample_frames(vid, num=args.frames)
            if not frames:
                print(f"  ⚠️  {model_name} {case_id} {variant}: no frames decoded")
                continue
            messages = [{"role": "user", "content": [
                {"type": "video", "video": frames},
                {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            imgs, vids = process_vision_info(messages)
            inputs = processor(text=[text], images=imgs, videos=vids, padding=True,
                               return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            gen = processor.batch_decode(
                [o[len(i):] for i, o in zip(inputs.input_ids, out)],
                skip_special_tokens=True)[0]
            score, per = parse_scores(gen, len(checks))
            rec = {"model": model_name, "case_id": case_id, "tier": case.get("tier"),
                   "category": case.get("category"), "variant": variant,
                   "score": score, "per_check": per, "n_checks": len(checks), "raw": gen.strip()}
            results.append(rec)
            print(f"  {model_name:16s} {case_id} {variant:13s} -> {score}")
            if args.smoke:
                break
        if args.smoke:
            break

    # Aggregate: baseline vs scdg per model
    out_path = OUT_DIR / ("mllm_scores_smoke.json" if args.smoke else "mllm_scores.json")
    agg = {}
    for r in results:
        if r["score"] is None:
            continue
        a = agg.setdefault(r["model"], {"baseline": [], "scdg_enriched": []})
        a[r["variant"]].append(r["score"])
    summary = {}
    for m, a in agg.items():
        b = sum(a["baseline"]) / len(a["baseline"]) if a["baseline"] else None
        s = sum(a["scdg_enriched"]) / len(a["scdg_enriched"]) if a["scdg_enriched"] else None
        summary[m] = {"baseline_mean": b, "scdg_mean": s,
                      "delta": (s - b) if (b is not None and s is not None) else None}
    json.dump({"model_id": MODEL_ID, "timestamp": datetime.now().isoformat(),
               "summary": summary, "results": results}, open(out_path, "w"), indent=2)
    print(f"\n✅ Saved -> {out_path}")
    print("\n=== SCDG vs baseline (role-preservation, higher=better) ===")
    for m, s in summary.items():
        d = s["delta"]
        print(f"  {m:16s} baseline={s['baseline_mean']} scdg={s['scdg_mean']} "
              f"delta={'+' if (d or 0)>=0 else ''}{round(d,3) if d is not None else 'NA'}")


if __name__ == "__main__":
    main()
