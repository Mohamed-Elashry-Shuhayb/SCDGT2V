"""
EXP 2 — VBench-aligned Quality Control Scorer
=============================================

Step #3: confirm SCDG enrichment does NOT degrade visual quality.
Implements the prompt-agnostic VBench quality dimensions directly (the `vbench`
package's pinned deps don't resolve on this ARM/GB10 box), using CLIP + DINOv2 +
optical flow. Per video we compute:

  - subject_consistency   : mean DINOv2 frame-to-frame feature cosine (higher=steadier subject)
  - background_consistency: mean CLIP frame-to-frame feature cosine (higher=steadier scene)
  - temporal_flickering   : 1 - normalized mean |pixel diff| (higher=less flicker)
  - dynamic_degree        : mean Farneback optical-flow magnitude (motion amount; want SCDG≈baseline)

Compares baseline vs SCDG per model. Output: exp2_outputs/vbench_quality.json
Usage: python exp2_vbench_quality.py [--smoke] [--frames 16]
"""

import json, argparse, collections
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from PIL import Image

from exp2_mllm_scorer import sample_frames, MODELS, VARIANTS, OUT_DIR
from exp2_local_ab_ltx import TEST_CASES

DINO_ID = "facebook/dinov2-small"
CLIP_ID = "openai/clip-vit-base-patch32"


def cosine_chain(feats):
    """Mean cosine similarity between consecutive feature rows (L2-normalized)."""
    if len(feats) < 2:
        return None
    f = torch.nn.functional.normalize(feats, dim=-1)
    sims = (f[:-1] * f[1:]).sum(-1)
    return float(sims.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import cv2
    from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor

    print("⏳ Loading DINOv2 + CLIP ...")
    dino = AutoModel.from_pretrained(DINO_ID, torch_dtype=torch.float16).to("cuda").eval()
    dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
    clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
    print("✅ loaded")

    cases = {cid: c for cid, c in TEST_CASES.items()}
    results = []
    for model_name in args.models:
        mdir = OUT_DIR / model_name
        if not mdir.exists():
            continue
        for vid in sorted(mdir.glob("*.mp4")):
            stem = vid.stem
            variant = next((v for v in VARIANTS if stem.endswith(v)), None)
            if not variant:
                continue
            case_id = stem[: -(len(variant) + 1)]
            if case_id not in cases:
                continue
            frames = sample_frames(vid, num=args.frames)
            if len(frames) < 2:
                continue

            with torch.no_grad():
                di = dino_proc(images=frames, return_tensors="pt").to("cuda")
                df = dino(**{k: v.half() if v.is_floating_point() else v for k, v in di.items()})
                dfeat = df.last_hidden_state[:, 0]  # CLS token per frame
                subj = cosine_chain(dfeat.float())

                ci = clip_proc(images=frames, return_tensors="pt").to("cuda")
                cfeat = clip.get_image_features(pixel_values=ci["pixel_values"].half())
                if not torch.is_tensor(cfeat):
                    cfeat = (getattr(cfeat, "image_embeds", None)
                             or getattr(cfeat, "pooler_output", None))
                    if cfeat is None:
                        cfeat = clip.vision_model(pixel_values=ci["pixel_values"].half()).pooler_output
                bg = cosine_chain(cfeat.float())

            arr = [np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]
            diffs = [np.abs(arr[i + 1] - arr[i]).mean() / 255.0 for i in range(len(arr) - 1)]
            flicker = 1.0 - float(np.mean(diffs))

            grays = [cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY) for a in arr]
            mags = []
            for i in range(len(grays) - 1):
                fl = cv2.calcOpticalFlowFarneback(grays[i], grays[i + 1], None,
                                                  0.5, 3, 15, 3, 5, 1.2, 0)
                mags.append(float(np.linalg.norm(fl, axis=2).mean()))
            dyn = float(np.mean(mags)) if mags else 0.0

            rec = {"model": model_name, "case_id": case_id, "tier": cases[case_id]["tier"],
                   "variant": variant, "subject_consistency": subj,
                   "background_consistency": bg, "temporal_flickering": flicker,
                   "dynamic_degree": dyn}
            results.append(rec)
            print(f"  {model_name:16s} {case_id} {variant:13s} subj={subj:.3f} bg={bg:.3f} "
                  f"flick={flicker:.3f} dyn={dyn:.2f}")
            if args.smoke:
                break
        if args.smoke:
            break

    # Aggregate baseline vs scdg per model
    DIMS = ["subject_consistency", "background_consistency", "temporal_flickering", "dynamic_degree"]
    agg = collections.defaultdict(lambda: {v: {d: [] for d in DIMS} for v in VARIANTS})
    for r in results:
        for d in DIMS:
            if r[d] is not None:
                agg[r["model"]][r["variant"]][d].append(r[d])
    summary = {}
    for m, a in agg.items():
        summary[m] = {}
        for d in DIMS:
            b = a["baseline"][d]; s = a["scdg_enriched"][d]
            bm = sum(b) / len(b) if b else None
            sm = sum(s) / len(s) if s else None
            summary[m][d] = {"baseline": bm, "scdg": sm,
                             "delta": (sm - bm) if (bm is not None and sm is not None) else None}
    out = OUT_DIR / ("vbench_quality_smoke.json" if args.smoke else "vbench_quality.json")
    json.dump({"timestamp": datetime.now().isoformat(), "dims": DIMS,
               "summary": summary, "results": results}, open(out, "w"), indent=2)
    print(f"\n✅ Saved -> {out}")

    print("\n=== QUALITY: SCDG delta vs baseline (≈0 = quality preserved) ===")
    print(f"{'Model':16s} {'subj_Δ':>8s} {'bg_Δ':>8s} {'flick_Δ':>8s} {'dyn_Δ':>8s}")
    for m, s in summary.items():
        row = [s[d]["delta"] for d in DIMS]
        print(f"{m:16s} " + " ".join(f"{(v if v is not None else 0):+8.3f}" for v in row))


if __name__ == "__main__":
    main()
