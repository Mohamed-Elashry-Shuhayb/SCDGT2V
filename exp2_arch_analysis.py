"""
EXP2 — Architecture-aware analysis of the SCDG effect.

Correlates each model's SCDG benefit (Δ role-preservation) with architectural
properties, to explain WHEN/WHY structured enrichment helps. Reads mllm_scores.json.

Output: exp2_outputs/arch_analysis.json  (+ printed tables)
"""
import json
from pathlib import Path
from statistics import mean

OUT = Path("exp2_outputs")

# Architecture metadata (DiT-family T2V models). params_b = main denoiser transformer size.
ARCH = {
    "LTX-Video":      {"params_b": 2.0,  "family": "LTX",      "arch": "DiT",         "text_encoder": "T5-XXL",   "vae": "spatiotemporal", "moe": False},
    "HunyuanVideo":   {"params_b": 13.0, "family": "Hunyuan",  "arch": "MMDiT dual",  "text_encoder": "MLLM+CLIP","vae": "Causal 3D",      "moe": False},
    "CogVideoX_5B":   {"params_b": 5.0,  "family": "CogVideoX","arch": "Expert-DiT",  "text_encoder": "T5-XXL",   "vae": "3D",             "moe": False},
    "Mochi":          {"params_b": 10.0, "family": "Mochi",    "arch": "AsymmDiT",    "text_encoder": "T5-XXL",   "vae": "3D",             "moe": False},
    "Wan2.1-1.3B":    {"params_b": 1.3,  "family": "Wan2.1",   "arch": "DiT",         "text_encoder": "umT5-XXL", "vae": "Wan-VAE",        "moe": False},
    "Wan2.2-TI2V-5B": {"params_b": 5.0,  "family": "Wan2.2",   "arch": "DiT",         "text_encoder": "umT5-XXL", "vae": "Wan2.2 HC-VAE",  "moe": False},
    "Wan2.2-A14B":    {"params_b": 14.0, "family": "Wan2.2",   "arch": "MoE-DiT",     "text_encoder": "umT5-XXL", "vae": "Wan-VAE",        "moe": True},
    "LTX-2":          {"params_b": 22.0, "family": "LTX-2",    "arch": "DiT+audio",   "text_encoder": "T5-XXL",   "vae": "spatiotemporal", "moe": False},
}


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else None


def main():
    d = json.load(open(OUT / "mllm_scores.json"))
    summ = d["summary"]
    rows = []
    for m, s in summ.items():
        if m not in ARCH or s["delta"] is None:
            continue
        rows.append({"model": m, "baseline": s["baseline_mean"], "scdg": s["scdg_mean"],
                     "delta": s["delta"], **ARCH[m]})

    rows.sort(key=lambda r: r["delta"], reverse=True)
    print(f"{'Model':16s} {'params':>7s} {'txt-enc':>10s} {'MoE':>4s} {'base':>6s} {'scdg':>6s} {'Δ':>7s}")
    for r in rows:
        print(f"{r['model']:16s} {r['params_b']:6.1f}B {r['text_encoder']:>10s} "
              f"{'Y' if r['moe'] else 'N':>4s} {r['baseline']:6.3f} {r['scdg']:6.3f} {r['delta']:+7.3f}")

    # Correlations of SCDG benefit with architecture properties
    deltas = [r["delta"] for r in rows]
    print("\n=== Correlation of SCDG Δ with architecture (Pearson r, n={}) ===".format(len(rows)))
    corr = {
        "delta_vs_baseline": pearson([r["baseline"] for r in rows], deltas),
        "delta_vs_params":   pearson([r["params_b"] for r in rows], deltas),
    }
    for k, v in corr.items():
        print(f"  {k:22s}: {v:+.3f}" if v is not None else f"  {k}: NA")

    # Group by text encoder
    print("\n=== Mean SCDG Δ by text-encoder family ===")
    by_te = {}
    for r in rows:
        by_te.setdefault(r["text_encoder"], []).append(r["delta"])
    for te, ds in sorted(by_te.items(), key=lambda kv: -mean(kv[1])):
        print(f"  {te:12s}: mean Δ {mean(ds):+.3f}  (n={len(ds)}) models={ [r['model'] for r in rows if r['text_encoder']==te] }")

    json.dump({"rows": rows, "correlations": corr}, open(OUT / "arch_analysis.json", "w"), indent=2)
    print(f"\n✅ Saved -> {OUT/'arch_analysis.json'}")


if __name__ == "__main__":
    main()
