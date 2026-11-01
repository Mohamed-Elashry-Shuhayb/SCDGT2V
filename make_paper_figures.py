"""
Generates the figures used in the SCDG-T2V paper draft (Draft_8888.docx).

Reads the real experiment artefacts (exp2_outputs/*.json) so every figure is
reproducible from the recorded EXP2 results.

    python make_paper_figures.py         # writes figures/*.png at 300 dpi
"""

import json
import collections
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
DPI = 300

INK = "#1a1a1a"
MUTED = "#6b7280"
GRID = "#d9dee5"
BASE_C = "#93a3b8"      # baseline
SCDG_C = "#1f6f8b"      # SCDG-enriched
POS_C = "#2a7f62"
NEG_C = "#b4553f"
BOX_FILL = "#eef2f6"
BOX_EDGE = "#7c8b9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

DISPLAY = {
    "LTX-2": "LTX-2 (22B)",
    "CogVideoX_5B": "CogVideoX-5B",
    "Mochi": "Mochi-1 (10B)",
    "Wan2.2-A14B": "Wan2.2-A14B (27B MoE)",
    "Wan2.1-1.3B": "Wan2.1-1.3B",
    "Wan2.2-TI2V-5B": "Wan2.2-TI2V-5B",
    "LTX-Video": "LTX-Video (2B)",
    "HunyuanVideo": "HunyuanVideo (13B)",
}


def save(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------
# Figure 1 — system architecture
# --------------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 74)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fill=BOX_FILL, edge=BOX_EDGE, ls="-",
            fs=6.8, tfs=7.6):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2",
            facecolor=fill, edgecolor=edge, linewidth=1.0, linestyle=ls))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 7.0 - i * 3.4, ln, ha="center", va="top",
                    fontsize=fs, color=MUTED)

    def arrow(x1, y1, x2, y2, ls="-", color="#55606d"):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
            linewidth=1.0, color=color, linestyle=ls, zorder=5))

    # ---- Row 1: linguistic front end ------------------------------------
    y1, h1 = 51, 21
    box(0, y1, 17, h1, "Input text",
        ['"John hit Mary', 'by throwing', 'a stick."'], fill="white", tfs=7.2)
    box(21, y1, 20, h1, "Stage 1 · SRL",
        ["spaCy dependency parse", "ARG0 / ARG1 / ARG2", "ARGM-CAU / TMP / MNR"],
        fs=6.1, tfs=7.2)
    box(45, y1, 23, h1, "Stage 2 · CD frames",
        ["11 conceptual primitives", "verb decomposition:", "hit-by-throwing → 4 frames"],
        fs=6.1, tfs=7.2)
    box(72, y1, 28, h1, "Stage 3 · Conceptual graph",
        ["typed nodes, role-labelled edges", "PRECEDES / CAUSES chaining",
         "SAME_ENTITY co-reference", "40-entry Wikidata-linked KB"], fs=6.1, tfs=7.0)
    for xa, xb in ((17, 21), (41, 45), (68, 72)):
        arrow(xa, y1 + h1 / 2, xb, y1 + h1 / 2)

    # ---- Stage 4 group panel -------------------------------------------
    ax.add_patch(FancyBboxPatch(
        (0, 23), 100, 24, boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor="#f6f8fa", edgecolor="#c4ccd5", linewidth=0.9, zorder=0))
    ax.text(1.6, 46.2, "Stage 4 · Conditioning converter", ha="left", va="top",
            fontsize=7.4, fontweight="bold", color=INK, zorder=2)

    y2, h2 = 24.5, 17.0
    box(2, y2, 30, h2, "Structured prompt",
        ["role-ordered re-serialization", "+ camera / lighting tag",
         "optional LLM enrichment"], fill="#e4eef3", fs=6.2, tfs=7.2)
    box(35, y2, 29, h2, "Layout specification",
        ["primitive-conditioned boxes", "per role (actor, object, …)",
         "→ 64×64 latent masks"], fill="#e4eef3", fs=6.2, tfs=7.2)
    box(67, y2, 31, h2, "Entity embeddings",
        ["384-d MiniLM sentence vector", "+ 6-d role + 11-d primitive",
         "= 401-d → backbone width"], fill="#e4eef3", fs=6.2, tfs=7.2)

    # bus from the CG stage into the three converter outputs
    ax.plot([86, 86], [y1, 49.0], color="#55606d", linewidth=1.0, zorder=4)
    ax.plot([17, 86], [49.0, 49.0], color="#55606d", linewidth=1.0, zorder=4)
    for xc in (17, 49.5, 82.5):
        arrow(xc, 49.0, xc, y2 + h2)

    # ---- Row 3: backbone -------------------------------------------------
    box(14, 4, 72, 11, "Diffusion backbone (frozen)",
        ["cross-attention conditioning — CogVideoX · LTX · Wan · Mochi · HunyuanVideo"],
        fill="white", fs=6.7, tfs=7.4)
    arrow(17, y2, 17, 15)
    ax.text(18.2, 19.6, "text + CFG path\nused in every EXP2 run", ha="left",
            va="center", fontsize=6.3, color=MUTED, style="italic", linespacing=1.4)

    ax.add_patch(FancyBboxPatch(
        (40, 18.0), 58, 4.4, boxstyle="round,pad=0.0,rounding_size=1.0",
        facecolor="white", edgecolor="#a9707a", linewidth=0.9, linestyle="--", zorder=3))
    ax.text(69, 20.2, "Stage 5 · SCDG attention processor  (entity K/V rows, mask bias)",
            ha="center", va="center", fontsize=6.5, color="#8d5b62", zorder=4)
    for xc in (49.5, 82.5):
        arrow(xc, y2, xc, 22.4, ls="--", color="#a9707a")
    arrow(69, 18.0, 69, 15, ls="--", color="#a9707a")

    ax.text(100, 0.4,
            "solid = exercised end-to-end in this study      dashed = implemented but not wired into the evaluated runs",
            ha="right", va="bottom", fontsize=6.4, color=MUTED, style="italic")
    save(fig, "fig1_architecture.png")


# --------------------------------------------------------------------------
# Figure 2 — worked conceptual-graph example with temporal chaining
# --------------------------------------------------------------------------
def fig_cg_example():
    W_IN, X_MAX = 7.2, 106.0
    PT = (W_IN * 72) / X_MAX          # points per data unit (for arrow shrink)
    fig, ax = plt.subplots(figsize=(W_IN, 3.4))
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, 48)
    ax.axis("off")

    TYPE_C = {"Action": "#c76b52", "Person": "#4a7fb5", "Object": "#d9a441",
              "Concept": "#8e8e93"}
    NODES = {}

    def node(key, x, y, label, ntype):
        w = 4.0 + 1.5 * len(label)
        h = 7.0
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.0,rounding_size=2.6",
                                    facecolor=TYPE_C[ntype], edgecolor="white",
                                    linewidth=1.1, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=6.8,
                color="white", fontweight="bold", zorder=4)
        NODES[key] = (x, y, w, h)

    def edge(k1, k2, label, style="-", color="#78828e", rad=0.0, lw=0.9,
             lx=None, ly=None):
        x1, y1, w1, h1 = NODES[k1]
        x2, y2, w2, h2 = NODES[k2]
        horiz = abs(x2 - x1) > abs(y2 - y1)
        rA = (w1 / 2 if horiz else h1 / 2) + 0.6
        rB = (w2 / 2 if horiz else h2 / 2) + 1.4
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=lw, color=color,
                                     linestyle=style,
                                     shrinkA=rA * PT, shrinkB=rB * PT,
                                     connectionstyle=f"arc3,rad={rad}", zorder=2))
        tx = lx if lx is not None else (x1 + x2) / 2
        ty = ly if ly is not None else (y1 + y2) / 2 + 1.6
        ax.text(tx, ty, label, ha="center", va="center", fontsize=6.2,
                color=color, style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9))

    ax.text(53, 47, 'Input:  "John hit Mary by throwing a stick."   →   instrumental decomposition',
            ha="center", va="top", fontsize=7.8, color=INK, fontweight="bold")
    ax.text(24, 39.5, "Event 1 · PROPEL", ha="center", fontsize=7.2,
            color=INK, fontweight="bold")
    ax.text(80, 39.5, "Event 2 · GRASP (impact)", ha="center", fontsize=7.2,
            color=INK, fontweight="bold")

    node("john", 7, 26, "John", "Person")
    node("propel", 25, 30, "PROPEL", "Action")
    node("stick1", 25, 12, "stick", "Object")
    node("mary1", 44, 26, "Mary", "Person")

    node("stick2", 63, 26, "stick", "Object")
    node("grasp", 82, 30, "GRASP", "Action")
    node("manner", 82, 9, "forceful", "Concept")
    node("mary2", 100, 26, "Mary", "Person")

    edge("john", "propel", "Agent", ly=29.6)
    edge("propel", "stick1", "Theme", lx=27.8, ly=21.5)
    edge("propel", "mary1", "Direction", ly=29.6)
    edge("stick2", "grasp", "Agent", ly=29.6)
    edge("grasp", "mary2", "Recipient", ly=29.6)
    edge("manner", "grasp", "Manner", lx=84.8, ly=19.5)

    edge("propel", "grasp", "CAUSES  (w = 1.0)", color="#b4553f", rad=-0.26,
         lw=1.3, lx=53, ly=37.5)
    edge("stick1", "stick2", "SAME_ENTITY", style=(0, (3, 2)), color="#4a7fb5",
         rad=-0.12, lx=44, ly=16.0)
    edge("mary1", "mary2", "SAME_ENTITY", style=(0, (3, 2)), color="#4a7fb5",
         rad=0.34, lx=66, ly=15.0)

    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=6,
                          markerfacecolor=c, markeredgecolor="white", label=t)
               for t, c in TYPE_C.items()]
    ax.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
              fontsize=6.8, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig2_cg_example.png")


# --------------------------------------------------------------------------
# Figure 3 — EXP2 experimental design
# --------------------------------------------------------------------------
def fig_design():
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fill=BOX_FILL, edge=BOX_EDGE, fs=6.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.0,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=1.0))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 7.2 - i * 3.6, ln, ha="center", va="top",
                    fontsize=fs, color=MUTED)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=1.0, color="#55606d"))

    y, h = 21, 20
    box(0, y, 23, h, "12 test cases",
        ["Tier A  role-binding  (4)", "Tier B  multi-event  (4)",
         "Tier C  instrumental  (4)"], fs=6.5)
    box(26, y, 23, h, "2 prompt variants",
        ["baseline (terse)", "SCDG-enriched", "(structured-compositional)"], fs=6.1)
    box(51, y, 21, h, "8 T2V backbones",
        ["T5-XXL  ×4", "umT5-XXL  ×3", "MLLM+CLIP  ×1"])
    box(76, y, 24, h, "192 videos",
        ["12 × 2 × 8", "1.2–6.1 s each", "frozen weights"], fill="#e4eef3")
    for xa, xb in ((23, 26), (49, 51), (72, 76)):
        arrow(xa, y + h / 2, xb, y + h / 2)

    box(11, 1, 36, 14, "Role preservation (primary)",
        ["Qwen2.5-VL-7B judge, 12 sampled frames", "curated checks scored 1.0 / 0.5 / 0.0"],
        fill="#e4eef3", fs=6.5)
    box(53, 1, 36, 14, "Quality control (secondary)",
        ["DINOv2 + CLIP + optical flow", "4 VBench-aligned dimensions"],
        fill="#e4eef3", fs=6.5)
    arrow(85, y, 71, 15.5)
    arrow(85, y, 40, 15.5)
    save(fig, "fig3_experiment_design.png")


# --------------------------------------------------------------------------
# data loading for results figures
# --------------------------------------------------------------------------
def load_scores():
    return json.load(open("exp2_outputs/mllm_scores.json"))


# --------------------------------------------------------------------------
# Figure 4 — per-model role preservation
# --------------------------------------------------------------------------
def fig_role_preservation():
    d = load_scores()
    rows = sorted(d["summary"].items(), key=lambda kv: -kv[1]["delta"])
    labels = [DISPLAY[m] for m, _ in rows]
    base = [v["baseline_mean"] for _, v in rows]
    scdg = [v["scdg_mean"] for _, v in rows]
    delta = [v["delta"] for _, v in rows]

    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    h = 0.36
    ax.barh(y + h / 2, base, height=h, color=BASE_C, label="baseline prompt")
    ax.barh(y - h / 2, scdg, height=h, color=SCDG_C, label="SCDG-enriched prompt")

    for yi, b, s, dl in zip(y, base, scdg, delta):
        ax.text(max(b, s) + 0.015, yi, f"Δ {dl:+.3f}", va="center", fontsize=7.4,
                color=POS_C if dl > 0 else MUTED, fontweight="bold")

    ax.set_yticks(y, labels, fontsize=8, color=INK)
    ax.set_xlim(0, 1.13)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("role-preservation score  (MLLM judge, 0–1, higher is better)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2,
              bbox_to_anchor=(0.5, 1.01))
    save(fig, "fig4_role_preservation.png")


# --------------------------------------------------------------------------
# Figure 5 — per tier + pair-level outcomes
# --------------------------------------------------------------------------
def fig_tiers():
    d = load_scores()
    res = [r for r in d["results"] if r["score"] is not None]

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in res:
        agg[r["tier"]][r["variant"]].append(r["score"])
    tiers = ["A", "B", "C"]
    tnames = ["A\nrole-binding", "B\nmulti-event", "C\ninstrumental", "overall"]
    base, scdg = [], []
    for t in tiers:
        base.append(np.mean(agg[t]["baseline"]))
        scdg.append(np.mean(agg[t]["scdg_enriched"]))
    base.append(np.mean([s for t in tiers for s in agg[t]["baseline"]]))
    scdg.append(np.mean([s for t in tiers for s in agg[t]["scdg_enriched"]]))

    pairs = collections.defaultdict(dict)
    for r in res:
        pairs[(r["model"], r["case_id"])][r["variant"]] = r["score"]
        pairs[(r["model"], r["case_id"])]["tier"] = r["tier"]
    outcome = collections.Counter()
    for v in pairs.values():
        if "baseline" in v and "scdg_enriched" in v:
            b, s = v["baseline"], v["scdg_enriched"]
            key = "win" if s > b else ("tie" if s == b else "loss")
            outcome[(v["tier"], key)] += 1
            outcome[("all", key)] += 1

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    x = np.arange(4)
    w = 0.36
    ax.bar(x - w / 2, base, w, color=BASE_C, label="baseline")
    ax.bar(x + w / 2, scdg, w, color=SCDG_C, label="SCDG-enriched")
    for xi, b, s in zip(x, base, scdg):
        ax.text(xi, max(b, s) + 0.03, f"{s - b:+.3f}", ha="center", fontsize=7.4,
                color=POS_C, fontweight="bold")
    ax.set_xticks(x, tnames, fontsize=7.6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("role-preservation score")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.set_title("(a)  score by compositional tier", fontsize=8.4, color=INK, pad=8)

    ax = axes[1]
    groups = ["all", "A", "B", "C"]
    glabels = ["all pairs", "tier A", "tier B", "tier C"]
    wins = np.array([outcome[(g, "win")] for g in groups], dtype=float)
    ties = np.array([outcome[(g, "tie")] for g in groups], dtype=float)
    loss = np.array([outcome[(g, "loss")] for g in groups], dtype=float)
    tot = wins + ties + loss
    wp, tp, lp = 100 * wins / tot, 100 * ties / tot, 100 * loss / tot
    yy = np.arange(len(groups))[::-1]
    ax.barh(yy, wp, color=POS_C, label="SCDG wins")
    ax.barh(yy, tp, left=wp, color="#c8cfd6", label="tie")
    ax.barh(yy, lp, left=wp + tp, color=NEG_C, label="baseline wins")
    for yi, a, b, c, n in zip(yy, wp, tp, lp, tot):
        if a >= 7:
            ax.text(a / 2, yi, f"{a:.0f}%", ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold")
        if b >= 7:
            ax.text(a + b / 2, yi, f"{b:.0f}%", ha="center", va="center", fontsize=7, color=INK)
        if c >= 7:
            ax.text(a + b + c / 2, yi, f"{c:.0f}%", ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold")
        else:
            ax.text(a + b + c + 1.5, yi, f"{c:.0f}%", ha="left", va="center",
                    fontsize=6.6, color=NEG_C, fontweight="bold")
        ax.text(124, yi, f"n={int(n)}", va="center", ha="right", fontsize=6.8, color=MUTED)
    ax.set_yticks(yy, glabels, fontsize=7.6, color=INK)
    ax.set_xlim(0, 126)
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.45, -0.02))
    ax.set_title("(b)  paired outcomes per model × case", fontsize=8.4, color=INK, pad=8)
    save(fig, "fig5_tier_and_pairs.png")


# --------------------------------------------------------------------------
# Figure 7 — architecture-aware effect
# --------------------------------------------------------------------------
def fig_arch_effect():
    a = json.load(open("exp2_outputs/arch_analysis.json"))
    rows = a["rows"]
    corr = a["correlations"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0),
                             gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.32})

    ax = axes[0]
    fam = collections.defaultdict(list)
    for r in rows:
        fam[r["text_encoder"]].append(r["delta"])
    order = ["T5-XXL", "umT5-XXL", "MLLM+CLIP"]
    means = [np.mean(fam[k]) for k in order]
    ns = [len(fam[k]) for k in order]
    colors = ["#1f6f8b", "#5f97a8", "#b0b7bd"]
    bars = ax.bar(np.arange(3), means, 0.55, color=colors)
    for i, (m, n) in enumerate(zip(means, ns)):
        ax.text(i, m + 0.006, f"{m:+.3f}", ha="center", fontsize=7.8, fontweight="bold", color=INK)
        ax.text(i, -0.012, f"n={n}", ha="center", fontsize=6.8, color=MUTED)
    ax.set_xticks(np.arange(3), order, fontsize=7.8)
    ax.set_ylim(-0.02, 0.20)
    ax.set_ylabel("mean SCDG gain  Δ")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title("(a)  gain by text-encoder family", fontsize=8.4, color=INK, pad=8)

    ax = axes[1]
    xs = [r["baseline"] for r in rows]
    ys = [r["delta"] for r in rows]
    ss = [28 + 9 * r["params_b"] for r in rows]
    cs = ["#1f6f8b" if r["text_encoder"] == "T5-XXL"
          else ("#5f97a8" if r["text_encoder"] == "umT5-XXL" else "#b0b7bd") for r in rows]
    ax.scatter(xs, ys, s=ss, c=cs, alpha=0.85, edgecolor="white", linewidth=1.0, zorder=3)
    m, b = np.polyfit(xs, ys, 1)
    xr = np.linspace(min(xs) - 0.03, max(xs) + 0.03, 20)
    ax.plot(xr, m * xr + b, color=MUTED, linewidth=0.9, linestyle="--", zorder=2)
    off = {"LTX-2": (0, 15, "center"), "CogVideoX_5B": (0, 15, "center"),
           "Mochi": (0, 14, "center"), "Wan2.2-A14B": (0, 15, "center"),
           "Wan2.1-1.3B": (2, -19, "center"), "Wan2.2-TI2V-5B": (-6, -18, "right"),
           "LTX-Video": (0, -18, "center"), "HunyuanVideo": (0, -18, "center")}
    for r in rows:
        dx, dy, ha = off[r["model"]]
        ax.annotate(DISPLAY[r["model"]].split(" (")[0], (r["baseline"], r["delta"]),
                    textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=6.6, color=INK)
    ax.set_xlabel("baseline role preservation")
    ax.set_ylabel("SCDG gain  Δ")
    ax.set_xlim(0.31, 0.96)
    ax.set_ylim(-0.07, 0.42)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.text(0.97, 0.72, f"r = {corr['delta_vs_baseline']:.2f}  (Δ vs baseline)\n"
                        f"r = {corr['delta_vs_params']:.2f}  (Δ vs parameters)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color=MUTED, linespacing=1.5)
    ax.set_title("(b)  gain vs. baseline capability (bubble = parameters)",
                 fontsize=8.4, color=INK, pad=8)
    save(fig, "fig7_architecture_effect.png")


# --------------------------------------------------------------------------
# Figure 6 — quality control
# --------------------------------------------------------------------------
def fig_quality():
    q = json.load(open("exp2_outputs/vbench_quality.json"))["summary"]
    models = ["LTX-2", "CogVideoX_5B", "Mochi", "Wan2.2-A14B", "Wan2.1-1.3B",
              "Wan2.2-TI2V-5B", "LTX-Video", "HunyuanVideo"]
    dims = [("subject_consistency", "subject\nconsistency"),
            ("background_consistency", "background\nconsistency"),
            ("temporal_flickering", "temporal\nflickering")]

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    x = np.arange(len(models))
    w = 0.26
    cols = ["#1f6f8b", "#5f97a8", "#93a3b8"]
    ax.axhspan(-0.04, 0.04, color="#eef2f6", zorder=0)
    for i, (key, name) in enumerate(dims):
        vals = [q[m][key]["delta"] for m in models]
        ax.bar(x + (i - 1) * w, vals, w, color=cols[i], label=name.replace("\n", " "), zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.9, zorder=4)
    ax.set_xticks(x, [DISPLAY[m].split(" (")[0] for m in models], fontsize=7.2, rotation=18,
                  ha="right", color=INK)
    ax.set_ylabel("SCDG − baseline  (Δ)")
    ax.set_ylim(-0.075, 0.075)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.annotate("all dimensions exactly 0.000\n(near-static outputs, §5.5)",
                xy=(7, 0.002), xytext=(6.55, 0.045), fontsize=6.4, color=MUTED,
                ha="center", style="italic", linespacing=1.4,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.7))
    ax.text(0.995, 0.03, "shaded band = ±0.04 (measurement noise)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.8, color=MUTED, style="italic")
    save(fig, "fig6_quality_control.png")


if __name__ == "__main__":
    fig_architecture()
    fig_cg_example()
    fig_design()
    fig_role_preservation()
    fig_tiers()
    fig_arch_effect()
    fig_quality()
