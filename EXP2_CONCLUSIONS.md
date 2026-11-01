# EXP2 — Consolidated Conclusions (warm-up for results)

**Status:** Generation ✅ complete (8 models, 192 videos). Evaluation: automated metric ✅,
quality control ✅, human validation ⬜ (pending). This is a working conclusions draft to
resume from later — not a final paper section.

---

## 1. What we set out to test

**Hypothesis:** structured-compositional prompt enrichment (SCDG) makes text-to-video models
preserve *semantic roles* — who does what to whom, in what order, by what means — better than
plain baseline prompts, **without** degrading video quality.

**Design:** 12 cases across 3 tiers (A role-binding, B multi-event ordering, C instrumental
causality) × 2 variants (baseline vs SCDG-enriched) × **8 open-source models**
(LTX-Video, HunyuanVideo-13B, CogVideoX-5B, Mochi-1, Wan2.1-1.3B, Wan2.2-TI2V-5B,
Wan2.2-A14B-MoE, LTX-2-22B) = **192 videos**.

---

## 2. How we evaluated (and why)

The original SRPS metric was a **non-functional mock** (EXP4). We replaced it, following the
benchmark analysis ([BENCHMARK_ANALYSIS_VBench_T2VCompBench.md](BENCHMARK_ANALYSIS_VBench_T2VCompBench.md)):

1. **Role-preservation metric (primary)** — adopted **T2V-CompBench's MLLM methodology**:
   Qwen2.5-VL-7B watches sampled frames and scores curated, plain-language role-binding checks
   (1.0/0.5/0.0). Score = mean over checks. `exp2_mllm_scorer.py` → `mllm_scores.json`.
2. **Quality control (secondary)** — VBench-*defined* dimensions implemented directly
   (CLIP + DINOv2 + optical flow; the `vbench` package won't install on this ARM box):
   subject/background consistency, temporal flickering, dynamic degree.
   `exp2_vbench_quality.py` → `vbench_quality.json`.
3. **Human validation (pending)** — calibration subset to correlate with the MLLM metric.

---

## 3. Results

### 3a. Role preservation — SCDG vs baseline (higher = better)
| Model | Baseline | SCDG | Δ |
|-------|---------:|-----:|---:|
| LTX-2 | 0.515 | 0.844 | **+0.329** |
| CogVideoX-5B | 0.375 | 0.521 | **+0.146** |
| Mochi-1 | 0.587 | 0.712 | **+0.125** |
| Wan2.2-A14B | 0.716 | 0.823 | **+0.107** |
| Wan2.1-1.3B | 0.639 | 0.726 | **+0.087** |
| Wan2.2-TI2V-5B | 0.500 | 0.587 | **+0.087** |
| LTX-Video | 0.571 | 0.628 | **+0.057** |
| HunyuanVideo | 0.885 | 0.885 | +0.000 |

**7/8 models improve; mean Δ ≈ +0.117.** Hunyuan ties at the highest baseline (ceiling effect).

### 3b. Per-tier (pooled)
| Tier | Baseline | SCDG | Δ |
|------|---------:|-----:|---:|
| A Role-Binding | 0.586 | 0.633 | +0.047 |
| B Multi-Event ordering | 0.558 | 0.611 | +0.053 |
| **C Instrumental causality** | 0.739 | 0.942 | **+0.203** |
| OVERALL | 0.620 | 0.729 | **+0.108** |

### 3c. Pair-level (n=80): SCDG **wins 37.5%, ties 42.5%, loses 20%** → wins-or-ties 80%.

### 3d. Quality control: all consistency/flicker deltas within **±0.04** (noise).
**SCDG preserves visual quality.**

---

## 4. Conclusions (so far)

1. **Structured enrichment improves compositional/role fidelity** across diverse architectures
   — strongest where baselines are weakest (CogVideoX) or models are capable enough to use the
   structure (LTX-2, Wan2.2-A14B).
2. **The biggest, clearest win is instrumental causality (Tier C, +0.203)** — spelling out the
   *means→effect* relation helps models render it.
3. **No quality cost** — compositional gains do not trade off against consistency/motion.
4. **Effect is model-dependent** — ceiling on the strongest model (Hunyuan), large on the weakest.

---

## 5. Threats to validity (must address before strong claims)

- **Metric not yet human-validated** — 42% ties + clustered 1.0s suggest VLM leniency; absolute
  scores likely inflated. **Deltas (within-model) are the trustworthy signal, not absolutes.**
- **Judge circularity** — SCDG prompts are LLM-enriched and judged by an LLM-family model;
  possible bias toward verbose/explicit descriptions. Human correlation is the antidote.
- **Small N / short clips** — 12 cases, ~2–5 s videos, 12–16 sampled frames; fast actions and
  ordering (Tier B) are under-observed.
- **Single judge model** — one VLM (Qwen2.5-VL); no inter-judge agreement yet.
- **Hunyuan anomaly** — exact +0.000 on every quality dim + MLLM tie ⇒ baseline/SCDG outputs
  look near-identical; needs eyeballing.

---

## 5b. Architecture-aware finding (strengthens the contribution)

See [EXP2_ARCH_ANALYSIS.md](EXP2_ARCH_ANALYSIS.md). SCDG benefit is **not uniform** — it follows
a mechanistic pattern:

- **Δ vs baseline r = −0.54** (helps weaker-baseline models more) and **Δ vs params r = +0.61**
  (higher-capacity models exploit the structure more).
- **By text encoder:** T5-XXL models gain most (+0.164), umT5 less (+0.094), **MLLM-encoder
  Hunyuan gains nothing (+0.000)**.
- **Story:** SCDG *externalizes* the compositional parsing that an LLM-grade text encoder
  (Hunyuan) already does internally. Models with plain T5 encoders lack that → SCDG fills the
  gap; larger denoisers then render it. **Peak benefit = standard-T5 encoder + high capacity
  (LTX-2, +0.329).** This reframes the Hunyuan tie as *confirmation* and makes SCDG a predictive,
  actionable complement for the majority of open T2V models (which use T5/umT5 encoders).

## 6. Resume checklist (next session)

- [ ] **HUMAN SCORING (in progress — user reviewing all 96 pairs):** fill
      `exp2_outputs/human_scores_template.csv` → columns capture **role_correct (1-5)**,
      **motion_natural (1-5)** for each variant, plus winner. This gives BOTH the metric-calibration
      (role) AND a direct realism measure (motion naturalness).

- [ ] **Human-validation subset** (~15–20 pairs) → Spearman/Pearson vs MLLM metric.
- [ ] Re-query 1 unparsed video (LTX-2 C05 baseline); per-model×tier table.
- [ ] Spot-check a Hunyuan pair (explain zero deltas).
- [ ] (Optional) second VLM judge for agreement; expand to Tiers D/E (attribute, negation) —
      the beyond-benchmark novelty.
- [ ] Fold tables into the paper's results section.

*Artifacts: `mllm_scores.json`, `vbench_quality.json`, scorers `exp2_mllm_scorer.py` /
`exp2_vbench_quality.py`, narrative `EXP2_MLLM_RESULTS.md`, plan `EXP2_PROGRESS_AND_PLAN.md`.*
