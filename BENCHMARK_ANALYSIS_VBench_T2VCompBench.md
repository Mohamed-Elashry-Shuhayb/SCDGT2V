# Benchmark Fit Analysis — VBench & T2V-CompBench vs. SCDG

**Question:** Are VBench and/or T2V-CompBench suitable evaluation frameworks for the SCDG
direction (does structured-compositional prompt enrichment improve role/event/causal fidelity
in text-to-video)?

**TL;DR opinion:** **T2V-CompBench is the right primary fit** — adopt its *evaluation
methodology* (MLLM-based scoring) to replace the broken SRPS metric. **VBench is a useful
secondary** quality-control layer (prove SCDG doesn't hurt general video quality). **Neither
covers our two most novel tiers — multi-event temporal/causal ordering (B) and negation (E) —
which is actually good positioning: it's our contribution gap.**

---

## 1. What SCDG actually measures (recap)

`compositional_test_set.json` — 21 cases, 5 tiers, each with `semantic_roles_to_preserve`
(agent/object/recipient per event) and Conceptual-Dependency primitives (PROPEL, GRASP, …):

| Tier | Construct | Example |
|------|-----------|---------|
| A | **Role-Binding** (who does what to whom, multi-agent chains, coreference) | "John throws ball to Mary; she throws to David" |
| B | **Multi-Event temporal/causal ordering** | "John realizes time → calls Mary → Mary arrives" |
| C | **Instrumental causality** (means-end: "hit BY throwing") | "Mary breaks window with a hammer" |
| D | **Attribute-Binding** (attribute↔entity, color, manner) | distinct attributes across two actors |
| E | **Negation** (action fails / goal thwarted) | "tries but does not succeed" |

Core need: an **automated metric that checks semantic-role preservation**, since SRPS was
shown to be a non-functional mock in EXP4 and we currently rely on manual scoring.

---

## 2. VBench (CVPR 2024, Vchitect / Shanghai AI Lab)

**What it is:** 16-dimension benchmark, human-aligned, with fixed per-dimension prompt suites
and off-the-shelf scorers. Two groups:

- *Video Quality (7):* subject consistency, background consistency, temporal flickering,
  motion smoothness, dynamic degree, aesthetic quality, imaging quality.
- *Video–Text Consistency (9):* object class, **multiple objects**, **human action**,
  **color**, **spatial relationship**, scene, temporal style, appearance style, overall consistency.

**Compositional coverage:** coarse and single-clause — one action, one attribute, one spatial
relation. No multi-agent role chains, no event ordering, no causality/instrumentality, no negation.
(VBench-2.0 adds commonsense/physics "intrinsic faithfulness" but still not our constructs.)

**Fit for SCDG:** **Low for the core hypothesis, high as a quality guardrail.** It cannot
measure role preservation, but it's the field-standard way to show "enrichment improved
compositionality **without** degrading motion/consistency/aesthetics" — valuable for reviewer
credibility.

---

## 3. T2V-CompBench (CVPR 2025, Sun et al.)

**What it is:** the purpose-built **compositional** T2V benchmark — 1,400 prompts, 7 categories
(200 each), with category-tailored scorers:

| Category | Method | Maps to SCDG tier |
|----------|--------|-------------------|
| Consistent attribute binding | MLLM | **D** (direct) |
| Dynamic attribute binding | MLLM | **D** (direct) |
| **Action binding** (verbs bound to right subject) | MLLM | **A** (strong) |
| **Object interactions** (multiple objects engaging) | MLLM | **A / C** (strong/partial) |
| Spatial relationships | GroundingDINO / Depth+GroundingSAM | — (minor) |
| Motion binding (movement direction) | GroundingSAM + Dense Optical Tracking | — (minor) |
| Generative numeracy (counting) | GroundingDINO | — |

**Evaluation methods:** MLLM-based (video-LLM answers structured questions about the video —
essentially an automated, rigorous version of our manual "role clarity" scoring),
detection-based (GroundingDINO), tracking-based (DOT).

**Coverage gaps (confirmed):** **no temporal ordering, no causality, no negation.**

**Fit for SCDG:** **High.** Action binding + object interactions + attribute binding directly
overlap our Tiers A, C, D. Its **MLLM-based metric is the natural, credible replacement for SRPS**:
it scores arbitrary prompts by asking a vision-language model targeted questions — which is
exactly what role-preservation checking needs.

---

## 4. The critical distinction: benchmark ≠ metric

Both are **benchmarks** = fixed prompt suite + scoring pipeline, designed to *rank models*.
We do **not** want their prompts (we have our own SCDG suite). We want to **borrow their
scoring methodology** and apply it to our baseline-vs-SCDG video pairs.

- From **T2V-CompBench**: reuse the **MLLM scoring recipe** (structured questions →
  per-role correctness) as our automated role-preservation metric. This is directly adaptable:
  for case A01 we ask the video-LLM "Does John throw the ball to Mary?" / "Does Mary then throw
  it to David?" and score each preserved role.
- From **VBench**: run the **quality dimensions** on our videos as a control to confirm SCDG
  enrichment doesn't trade quality for compositionality.

---

## 5. Coverage map — SCDG tiers vs. the two benchmarks

| SCDG tier | VBench | T2V-CompBench | Verdict |
|-----------|--------|---------------|---------|
| A Role-Binding | weak (human_action) | **strong** (action binding, object interactions) | T2V-CompBench |
| B Multi-Event ordering/causality | ✗ | ✗ | **gap → our novelty** |
| C Instrumental causality | ✗ | partial (object interactions) | partial |
| D Attribute-Binding | partial (color) | **strong** (attribute binding) | T2V-CompBench |
| E Negation | ✗ | ✗ | **gap → our novelty** |
| General quality | **strong** | — | VBench |

---

## 6. Opinion & recommendation

1. **Adopt T2V-CompBench's MLLM-based evaluation as the SCDG automated metric** (replacing SRPS).
   It is CVPR-2025-credible, compositionality-focused, and its question-answering scoring is the
   closest existing method to "did the generated video preserve these semantic roles?". Run it
   locally with an open video-LLM (e.g. Qwen2-VL) on the GB10 — no API needed.
2. **Add VBench as a secondary quality layer** for the 8 models we generated, to demonstrate
   SCDG gains don't come at the cost of motion/consistency/aesthetics.
3. **Frame Tiers B (temporal/causal ordering) and E (negation) as the contribution gap** that
   *neither* SOTA benchmark covers. This strengthens novelty: SCDG extends compositional
   evaluation into ordering/causality/negation that VBench and T2V-CompBench omit. We may need
   a small bespoke MLLM-question protocol for B/E (e.g. "Do the events occur in this order?",
   "Does the actor fail to complete the action?").
4. **Keep human scoring as ground truth** to validate the MLLM metric (report metric–human
   correlation) — this directly fixes the EXP4 failure (SRPS had no human validation).

**Bottom line:** use **T2V-CompBench methodology (primary) + VBench (quality control)**, and
position SCDG's ordering/causality/negation tiers as beyond-benchmark contributions.

---

## 7. Suggested next steps (concrete)

- [ ] Stand up an open video-LLM scorer (Qwen2-VL / similar) on the GB10.
- [ ] Port T2V-CompBench's action-binding + object-interaction + attribute-binding prompt→question
      templates to our 21 cases (auto-derive questions from `semantic_roles_to_preserve`).
- [ ] Run the MLLM metric on all baseline vs SCDG pairs across the 8 models.
- [ ] Run VBench quality dimensions on the same videos as a control.
- [ ] Correlate MLLM-metric scores with the manual `scores.csv` (validate the metric).
- [ ] Author a small B/E protocol (ordering + negation questions) — the novel part.

*Sources: T2V-CompBench (KaiyueSun98/T2V-CompBench, CVPR 2025); VBench (Vchitect/VBench, CVPR 2024).*


Priority ranking (by benefit-to-effort)
🥇 #1 — MLLM-based role-preservation scorer (T2V-CompBench methodology) ← start here

Why first: directly fixes the EXP4 failure (SRPS was a broken mock), it's automated so it scales across all 96 pairs × 8 models with zero manual labor, and it measures the exact construct SCDG targets (did the video preserve agent→action→recipient roles?). Everything else depends on having a working metric.
🥈 #2 — Human scoring (ground-truth subset)

Why: not to score all 192 — just enough to validate the MLLM metric (report metric↔human correlation). This is the credibility step SRPS skipped.
🥉 #3 — VBench quality dimensions (control)

Why: confirms SCDG enrichment doesn't trade video quality for compositionality. Important for a paper, but secondary to proving the core hypothesis.
#4 — Tier B/E bespoke protocol (ordering + negation) — the novel extension, build after the core pipeline works.