# SCDG-T2V — Testing Metrics Documentation

## Overview

This document defines all evaluation metrics used in the SCDG-T2V A/B testing
framework, including computation methods, interpretation, and per-level analysis.

---

## Test Suite Structure

**100 sentences** across 5 complexity levels (20 each):

| Level | Name | Description | Example |
|-------|------|-------------|---------|
| L1 | SIMPLE | Single verb, 2-3 roles | "John gives Mary a book." |
| L2 | MODERATE | Single verb, 4+ roles (manner/motive/location) | "Alice runs quickly to the park because she is late." |
| L3 | MULTI_VERB | Two verbs in one sentence | "John grabs the ball and throws it to Mary." |
| L4 | MULTI_EVENT | 2-3 sequential sentences | "John gives Mary a book. Then she reads it." |
| L5 | COMPLEX | Nested clauses, instrumentals, 3+ events | "John hit Mary by throwing a stick at her." |

---

## Primary Metrics

### 1. SRPS — Semantic Role Preservation Score

**Purpose**: Measures whether the generated video caption preserves the semantic
roles (actor, object, recipient, motive, location, manner) from the original prompt.

**Computation**:
```
For each role r ∈ {actor, object, recipient, motive, location, manner}:
  score(r) = cosine_similarity(char_ngram(original_r), char_ngram(caption_r))
  If both empty: score = 1.0 (preserved by absence)
  If one empty:  score = 0.0 (lost or hallucinated)

SRPS = Σ weight(r) × score(r)
```

**Role Weights**:
| Role | Weight | Rationale |
|------|--------|-----------|
| Actor | 0.35 | Who performs the action — most visually important |
| Object | 0.25 | What is acted upon — second most important |
| Recipient | 0.20 | Who receives — critical for transfer actions |
| Motive | 0.10 | Why — less visually explicit |
| Location | 0.05 | Where — often background |
| Manner | 0.05 | How — subtle visual modifier |

**Interpretation**:
- SRPS ≥ 0.7 — Excellent role preservation
- SRPS 0.4–0.7 — Moderate preservation
- SRPS < 0.4 — Poor preservation
- ΔSRPS > 0 — SCDG improves over baseline
- ΔSRPS < 0 — Regression

### 2. CLIP-SIM Proxy

**Purpose**: Approximates CLIP embedding cosine similarity between the input
prompt and the generated caption.

**Current Implementation**: Char-bigram + char-trigram hashed vectors (dim=64)
with cosine similarity. This is a lightweight proxy; replace with real CLIP
embeddings for production evaluation.

**Computation**:
```
vec(text) = hash-to-bucket(char_2grams + char_3grams, dim=64), L2-normalized
CLIP-SIM = cosine(vec(prompt), vec(caption))
```

### 3. Prompt Enrichment Ratio

```
enrichment = len(structured_prompt) / len(raw_prompt)
```

Measures how much richer the SCDG-conditioned prompt is compared to the raw input.
Values > 1.0 indicate enrichment (camera hints, lighting, role emphasis added).

### 4. Role Completeness

```
slots_filled = count of non-empty roles in {actor, object, recipient, motive, location, manner}
completeness = slots_filled / 6
```

### 5. Spatial Specificity

```
coverage(mask_i) = sum(mask_i) / (H × W)
spatial_specificity = variance(coverages)
```

Higher variance = more differentiated spatial guidance (foreground vs background).
Low variance = uniform masks (less useful spatial conditioning).

### 6. CFG Delta

```
cfg_delta = cfg_scdg - cfg_baseline
```

SCDG uses primitive-specific CFG (e.g., PROPEL=9.0, MBUILD=6.5) vs fixed 7.5 baseline.

---

## Verdict Classification

| Verdict | Condition | Meaning |
|---------|-----------|---------|
| LARGE GAIN | ΔSRPS ≥ 0.3 | SCDG dramatically improves semantic preservation |
| MODERATE GAIN | 0.1 ≤ ΔSRPS < 0.3 | Meaningful improvement |
| SMALL GAIN | 0 ≤ ΔSRPS < 0.1 | Marginal or no change |
| REGRESSION | ΔSRPS < 0 | SCDG performs worse than baseline |

---

## Multi-Frame Analysis

Instead of captioning only the middle frame, the pipeline extracts 3-5
evenly-spaced frames and captions each independently:

```
frames = extract at indices [0, N/4, N/2, 3N/4, N-1]
caption_per_frame = BLIP-2(frame, VQA_prompt)
combined_caption = join(unique(captions))
```

This captures temporal progression (beginning → middle → end) and provides
richer descriptions for SRPS evaluation.

---

## Per-Level Analysis

Results are aggregated per complexity level to identify where SCDG-T2V
provides the most benefit:

```json
{
  "per_level": {
    "L1_SIMPLE": {"n": 20, "avg_srps_b": 0.xx, "avg_srps_s": 0.xx},
    "L2_MODERATE": {"n": 20, ...},
    "L3_MULTI_VERB": {"n": 20, ...},
    "L4_MULTI_EVENT": {"n": 20, ...},
    "L5_COMPLEX": {"n": 20, ...}
  }
}
```

**Expected Patterns**:
- L1/L2: Baseline may perform adequately; SCDG adds marginal value
- L3: SCDG's multi-verb decomposition should show clear gains
- L4/L5: SCDG's causal chain modeling should provide strongest improvements

---

## Output Format

Results are saved to `output/pipeline_results.json`:

```json
{
  "summary": {
    "n_tests": 100,
    "avg_srps_baseline": 0.xxx,
    "avg_srps_scdg": 0.xxx,
    "avg_clip_baseline": 0.xxx,
    "avg_clip_scdg": 0.xxx
  },
  "per_level": { ... },
  "results": [
    {
      "id": "S01",
      "category": "ATRANS",
      "primitive": "GRASP",
      "srps_baseline": 0.xxx,
      "srps_scdg": 0.xxx,
      "clip_baseline": 0.xxx,
      "clip_scdg": 0.xxx,
      "verdict": "SMALL GAIN"
    }
  ]
}
```
