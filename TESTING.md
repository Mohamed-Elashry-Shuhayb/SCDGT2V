# SCDG-T2V — Comprehensive Testing & Metrics Documentation

This document serves as the single source of truth for the SCDG-T2V validation framework. It details the testing philosophy, file-by-file test purposes, execution commands, and evaluation metrics used in the pipeline.

---

## 🗺️ Testing Framework Architecture

The validation framework is structured hierarchically across three layers:
1. **Unit & Regression Testing**: Verifies correctness of low-level parsing, data shapes, presets, and token norms.
2. **Integration Testing**: Traces data flow across Stage 1 (Semantic Parsing), Stage 2 (Conceptual Graph), and Stage 3 (Conditioning Conversion).
3. **A/B Metric Evaluation**: Measures semantic preservation, prompt enrichment, and visual layout alignment under actual Text-to-Video generation conditions.

```mermaid
graph TD
    A[Input Sentence] --> B[Stage 1: Semantic Parser]
    B --> C[Stage 2: Conceptual Graph]
    C --> D[Stage 3: Conditioning Adapter]
    
    %% Unit Test Layer
    SubGraph1[Unit Testing]
    test_parser_comparison.py -.->|Verify parser V1 vs V2| B
    test_diffusion_adapter.py -.->|Verify shapes, norms & presets| D
    
    %% Integration Layer
    SubGraph2[Integration Testing]
    test_pipeline_stages.py -.->|Trace stage outputs| B
    test_pipeline_stages.py -.->|Trace stage outputs| C
    test_pipeline_stages.py -.->|Trace stage outputs| D
    main.py -.->|Run 15-case test suite| B
    main.py -.->|Run 15-case test suite| C
    main.py -.->|Run 15-case test suite| D
    
    %% Evaluation Layer
    SubGraph3[A/B Evaluation]
    real_video_generation.py -.->|Measure Prompt vs. Caption alignment| SRPS[SRPS Evaluation]
```

---

## 1. Unit & Regression Testing Suites

### A. Parser Verification (`test_parser_comparison.py`)
This script compares the legacy **v1 regex-based parser** with the updated **v2 spaCy-based parser** (`SemanticParserV2`).
* **Sentences Evaluated**: 15 baseline cases representing standard action verbs, and 5 hard cases (passive voice, pronouns, relative clauses, three-actor interactions, and complex causals).
* **Verify Action**: Confirms that `SemanticParserV2` successfully parses the sentences and extracts correct `actor`, `object`, `recipient`, `location`, `manner`, and `motive` roles.

### B. Signal & Model Presets (`test_diffusion_adapter.py`)
A comprehensive suite of ~50 assertions using Python's standard `unittest` framework to validate the output of the `DiffusionAdapter`.
* **Suite 1 (Smoke Tests)**: Runs the adapter on all primitives to verify error-free execution.
* **Suite 2 (Text Conditioning)**: Verifies that structured prompts are correctly enriched with visual settings (camera/lighting) and that primitive-specific CFG scales (e.g. higher CFG for `PROPEL`) are mapped correctly.
* **Suite 3 (Spatial Masks)**: Ensures attention masks have correct shapes (e.g., $64 \times 64$), are binary (`0.0` or `1.0`), and that bounding boxes align correctly (e.g., location mask covers the background, actor mask is properly sized).
* **Suite 4 (Entity Embeddings)**: Validates that the entity key/value embeddings have unit L2-norms and no NaN/Inf values.
* **Suite 5 & 6 (Temporal & Presets)**: Validates multi-event timing (duration matches frames) and preset configurations for target models like **CogVideoX-2B**, **Stable Diffusion**, and **Pyramidal Flow**.

---

## 2. Integration & Stage-by-Stage Verification

### A. Stage Integration (`test_pipeline_stages.py`)
Tests Stage 1 through Stage 3 sequentially on a target sentence (such as the conceptual projectile hit: *"John hit Mary by throwing a stick at her"*).
* **Stage 1 (Parsing)**: Extracts CD primitives using spaCy.
* **Stage 2 (Graph Construction)**: Builds the `TemporalCGChain` conceptual graph.
* **Stage 3 (Conditioning)**: Generates the video script prompts, camera motions, and bounding box layouts.
* **Output**: Generates a full trace saved to `pipeline_trace.json`.

### B. Pipeline Suite (`main.py`)
This is the core test runner that executes the entire pipeline end-to-end.
* Runs the pipeline on **15 standard test cases** representing all 11 CD primitives.
* Computes metrics like the **SRPS** (Semantic Role Preservation Score) using `SentenceTransformers` embeddings.
* Generates visualization PNG plots of the pipeline flow and unified graphs (saved in `output/`).
* Writes a comprehensive JSON report to `output/test_report.json`.

---

## 3. High-Level A/B & Metric Testing

### A. Test Suite Structure
The testing dataset represents 100 sentences across 5 complexity levels (20 each):

| Level | Name | Description | Example |
|-------|------|-------------|---------|
| L1 | SIMPLE | Single verb, 2-3 roles | "John gives Mary a book." |
| L2 | MODERATE | Single verb, 4+ roles (manner/motive/location) | "Alice runs quickly to the park because she is late." |
| L3 | MULTI_VERB | Two verbs in one sentence | "John grabs the ball and throws it to Mary." |
| L4 | MULTI_EVENT | 2-3 sequential sentences | "John gives Mary a book. Then she reads it." |
| L5 | COMPLEX | Nested clauses, instrumentals, 3+ events | "John hit Mary by throwing a stick at her." |

### B. Primary Metrics

#### 1. SRPS — Semantic Role Preservation Score
* **Purpose**: Measures whether the generated video caption preserves the semantic roles (actor, object, recipient, motive, location, manner) from the original prompt.
* **Computation**:
  ```
  For each role r ∈ {actor, object, recipient, motive, location, manner}:
    score(r) = cosine_similarity(embed(original_r), embed(caption_r))
    If both empty: score = 1.0 (preserved by absence)
    If one empty:  score = 0.0 (lost or hallucinated)

  SRPS = Σ weight(r) × score(r)
  ```
* **Role Weights**:
  * **Actor**: 0.35 (Who performs the action)
  * **Object**: 0.25 (What is acted upon)
  * **Recipient**: 0.20 (Who receives)
  * **Motive**: 0.10 (Why)
  * **Location**: 0.05 (Where)
  * **Manner**: 0.05 (How)

#### 2. CLIP-SIM Proxy
* **Purpose**: Approximates CLIP embedding cosine similarity between the input prompt and the generated caption.
* **Computation**:
  `CLIP-SIM = cosine(vec(prompt), vec(caption))` where `vec` is a hashed representation of character n-gram frequencies.

#### 3. Prompt Enrichment Ratio
* **Computation**: `len(structured_prompt) / len(raw_prompt)`
* Measures how much richer the SCDG-conditioned prompt is compared to the raw input. Values > 1.0 indicate enrichment.

#### 4. Role Completeness
* **Computation**: `slots_filled / 6`
* Computes the fraction of non-empty roles in `{actor, object, recipient, motive, location, manner}`.

#### 5. Spatial Specificity
* **Computation**: `spatial_specificity = variance(coverages)`
* Higher variance indicates more differentiated spatial guidance (foreground vs background).

### C. Verdict Classification

| Verdict | Condition | Meaning |
|---------|-----------|---------|
| LARGE GAIN | ΔSRPS ≥ 0.3 | SCDG dramatically improves semantic preservation |
| MODERATE GAIN | 0.1 ≤ ΔSRPS < 0.3 | Meaningful improvement |
| SMALL GAIN | 0 ≤ ΔSRPS < 0.1 | Marginal or no change |
| REGRESSION | ΔSRPS < 0 | SCDG performs worse than baseline |

---

## 4. Multi-Frame Analysis

Instead of captioning only a single frame, the pipeline extracts 3-5 evenly-spaced frames and captions each independently:
`frames = extract at indices [0, N/4, N/2, 3N/4, N-1]`
This captures temporal progression (beginning → middle → end) and provides richer descriptions for SRPS evaluation.

---

## 🏃 Running Tests

The test suite commands are:
```bash
# 1. Compare legacy parser vs. new spaCy parser
python test_parser_comparison.py

# 2. Trace integration stages
python test_pipeline_stages.py

# 3. Validate diffusion adapter constraints (smoke + unit tests)
python test_diffusion_adapter.py

# 4. Run full 15-case test suite and generate graphs
python main.py

# 5. Run A/B evaluation scoring
python real_video_generation.py --score-only --n 3
```
