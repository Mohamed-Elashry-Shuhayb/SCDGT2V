# SCDG-T2V — Generation Process Documentation

## Overview

This document details the video generation pipeline used in SCDG-T2V, covering
every stage from input text to output video pairs.

---

## Pipeline Architecture

```
Input Text
    │
    ▼
┌──────────────────────┐
│  1. Semantic Parser   │  Rule-based SRL + verb→primitive mapping
│  (semantic_parser.py) │  Handles multi-verb sentences via clause splitting
└──────────┬───────────┘
           │  TemporalChain of CDFrames
           ▼
┌──────────────────────────┐
│  2. Conceptual Graph      │  NetworkX typed nodes/edges
│  (conceptual_graph.py)    │  KG enrichment, co-reference resolution
└──────────┬───────────────┘
           │  TemporalCGChain
           ▼
┌──────────────────────────────┐
│  3. Conditioning Converter    │  Structured prompts, layout specs
│  (conditioning_converter.py)  │  Entity embeddings, visual properties
└──────────┬───────────────────┘
           │  VideoScript with FrameConditioningSignals
           ▼
┌──────────────────────────────┐
│  4. Diffusion Adapter         │  Spatial masks (H×W), entity K/V
│  (diffusion_adapter.py)       │  CFG scale per primitive
└──────────┬───────────────────┘
           │  VideoConditioningBundle
           ▼
┌──────────────────────────────┐
│  5. Video Generation          │  ModelScope T2V (1.7B)
│  (run_pipeline.py)            │  Baseline (raw prompt) + SCDG (structured)
└──────────┬───────────────────┘
           │  MP4 video pairs
           ▼
┌──────────────────────────────┐
│  6. Multi-Frame Captioning    │  BLIP-2 (OPT 2.7B)
│                               │  3-5 frames per video
└──────────┬───────────────────┘
           │  Captions
           ▼
┌──────────────────────────────┐
│  7. A/B Scoring               │  SRPS + CLIP-SIM proxy
│  (ab_test_video_generation.py)│  Per-level aggregation
└──────────────────────────────┘
```

---

## Stage Details

### Stage 1: Semantic Parsing

**Input**: Raw English text
**Output**: `TemporalChain` containing ordered `CDFrame` objects

The parser implements:
- **Sentence segmentation** at punctuation and temporal connectives
- **Multi-verb clause splitting** — sentences with multiple verbs (e.g.,
  "John grabs the ball and throws it") are split at coordinating conjunctions
  ("and", "but", "or") with subject propagation to subjectless clauses
- **Verb decomposition** — complex verbs decompose into causal chains
  (e.g., "throw" → MOVE arm → PROPEL object → PTRANS to target)
- **SRL extraction** — rule-based extraction of ARG0 (actor), ARG1 (object),
  ARG2 (recipient), ARGM-CAU (motive), ARGM-MNR (manner), ARGM-LOC (location)

**CD Primitives** (11 total from Schank 1975):
| Primitive | Description | Example Verbs |
|-----------|-------------|---------------|
| ATRANS | Transfer of possession | give, send, buy |
| PTRANS | Physical locomotion | run, walk, drive |
| MTRANS | Mental information transfer | tell, inform, explain |
| MBUILD | Mental construction | think, decide, imagine |
| PROPEL | Physical force application | push, kick, throw |
| MOVE | Body part movement | wave, nod, raise |
| INGEST | Substance intake | eat, drink, consume |
| EXPEL | Substance expulsion | cry, exhale, cough |
| GRASP | Physical grasping | grab, hold, catch |
| ATTEND | Sense organ application | see, watch, listen |
| SPEAK | Vocal utterance | speak, shout, whisper |

### Stage 2: Conceptual Graph Construction

Each CDFrame becomes a typed `ConceptualGraph` (NetworkX DiGraph) with:
- **Node types**: Person, Object, Place, Event, Action, Concept
- **Edge relations**: Agent, Theme, Recipient, Cause, Location, Manner, Direction
- **Temporal edges**: PRECEDES (different events), CAUSES (causal chain steps)
- **Co-reference**: SAME_ENTITY edges linking identical entities across events
- **KG enrichment**: Built-in knowledge base providing entity types and categories

### Stage 3: Conditioning Signal Generation

Three conditioning signals are produced per frame:

1. **Structured Prompt** — Natural language with camera/lighting hints
   - Example: "John gives book to Mary in the kitchen [medium shot, natural lighting]"

2. **Spatial Layout** — Normalized bounding boxes per entity role
   - Actor: (0.15, 0.20, 0.25, 0.60) — left foreground
   - Recipient: (0.60, 0.20, 0.25, 0.60) — right foreground
   - Object: (0.37, 0.45, 0.26, 0.35) — center midground

3. **Entity Embeddings** — 81-dim vectors (64 char-ngram + 6 role + 11 primitive)

### Stage 4: Diffusion Adapter

Converts conditioning signals to diffusion-ready tensors:
- **Spatial masks**: float32 arrays, shape (N_entities, latent_H, latent_W)
- **Entity K/V**: projected to model_dim via random matrix (81 → 768/2048)
- **CFG scale**: primitive-specific (PROPEL=9.0, MBUILD=6.5, etc.)

### Stage 5: Video Generation

**Model**: ModelScope T2V (`damo-vilab/text-to-video-ms-1.7b`)
- Resolution: 256×256
- Frames: 16 at 8 FPS (~2 seconds)
- Inference steps: 25
- Seed: 42 (fixed for fair comparison)

**Two videos per prompt**:
- **Baseline**: raw prompt, CFG 7.5
- **SCDG-T2V**: structured prompt with camera/lighting hints, primitive-specific CFG

### Stage 6: Multi-Frame Captioning

**Model**: BLIP-2 OPT 2.7B (`Salesforce/blip2-opt-2.7b`)
- Extracts 3 evenly-spaced frames per video (not just middle frame)
- VQA prompt: "Question: Describe what is happening... Answer:"
- Combines unique captions across frames for richer descriptions

### Stage 7: Scoring

See `TESTING_METRICS.md` for detailed metric documentation.

---

## Running the Pipeline

Before running any pipeline operations, you must ensure your python environment is correctly initialized.

### Method 1: Activate Virtual Environment First (Recommended)
```bash
# 1. Activate environment
source venv/bin/activate

# 2. Run your desired suite command directly
python run_pipeline.py --device cuda --all
```

### Method 2: Target the Virtual Binary Directly
If you choose not to activate your shell manually, pass commands through the explicit binary path:

```bash
# Full pipeline — 12 tests on GPU
venv/bin/python run_pipeline.py --device cuda

# All 100 tests
venv/bin/python run_pipeline.py --device cuda --all

# Only Level 1 (simple)
venv/bin/python run_pipeline.py --device cuda --level L1_SIMPLE

# First 5 tests only
venv/bin/python run_pipeline.py --device cuda --n 5

# Generate only (no captioning/scoring)
venv/bin/python run_pipeline.py --device cuda --generate-only

# Original 12-test pipeline
venv/bin/python real_video_generation.py --device cuda
```

---

## Output Files

| File | Description |
|------|-------------|
| `output_videos/baseline_*.mp4` | Videos from raw prompts |
| `output_videos/scdg_*.mp4` | Videos from SCDG-conditioned prompts |
| `output/pipeline_results.json` | Full results with per-level breakdown |
| `baseline_caps.txt` | BLIP-2 captions for baseline videos |
| `scdg_caps.txt` | BLIP-2 captions for SCDG videos |
