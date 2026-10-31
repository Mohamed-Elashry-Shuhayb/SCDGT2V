# SCDG-T2V: Semantically Grounded Text-to-Video Pipeline

SCDG-T2V (Semantically Grounded Conceptual Dependency Graph for Text-to-Video) is a robust parsing and conditioning pipeline designed to improve semantic fidelity in text-to-video generation. It breaks down complex, multi-event narratives into Schank's 11 Conceptual Dependency (CD) primitives and structures them into detailed conditioning signals for cross-attention diffusion models.

## Overview

Modern text-to-video diffusion models sometimes struggle with complex multi-event prompts, confusing actor roles, locations, and sequences. SCDG-T2V solves this by explicitly parsing the semantic roles and converting them into strict conditioning signals.

The pipeline comprises several stages:
1. **Semantic Parsing** (`semantic_parser.py`): Rule-based Semantic Role Labeling (SRL) parsing strings into ARG0, ARG1, ARG2, motives, manners, etc. It classifies actions into the 11 CD Primitives (e.g., ATRANS, PTRANS, MTRANS).
2. **Conceptual Graph Construction** (`conceptual_graph.py`): Constructs a Conceptual Graph (CG) representation, typing nodes (Person, Object, Place, Action) and edges (Agent, Theme, Cause, etc.). Uses a built-in lightweight KG (Knowledge Base) for entity type inference and temporal properties linking.
3. **Conditioning Conversion** (`conditioning_converter.py`): Generates hierarchically structured prompts, predefined spatial layout bounds (bounding boxes) for entities based on their roles, and tf-idf + role one-hot encoded entity embeddings.
4. **Diffusion Model Adapter** (`diffusion_adapter.py`): Re-packages the layout masks, text prompts, and entity K/V embeddings into a conditioning bundle for deep learning frameworks like Stable Diffusion, CogVideoX, and Pyramidal Flow DiT.
5. **Real Video Generation & Testing** (`real_video_generation.py`): E2E wrapper around the ModelScope T2V pipeline to generate comparison pairs (Baseline vs SCDG). Features built-in captioning via BLIP-2 to structurally assess resulting Semantic Role Preservation Scores (SRPS).

## Components

- **`main.py`**: Orchestrates the entire Stage 1 → 3 pipeline. Run this to execute the full suite of multi-event, temporal chain, and CD primitive tests.
- **`semantic_parser.py`**: Deep semantic parser. Requires no heavy external ML models or GPU resources—uses pure regex and NLP heuristics.
- **`conceptual_graph.py`**: Responsible for node enrichment and graph generation for an event sequence, including SAME_ENTITY coreference linking.
- **`conditioning_converter.py`**: Calculates the layout boundaries and composes role-enriched text prompts. Evaluates SRPS comparing parsed original structures against synthesized video captions.
- **`diffusion_adapter.py`**: Interface bridging the output of SCDG-T2V into `numpy.ndarray` tensors suitable for model latents (spatial masks, unified Key/Value text embed modifiers).
- **`real_video_generation.py`**: Demonstrates the full cycle. Optionally downloads the ModelScope 1.7b Text-to-Video generator to generate `.mp4` video results, captions, and compares the differences (A/B testing).
- **`ab_test_video_generation.py` / `setup_ab_test.py`**: A/B test benchmarking definitions.
- **`visualizer.py`**: Tools for outputting debug diagrams of the conceptual chains visually (`.png`).

## Usage

### Run the Core Pipeline and Test Suite
Executes the extraction and visualization pipeline against 14 diverse multi-event test cases.
```bash
python main.py
```

### End-to-End Generation & A/B Testing
To run the full video generation pipeline and automatically score results using BLIP-2:
```bash
# Generate videos, caption them, and run A/B benchmark
python real_video_generation.py

# Skip generation—score using placeholder videos (fast testing, no GPU required)
python real_video_generation.py --placeholder
```

### Diffusion Model Adapter Integration
To integrate SCDG-T2V directly into a diffusion model (e.g., Stable Diffusion or CogVideoX):
```python
from main import SCDGPipeline
from diffusion_adapter import cogvideox_conditioning

pipeline = SCDGPipeline()
result = pipeline.run("John urgently gives Mary the book in the library.")
bundle = cogvideox_conditioning(result, latent_h=32, latent_w=56, model_dim=2048)

# Extract conditioning
masks = bundle.frames[0].spatial_masks
entity_kv = bundle.frames[0].entity_kv
prompt = bundle.frames[0].structured_prompt
```

## Requirements
The core pipeline (`main.py`) relies heavily on standard libraries and lightweight parsers. NetworkX and scikit-learn are used for the graph operations.
To run `real_video_generation.py`, you will need:
- `torch`, `torchvision`, `diffusers`, `transformers`, `accelerate`
- `imageio`, `imageio-ffmpeg`, `opencv-python`, `Pillow`

## Testing and SRPS
The system computes an **SRPS (Semantic Role Preservation Score)**. This metric ensures that the generated video faithfully retains the correct actor, object, motive, manner, and locations. A high SRPS indicates that complex instructions like "Alice runs to the store because she needs food" generate actions logically, reducing actor bleed or hallucination phenomena.
