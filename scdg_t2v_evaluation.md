# SCDG-T2V Codebase Evaluation & Professional Rebuild Plan

## Your Vision (as I understand it)

You want to build a system that acts like **a professional film screenwriter + director** between the user's text and a Text-to-Video model. Instead of feeding a raw sentence to a T2V model and hoping it figures out the action, you want to:

1. **Deeply understand every action** — who does what, to whom, with what instrument, why, how
2. **Build a rich cinematic scenario script** — like a real film production script with shot types, timing, spatial blocking, character motivations
3. **Push this detailed script** to T2V models in the most effective way possible — so the generated videos show **realistic, innovative, physically accurate** actions

This is a genuinely important research direction. Current T2V models struggle badly with multi-actor interactions, causal sequences, and role-preserving actions. Your approach of injecting structured semantic conditioning is sound in principle.

---

## Current Codebase: Honest Evaluation

### What's Working Well ✅

| Strength | Where | Why it matters |
|----------|-------|----------------|
| **CD theory foundation** | `semantic_parser.py` | Schank's 11 primitives provide a principled, complete action taxonomy — not an ad-hoc verb list |
| **Verb decomposition table** | `semantic_parser.py` L269-503 | Breaking "throw" into MOVE→PROPEL→PTRANS is the core insight — this is what makes your approach different from generic prompt engineering |
| **Three-signal architecture** | `diffusion_adapter.py` | Text + spatial masks + entity K/V embeddings is the right decomposition for cross-attention-based diffusion models |
| **Model-agnostic adapter** | `diffusion_adapter.py` | Presets for CogVideoX, LaVie, SD — clean separation of concerns |
| **Thorough documentation** | `PIPELINE_WALKTHROUGH.md` | 47KB walkthrough is publication-quality; clearly explains every decision |
| **Modular pipeline** | `main.py` | Clean stage separation — each stage has a well-defined input/output contract |

### Critical Weaknesses 🔴

#### 1. The Semantic Parser is Fundamentally Brittle (`semantic_parser.py`)

**The biggest problem in the entire codebase.**

The parser relies on:
- **Hard-coded verb lists** (L22-210): ~130 verbs. English has ~25,000+ common verbs. Any sentence with an unlisted verb produces `UNKNOWN`.
- **Regex-based SRL** (L991-1077): Pattern matching for `[ARG0] VERB [ARG2] ARG1`. This breaks on:
  - Passive voice: *"The book was given to Mary by John"* → fails to find actor
  - Relative clauses: *"The man who runs the company gives..."* → wrong verb detected
  - Embedded clauses: *"John wants Mary to give Bob the book"* → only sees "wants" or "give", not the nesting
  - Pronoun resolution: *"He gives it to her"* → no entity identity
- **Naive lemmatizer** (L587-620): Rule-based suffix stripping. *"ran" → "ran"* (misses), *"brought" → "brought"* (misses). Irregular verbs are handled by a manual alias table of ~50 entries.
- **Hard-coded person names** (L576-582): Only 37 names. Any other name is classified as an Object.

**Impact**: For your vision of "handling action meaning with more detail", this parser is the weakest link. It will silently produce wrong frames for any non-trivial sentence.

#### 2. Entity Embeddings are Not Real Embeddings (`conditioning_converter.py` L308-366)

```python
# Current approach: char n-gram hashing
def _char_ngram_vector(self, text, dim=64):
    for n in [2, 3]:
        gram = text[i : i + n]
        idx = abs(hash(gram)) % dim  # ← hash collision city
```

This produces a 64-dim vector from character bigrams/trigrams. **"John" and "Joan" will have nearly identical embeddings.** This is not semantic — it's a spelling-similarity proxy. When you compute SRPS using `_text_similarity()`, you're measuring spelling overlap, not meaning preservation.

**Impact**: Signal 3 (entity K/V injection) is the weakest of your three signals. It doesn't carry real semantic information about what "John" looks like, how he moves, or what his relationship to "Mary" is.

#### 3. LLM Parser is Disconnected (`llm_parser.py`)

The LLM parser calls Ollama and asks for JSON output, but:
- **No structured output validation** — if the LLM returns malformed JSON, it silently returns an empty `TemporalChain`
- **`scene_prompt` is stored in `raw_predicate`** (L102) — a field meant for the surface verb, not a 120-word cinematic description
- **No verb decomposition** — the LLM returns one frame per event, losing the MOVE→PROPEL→PTRANS causal chain that is your core contribution
- **The system prompt asks for "creative hallucination"** (L29) — but hallucinated locations/appearances are never validated against the original text

**Impact**: When `use_llm=True` (which is the default in `run_all_tests()`), you lose verb decomposition — the most valuable feature of your pipeline.

#### 4. Layout is Static Templates, Not Scene-Aware (`conditioning_converter.py` L32-39)

```python
ROLE_LAYOUT_TEMPLATES = {
    "Actor":     {"x": 0.15, "y": 0.20, "w": 0.25, "h": 0.60},
    "Recipient": {"x": 0.60, "y": 0.20, "w": 0.25, "h": 0.60},
    ...
}
```

Every ATRANS scene puts the Actor at (0.15, 0.20) and the Recipient at (0.60, 0.20), regardless of whether the action is a face-to-face handoff or a long-distance send. There's no adaptation for:
- Number of actors (3+ people all overlap)
- Action type within the same primitive (kicking vs. throwing both use the same PROPEL layout)
- Scene context (indoor cramped space vs. outdoor open field)

#### 5. No Actual Video Generation

The `diffusion_adapter.py` produces numpy arrays but **never actually generates video**. The `real_video_generation.py` and `ab_test_video_generation.py` exist but the pipeline has never been end-to-end tested with a real T2V model. This means you can't validate whether your conditioning signals actually improve video quality.

#### 6. SRPS Evaluation is Circular

SRPS re-parses the generated caption using the *same brittle parser* that may have missed roles in the first place. If the parser can't extract "motive" from either the original or the caption, it scores 1.0 (both empty = preserved). This inflates SRPS scores artificially.

---

## Professional Rebuild Plan

### Architecture: What Should Change

```
┌──────────────────────────────────────────────────────┐
│                  SCDG-T2V v2.0                       │
│                                                      │
│  ┌─────────────────────────────────────────────────┐ │
│  │ Stage 1: Deep Semantic Understanding            │ │
│  │   ├─ spaCy/Stanza NLP backbone (dep parse, NER)│ │
│  │   ├─ LLM Scene Enrichment (cinematic details)  │ │
│  │   ├─ CD Primitive Mapping (verb decomposition)  │ │
│  │   └─ Coreference Resolution (neuralcoref/LLM)  │ │
│  └─────────────────────────────────────────────────┘ │
│                         │                            │
│  ┌─────────────────────────────────────────────────┐ │
│  │ Stage 2: Scene Graph Construction               │ │
│  │   ├─ Typed CG (unchanged — this is solid)      │ │
│  │   ├─ Temporal chaining (PRECEDES/CAUSES)        │ │
│  │   └─ Entity consistency tracking                │ │
│  └─────────────────────────────────────────────────┘ │
│                         │                            │
│  ┌─────────────────────────────────────────────────┐ │
│  │ Stage 3: Cinematic Script Generation            │ │
│  │   ├─ LLM Screenwriter (rich scene descriptions)│ │
│  │   ├─ Dynamic Layout Engine (physics-aware bbox) │ │
│  │   ├─ Real Embeddings (CLIP/SentenceTransformer) │ │
│  │   └─ SRPS with real semantic similarity         │ │
│  └─────────────────────────────────────────────────┘ │
│                         │                            │
│  ┌─────────────────────────────────────────────────┐ │
│  │ Stage 4: Diffusion Adapter (mostly unchanged)   │ │
│  │   ├─ Text conditioning                          │ │
│  │   ├─ Spatial masks                              │ │
│  │   └─ Entity K/V injection                       │ │
│  └─────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

---

### Priority 1: Replace the Rule-Based Parser Core (HIGH IMPACT)

**Current**: 1187 lines of regex-based SRL that breaks on non-trivial sentences.

**Proposed**: Use **spaCy** (or **Stanza**) for the linguistic backbone, keep CD mapping as your layer on top.

```python
# New approach: spaCy handles the hard NLP, you handle the CD theory
import spacy

class SemanticParserV2:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_trf")  # transformer-based
        # Your CD primitive mapping stays — this is your contribution
        self.cd_mapper = CDPrimitiveMapper()
        self.decomposer = VerbDecomposer()  # your VERB_DECOMPOSITIONS table
    
    def parse(self, text: str) -> TemporalChain:
        doc = self.nlp(text)
        frames = []
        for sent in doc.sents:
            # spaCy gives you: dependency parse, NER, lemmatization, POS tags
            for token in sent:
                if token.pos_ == "VERB" and token.dep_ in ("ROOT", "conj"):
                    srl = self._extract_srl_from_deps(token)
                    primitive = self.cd_mapper.map(token.lemma_)
                    chain = self.decomposer.decompose(token.lemma_, srl)
                    frames.extend(chain)
        return TemporalChain(frames=frames, ...)
    
    def _extract_srl_from_deps(self, verb_token):
        """Use dependency parse tree — not regex — for role extraction."""
        srl = SRLFrame(predicate=verb_token.text, predicate_lemma=verb_token.lemma_)
        for child in verb_token.children:
            if child.dep_ == "nsubj":
                srl.arg0 = child.text  # Actor
            elif child.dep_ in ("dobj", "nsubjpass"):
                srl.arg1 = child.text  # Object
            elif child.dep_ == "dative" or child.dep_ == "iobj":
                srl.arg2 = child.text  # Recipient
            elif child.dep_ == "advcl" and any(c.text == "because" for c in child.children):
                srl.argm_cau = child.text  # Motive
            elif child.dep_ == "prep" and child.text in ("in", "at", "on"):
                srl.argm_loc = " ".join(c.text for c in child.subtree)
            elif child.dep_ == "advmod":
                srl.argm_mnr = child.text  # Manner
        return srl
```

**Why this matters for your vision**: spaCy's dependency parser handles passive voice, relative clauses, coordination, pronoun resolution — all the cases your regex parser breaks on. Your CD primitive mapping and verb decomposition table *stay exactly the same* — they're your original contribution. You're just replacing the fragile linguistic backbone with a robust one.

**Effort**: ~2-3 days. You keep 100% of your CD theory code.

---

### Priority 2: LLM as Cinematic Screenwriter (HIGH IMPACT)

**Current**: `llm_parser.py` tries to do everything — parsing + scene description — and does neither well.

**Proposed**: Split LLM into two distinct roles:

**Role A: Scene Enrichment** (runs *after* spaCy parsing, not instead of it)

```python
class CinematicEnricher:
    """Takes a parsed CDFrame and generates a rich cinematic description."""
    
    SYSTEM_PROMPT = """You are a professional film screenwriter.
    
    Given a structured action description, write a detailed cinematic scene script.
    Include:
    - Physical environment details (lighting, textures, atmosphere)
    - Character body language and micro-expressions
    - Camera movement and framing
    - Sound design cues
    - Transition hints to next scene
    
    Keep the EXACT semantic roles — do NOT change who does what to whom.
    Your job is to ADD visual richness, not change the meaning.
    
    Output JSON:
    {
        "scene_description": "120-word cinematic description",
        "camera": {"type": "tracking_shot", "movement": "dolly_in", "angle": "low"},
        "lighting": {"key": "warm_golden", "fill": "soft_ambient", "back": "rim_light"},
        "sound_cues": ["footsteps on marble", "paper rustling"],
        "character_details": {
            "John": {"expression": "determined", "posture": "leaning forward"},
            "Mary": {"expression": "expectant", "posture": "arms extended"}
        }
    }"""
```

**Role B: Scene Prompt Generation** (runs in conditioning_converter)

```python
class PromptComposer:
    """Composes the final structured prompt from CG + cinematic enrichment."""
    
    def compose(self, cg: ConceptualGraph, enrichment: dict) -> str:
        # Merge structured semantic roles with cinematic details
        # Result: "John, determined and leaning forward, extends a worn leather-bound book
        #          toward Mary in a sunlit kitchen. Warm golden light spills through
        #          a window, catching dust motes. Medium tracking shot, dolly in."
        ...
```

**Why this matters**: Your current LLM parser loses verb decomposition because the LLM returns one event per sentence. By using the LLM *after* parsing, you keep the MOVE→PROPEL→PTRANS chain AND get cinematic richness. The LLM adds the "screenwriter detail" you want — appearance, emotion, camera — without destroying the semantic structure you extracted.

---

### Priority 3: Real Semantic Embeddings (MEDIUM IMPACT)

**Current**: Char n-gram hashing (64-dim). "John" ≈ "Joan". No semantic content.

**Proposed**: Use a sentence-transformer or CLIP text encoder for entity embeddings.

```python
from sentence_transformers import SentenceTransformer

class EntityEmbedder:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')  # 384-dim
    
    def embed_entity(self, entity: str, role: str, context: str) -> np.ndarray:
        # Contextualized embedding: "John as the actor who gives a book"
        prompt = f"{entity} as the {role} in: {context}"
        return self.model.encode(prompt)
```

**Why**: Real embeddings mean Signal 3 actually carries semantic information. "John" and "Mary" will have different embeddings not because they're spelled differently, but because they represent different people. This directly improves the cross-attention conditioning.

For SRPS, replace char-ngram similarity with:
```python
from sentence_transformers import util
similarity = util.cos_sim(embed(original_role), embed(generated_role))
```

---

### Priority 4: Dynamic Layout Engine (MEDIUM IMPACT)

**Current**: Static templates. Every Actor is at (0.15, 0.20).

**Proposed**: Layout based on action physics + number of entities.

```python
class DynamicLayoutEngine:
    def compute_layout(self, frame: CDFrame, cg: ConceptualGraph) -> List[LayoutSpec]:
        n_actors = sum(1 for n in cg.graph.nodes if cg.graph.nodes[n].get("node_type") == "Person")
        
        if frame.primitive == "PTRANS":
            # Movement: actor on one side, destination on other, trajectory arrow
            return self._locomotion_layout(frame, n_actors)
        elif frame.primitive in ("PROPEL", "ATRANS"):
            # Force/transfer: actor → object → recipient (left to right flow)
            return self._transfer_layout(frame, n_actors)
        elif frame.primitive in ("SPEAK", "MTRANS"):
            # Communication: face-to-face framing
            return self._dialogue_layout(frame, n_actors)
        ...
    
    def _transfer_layout(self, frame, n_actors):
        if n_actors == 2:
            # Classic two-shot: actor left, recipient right, object between
            return [
                LayoutSpec("Actor", x=0.10, y=0.15, w=0.30, h=0.70),
                LayoutSpec("Object", x=0.35, y=0.40, w=0.20, h=0.30),
                LayoutSpec("Recipient", x=0.60, y=0.15, w=0.30, h=0.70),
            ]
        elif n_actors == 3:
            # Triangle composition
            ...
```

---

### Priority 5: End-to-End Video Generation (HIGH IMPACT for validation)

**Why this is essential**: You can't know if your conditioning signals work until you see actual video. I recommend starting with **CogVideoX-2B** (open-source, runs on a single GPU):

```python
from diffusers import CogVideoXPipeline
import torch

class SCDGVideoGenerator:
    def __init__(self):
        self.pipe = CogVideoXPipeline.from_pretrained(
            "THUDM/CogVideoX-2b", torch_dtype=torch.float16
        ).to("cuda")
    
    def generate(self, bundle: VideoConditioningBundle) -> str:
        for frame in bundle.frames:
            # Use structured_prompt as the main conditioning
            video = self.pipe(
                prompt=frame.structured_prompt,
                guidance_scale=frame.cfg_scale,
                num_frames=frame.num_frames,
            )
            # TODO: inject spatial masks + entity K/V via custom attention
            ...
```

Even without injecting the spatial masks and entity K/V (which requires model modification), using the `structured_prompt` alone will already show improvement over raw prompts — and you'll have real videos to evaluate.

---

## Recommended Implementation Order

| Phase | What | Effort | Impact |
|-------|------|--------|--------|
| **Phase 1** | Replace regex SRL with spaCy dependency parsing | 2-3 days | 🔴 Critical — fixes the biggest weakness |
| **Phase 2** | Split LLM role: enricher (after parsing) not replacer | 1-2 days | 🔴 Critical — unlocks your screenwriter vision |
| **Phase 3** | Real embeddings (SentenceTransformer) for entities + SRPS | 1 day | 🟡 Medium — makes Signal 3 meaningful |
| **Phase 4** | Dynamic layout engine | 2 days | 🟡 Medium — makes Signal 2 action-aware |
| **Phase 5** | End-to-end video gen with CogVideoX-2B | 3-4 days | 🔴 Critical — validates the whole approach |
| **Phase 6** | Custom cross-attention injection (spatial masks + entity K/V) | 5-7 days | 🟢 Advanced — the full research contribution |

---

## Summary

Your core idea — using CD theory to decompose actions into physically meaningful sub-events and conditioning T2V models with structured semantic signals — is **genuinely novel and publishable**. The verb decomposition table and three-signal architecture are strong contributions.

The main things holding the project back are:
1. **The regex parser** — replace the linguistic backbone with spaCy, keep your CD theory on top
2. **LLM misuse** — use it as a screenwriter *after* parsing, not as a replacement for parsing
3. **Fake embeddings** — use real sentence-transformers instead of char n-grams
4. **No actual video** — you need end-to-end validation to prove the approach works

Fix these four things and you have a publishable, professional system.
