# SCDG-T2V Pipeline — Complete Walkthrough

## Semantically-Conditioned Dependency Graph for Text-to-Video Generation

---

## Overview

Standard text-to-video (T2V) models accept a raw natural language prompt and pass it directly through a CLIP or T5 text encoder into a diffusion backbone. This works well for simple, visually descriptive prompts such as *"a sunset over the ocean"*, but fails systematically on **event-driven, role-rich sentences** such as:

> *"John urgently sends Mary the important document in the office because she needs it for the meeting."*

A plain text encoder treats this as a bag of tokens. It has no mechanism to preserve the distinction between the **actor** (John), the **recipient** (Mary), the **object** (document), the **location** (office), and the **motive** (she needs it for the meeting). The generated video typically captures the surface visual scene but loses the semantic structure — producing something like "two people in an office" rather than a directed transfer action with all its roles intact.

**SCDG-T2V** addresses this by inserting a structured semantic processing stage between the raw prompt and the diffusion model. The pipeline extracts, represents, and injects the full semantic structure of the input sentence as three separate conditioning signals, each targeting a different aspect of the generation process.

A second, deeper limitation of standard approaches is that they treat each verb as a single atomic event. CD theory, however, recognises that most surface verbs are **not atomic** — they are shorthand for a causal chain of primitive actions. "Throw" is not one action; it is a sequence: **MOVE** (arm) → **PROPEL** (apply force) → **PTRANS** (object travels). Each primitive in that chain has its own spatial layout, camera angle, and physical role. 

**SCDG-T2V** explicitly decomposes complex verbs into their constituent primitives, producing one conditioning frame per primitive rather than one per sentence. This allows the diffusion model to be guided through the *physical mechanics* of the event, ensuring that motion is visually consistent and semantically grounded.


---

## Architecture at a Glance

```
Raw English sentence
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│                    SCDG-T2V Framework                      │
│                                                            │
│   Stage 1 ──▶  semantic_parser.py                         │
│                Parse sentence into CD Frames               │
│                                                            │
│   Stage 2 ──▶  conceptual_graph.py                        │
│                Build typed conceptual graphs               │
│                                                            │
│   Stage 3 ──▶  conditioning_converter.py                  │
│                Generate three conditioning signals         │
│                                                            │
│   Stage 4 ──▶  diffusion_adapter.py                       │
│                Package signals as model-ready tensors      │
│                                                            │
└────────────────────────────────────────────────────────────┘
         │
         │  Signal 1: Structured prompt text
         │  Signal 2: Spatial layout masks  (N, H, W)
         │  Signal 3: Entity K/V embeddings (N, D_model)
         ▼
┌────────────────────────────────────────────────────────────┐
│           Diffusion Video Model  (external)                │
│     CogVideoX / LaVie / Zeroscope / AnimateDiff …         │
└────────────────────────────────────────────────────────────┘
         │
         ▼
   Generated Video
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│                     Evaluation                             │
│                                                            │
│   Automated ──▶  ab_test_video_generation.py              │
│                  SRPS, CLIP-proxy, enrichment metrics      │
│                                                            │
│   Human     ──▶  human_eval_scorer.py                     │
│                  Blind A/B win rates, Cohen/Fleiss kappa   │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## Running Example

All stages below are illustrated with the same input sentence so you can follow the data transformation end-to-end.

> **Input:** *"John gives Mary a book in the kitchen because she needs it for the exam."*

---

## Stage 1 — Semantic Parsing

**File:** `semantic_parser.py`  
**Class:** `SemanticParser`

### Purpose

Before any graph can be built or any conditioning signal generated, the pipeline must answer a fundamental question: **what is actually happening in this sentence?** Stage 1 performs deep semantic analysis to extract the primitive action type and all participant roles from natural language text — without relying on any external NLP model or internet connection.

### Problem it solves

A raw sentence like *"John gives Mary a book in the kitchen"* is, to a token-level text encoder, just a sequence of subword tokens. The encoder has no explicit representation of the fact that *John* is the initiating agent, *Mary* is the receiving party, and *book* is the transferred object. Downstream generation therefore cannot be selectively guided on any individual role. Stage 1 makes these roles explicit so that every subsequent stage can reason over them independently.

### What it does — step by step

**Step 1.1 — Sentence segmentation**

Multi-event text is first split on sentence-ending punctuation (`.`, `!`, `?`). Each resulting sentence is then further split on temporal and causal connectives:

```
Temporal:  then, after, later, next, meanwhile, subsequently …
Causal:    because, since, so that, in order to, therefore …
```

Each resulting fragment is treated as one independent event. This allows a paragraph like *"John gives Mary a book. Then she reads it quietly. Later David tells John the results."* to be processed as three separate events rather than one unstructured block of text.

**Step 1.2 — Main verb detection and CD Primitive mapping**

Every word in each sentence is checked against a lookup table of 130+ inflected verb forms. Each verb maps to one of Schank's (1975) **11 Conceptual Dependency Primitives** — a complete taxonomy of human physical and mental action:

| Primitive | Definition | Representative Verbs |
|---|---|---|
| **ATRANS** | Transfer of abstract relationship (ownership, possession) | give, send, sell, lend, deliver |
| **PTRANS** | Physical transfer or locomotion of a person or object | run, walk, carry, fly, arrive |
| **MTRANS** | Transfer of mental information between actors | tell, explain, warn, announce, teach |
| **MBUILD** | Mental construction or cognitive act | think, decide, believe, remember, plan |
| **PROPEL** | Application of physical force to an object | kick, push, throw, shoot, drag |
| **MOVE** | Movement of a body part by an actor | wave, nod, raise, point, gesture |
| **INGEST** | Taking a substance into the body | eat, drink, swallow, inhale, sip |
| **EXPEL** | Expelling a substance from the body | cry, exhale, cough, sneeze, spit |
| **GRASP** | Physical grasping or manipulation of an object | grab, hold, catch, grip, seize |
| **ATTEND** | Application of a sense organ to a stimulus | watch, listen, read, observe, smell |
| **SPEAK** | Production of vocal sound or utterance | whisper, shout, ask, sing, mumble |

For the running example, *"gives"* maps to **ATRANS**.

When multiple verbs are present, a priority order resolves ambiguity, favouring more semantically specific primitives (e.g., ATRANS before PTRANS).

**Step 1.3 — Semantic Role Labelling (SRL)**

Using the position of the detected verb as an anchor, six semantic roles are extracted from the sentence using regex-based pattern matching:

| Role | SRL Label | Extraction Strategy | Running Example |
|---|---|---|---|
| **actor** | ARG0 | Noun phrase immediately before the verb | John |
| **object** | ARG1 | Main object after any recipient | book |
| **recipient** | ARG2 | Named entity or "to/for X" directly after verb | Mary |
| **motive** | ARGM-CAU | Clause following *because, since, so that …* | she needs it for the exam |
| **location** | ARGM-LOC | Prepositional phrase *in/at/on/near …* | the kitchen |
| **manner** | ARGM-MNR | Adverbial modifier *quickly, quietly, urgently …* | — (none present) |

**Step 1.4 — Verb decomposition into a causal chain**

CD theory establishes that most surface verbs are **compound actions** — shorthand expressions for a sequence of primitive physical or mental acts that causally enable one another. The parser looks up each detected verb lemma in a `VERB_DECOMPOSITIONS` table and returns **one CDFrame per primitive** in the causal chain.

**Advanced Concept — Instrumental Decomposition**

In complex sentences like *"John hit Mary by throwing a stick at her"*, we see an **instrumental relationship**. The act of "hitting" is not just a force application; it is the *result* of a "throwing" action.

SCDG-T2V decomposes this into a deep mechanical chain:

| Word | CD Primitives | Visual Purpose |
|---|---|---|
| **Throwing** | `MOVE` → `PROPEL` → `PTRANS` | Shows John release the stick and the stick move through the air. |
| **Hit** | `PROPEL` → `MOVE` | Shows the stick make physical contact and Mary's reaction. |

The full causal chain becomes:
`[MOVE arm] → [PROPEL stick] → [PTRANS stick] → [PROPEL Mary]`

This ensures the generated video shows the entire physical process:
1. John's arm movements to initiate the throw.
2. The stick being propelled forward.
3. The stick travelling through space toward Mary.
4. The stick hitting Mary and the resulting force.

**Value Added:** Instead of the model "guessing" how a hit happens, it is given a physics-informed storyboard. This prevents common video artifacts where objects suddenly "teleport" or actions happen without visible cause.

**Verbs covered by the decomposition table:**

| Category | Verbs decomposed |
|---|---|
| Ballistic force | throw, kick, hit, strike, punch |
| Contact force | push, pull |
| Manipulation | grab, pick |
| Communication | tell, say, whisper, shout |
| Perception | see, watch, look, listen, hear |
| Transfer | give, send |
| Consumption | eat, drink |
| Locomotion | run, walk |
| Gesture | wave |

Simple verbs with no decomposition entry (think, decide, sit, smile, …) produce a single CDFrame as a single-primitive event.


**Step 1.5 — Confidence scoring**

A heuristic confidence score is assigned based on how many roles were successfully filled:

```
confidence = min(1.0,  0.4 + 0.15 × number_of_filled_roles)
```

All frames in a causal chain share the same confidence score, since they all derive from the same SRL extraction.

### Input

```
"John gives Mary a book in the kitchen because she needs it for the exam."
```

### Output

```python
TemporalChain(
    frames = [
        CDFrame(
            primitive  = "ATRANS",
            actor      = "John",
            object     = "book",
            recipient  = "Mary",
            motive     = "she needs it for the exam",
            location   = "the kitchen",
            manner     = "",
            confidence = 0.85,
            event_index = 0,
            raw_predicate = "gives"
        )
    ],
    connectives = [],
    entities = {
        "John": "Person",
        "Mary": "Person",
        "book": "Object",
        "the kitchen": "Place"
    }
)
```

### Value added

Stage 1 transforms an unstructured string into a **structured semantic record**. Every downstream stage depends on this record. Without it, the pipeline would have no way to distinguish the actor from the recipient, or to know that the motive clause should influence the video generation differently from the location. The entire approach rests on the quality of this parsing step.

---

## Stage 2 — Conceptual Graph Construction

**File:** `conceptual_graph.py`  
**Classes:** `ConceptualGraph`, `TemporalCGChain`

### Purpose

Stage 1 produces a flat record of roles. Stage 2 **structures those roles as an explicit graph** — giving each entity a typed node and expressing the relationships between entities as typed directed edges. This graph representation is what enables spatial layout inference, entity co-reference resolution across events, and principled knowledge enrichment.

### Problem it solves

A flat CDFrame like `{actor: "John", object: "book", recipient: "Mary"}` does not encode the *relational structure* between these entities. It does not say that John is the *initiating agent* of the action, that the action *transfers* something *to* Mary, or that the kitchen is the *setting* for this event. A graph makes all of these relationships explicit and traversable, enabling the conditioning converter in Stage 3 to derive spatial positions and generate enriched prompts by reading graph edges rather than by guessing from role names alone.

### What it does — step by step

**Step 2.1 — Create the central Action node**

Every graph starts with a central `Action` node representing the CD primitive itself:

```
Node: Action_0
Label: "ATRANS(gives)"
Type: Action
Properties: {camera: "medium_shot", lighting: "natural",
             motion: "object_exchange", duration: 3.0s}
```

The visual properties (camera angle, lighting style, motion type, typical duration) are looked up from a predefined table indexed by CD primitive. This means ATRANS scenes automatically get `medium_shot` + `natural` lighting, PROPEL scenes get `wide_shot` + `dynamic` lighting, and SPEAK scenes get `medium_close_up` + `soft` lighting — without any scene description in the original sentence.

**Step 2.2 — Add typed entity nodes and connect with role edges**

For each filled role in the CDFrame, a node is created and connected to the Action node with a semantically typed edge:

```
[John: Person]         ──Agent──▶    [ATRANS(gives): Action]
                                              │
                                         Theme▼
                                       [book: Object]
                                              │
                                       Recipient▼
                                        [Mary: Person]
                                              │
                                        Location▼
                                      [the kitchen: Place]
                                              │
                                ◀──Cause──
                          [she needs it: Concept/Motive]
```

Edge types used: `Agent`, `Theme`, `Recipient`, `Cause`, `Location`, `Manner`, `Direction`

**Step 2.3 — Knowledge base enrichment**

Each entity label is looked up in a built-in knowledge base of 70 common entities. When found, the node is enriched with a semantic type, category, and Wikidata-style KG identifier:

```
"John"    → {type: Person,  category: HumanMale,   kg_id: Q7560}
"Mary"    → {type: Person,  category: HumanFemale, kg_id: Q7440}
"book"    → {type: Object,  category: Artifact,    kg_id: Q571}
"kitchen" → {type: Place,   category: Room,        kg_id: Q43164}
```

For unknown entities, type is inferred heuristically: a capitalised single word is assumed to be a Person; a phrase beginning with *in/at/on* is assumed to be a Place; everything else defaults to Object.

**Step 2.4 — Assemble the `TemporalCGChain`**

For multi-event input, one `ConceptualGraph` is built per event. They are then merged into a unified graph with two additional edge types:

- **PRECEDES** — connects consecutive Action nodes to encode temporal ordering. The connective label (e.g., "then", "later") is stored as an edge attribute.
- **SAME_ENTITY** — connects nodes that have the same label and type across different events, encoding co-reference. If "Mary" appears in event 1 and event 2, those two nodes are linked, signalling to the conditioning stage that the same individual is present across both scenes.

### Input

```python
TemporalChain with CDFrame:
  primitive="ATRANS", actor="John", object="book",
  recipient="Mary", location="the kitchen", motive="she needs it for the exam"
```

### Output

```python
TemporalCGChain(
    cgs = [
        ConceptualGraph(
            nodes = {
                "Action_0":        {type: Action,  label: "ATRANS(gives)"},
                "Actor_abc123":    {type: Person,  label: "John",        kg_id: Q7560},
                "Object_def456":   {type: Object,  label: "book",        kg_id: Q571},
                "Recipient_ghi789":{type: Person,  label: "Mary",        kg_id: Q7440},
                "Location_jkl012": {type: Place,   label: "the kitchen", kg_id: Q43164},
                "Motive_mno345":   {type: Concept, label: "she needs it for the exam"}
            },
            edges = [
                (Actor → Action,    relation="Agent"),
                (Action → Object,   relation="Theme"),
                (Action → Recipient,relation="Recipient"),
                (Action → Location, relation="Location"),
                (Motive → Action,   relation="Cause")
            ]
        )
    ],
    unified_graph = <merged NetworkX DiGraph>,
    statistics = {
        total_nodes: 6, total_edges: 5,
        primitives_used: ["ATRANS"],
        avg_confidence: 0.85
    }
)
```

### Value added

The graph makes relationships **first-class objects** that can be reasoned over programmatically. Stage 3 reads graph edges — not role names — to decide where each entity should appear spatially in the scene. The `SAME_ENTITY` links enable the conditioning stage to know that "Mary" in scene 2 is the same person who received the book in scene 1, allowing temporally consistent layout across generated clips. The KG enrichment provides type information that would otherwise require a large language model to infer.

---

## Stage 3 — Conditioning Signal Generation

**File:** `conditioning_converter.py`  
**Class:** `ConditioningConverter`

### Purpose

Stage 3 is the **core contribution** of the SCDG-T2V framework. It reads the conceptual graph and produces the three distinct conditioning signals that will be injected into the diffusion model. Each signal targets a different weakness of standard T2V conditioning: Signal 1 addresses semantic impoverishment of the prompt, Signal 2 addresses the absence of spatial grounding, and Signal 3 addresses the loss of entity-role structure after text encoding.

### Problem it solves

A standard T2V pipeline passes the raw prompt through a text encoder (CLIP or T5) and uses the resulting embedding as the sole conditioning signal. This creates three compounding problems:

1. **Semantic impoverishment:** CLIP embeddings are trained on image-caption pairs that favour visual descriptions. Role-bearing verbs like "transfers" or "communicates" are weakly represented compared to visual nouns. The motive and manner roles are typically lost entirely.

2. **Spatial blindness:** Nothing in the standard conditioning tells the model that the actor should appear on the left and the recipient on the right, or that the location should fill the background. Spatial relationships are learned implicitly from training data and are therefore inconsistent at inference time.

3. **Entity-role conflation:** After text encoding, the model has no way to distinguish between the token embedding of "John" when he is an actor versus when he is a recipient. All entities are treated as interchangeable tokens in the same sequence.

Signals 1, 2, and 3 address these problems independently.

---

### Signal 1 — Structured Prompt (Text Conditioning)

**What it does:**

A template specific to the detected CD primitive is populated with the extracted roles:

```
ATRANS template:
  "{actor} transfers {object} to {recipient}{manner}{location}{motive}."

Filled:
  "John transfers book to Mary in the kitchen because she needs it for the exam."
```

Camera and lighting hints from the graph's visual properties are then appended as a style suffix:

```
"John transfers book to Mary in the kitchen because she needs it for the exam.
 [medium shot, natural lighting]"
```

This is `structured_prompt` — the primary text fed to the model's text encoder. A shorter `simplified_prompt` is also built as a clean natural-language fallback:

```
"John gives Mary book in the kitchen because she needs it for the exam."
```

Additionally, the `cfg_scale` (classifier-free guidance strength) is set per CD primitive, reflecting the degree of motion and semantic precision required:

| Primitive | cfg_scale | Reasoning |
|---|---|---|
| PROPEL | 9.0 | High-motion action scenes need strong guidance |
| PTRANS | 8.5 | Movement scenes need above-average guidance |
| MOVE | 8.0 | Body part motion needs moderate guidance |
| ATRANS | 7.5 | Standard interaction, standard guidance |
| MTRANS | 7.0 | Conversational scenes, relaxed guidance |
| MBUILD | 6.5 | Cognitive/static scenes, low guidance |

**Value added:** The model receives a semantically complete, role-explicit, style-annotated prompt rather than the raw user input. Roles that would have been lost in encoding (motive, manner) are promoted to prominent positions in the prompt. Camera and lighting hints steer the visual style without requiring the user to write them.

---

### Signal 2 — Spatial Layout Masks

**What it does:**

Each entity node in the graph is assigned a normalised bounding box `[x, y, w, h]` (values in 0–1 space, origin top-left) based on its semantic role:

| Role | x | y | w | h | Depth | Reasoning |
|---|---|---|---|---|---|---|
| Actor | 0.15 | 0.20 | 0.25 | 0.60 | foreground | Agent of action, primary subject, placed left |
| Recipient | 0.60 | 0.20 | 0.25 | 0.60 | foreground | Receiving party, placed right to establish directionality |
| Object | 0.37 | 0.45 | 0.26 | 0.35 | midground | Item being transferred, centred between actor and recipient |
| Location | 0.00 | 0.00 | 1.00 | 1.00 | background | Scene setting, fills entire frame behind actors |
| Motive | 0.80 | 0.05 | 0.18 | 0.15 | overlay | Contextual information, small inset top-right |

These bboxes are rasterised into binary float32 masks of shape `(N_entities, latent_H, latent_W)`, one channel per entity. The latent spatial resolution matches the target diffusion model (64×64 for SD/LaVie, 32×56 for CogVideoX).

```
spatial_masks shape:  (5, 64, 64)   ← 5 entities for this example
  channel 0: Location mask  → all ones (full background)
  channel 1: Object mask    → ones in centre region
  channel 2: Actor mask     → ones in left region
  channel 3: Recipient mask → ones in right region
  channel 4: Motive mask    → ones in top-right corner
```

**Value added:** The model receives explicit spatial guidance telling it *where* each semantic role should appear in the frame. Without this, the model has no way to know that the actor should be on the left and the recipient on the right for a transfer action — it must guess from training data statistics. These masks can be consumed by spatial attention mechanisms (e.g., GLIGEN-style cross-attention, Attend-and-Excite, or BoxDiff) in compatible backbones.

---

### Signal 3 — Entity Embedding Vectors

**What it does:**

For each entity (actor, object, recipient, motive, location, manner) that is present in the CDFrame, an 81-dimensional vector is constructed from three concatenated components:

```
[  char n-gram features (64 dims)  |  role one-hot (6 dims)  |  primitive one-hot (11 dims)  ]
```

- **Char n-gram features (64 dims):** Character bigrams and trigrams of the entity's text are hashed and accumulated into a 64-bin histogram, then L2-normalised. This captures lexical identity — "John" and "Mary" produce distinct vectors even though both are short proper nouns.

- **Role one-hot (6 dims):** A binary vector with a 1 in the position corresponding to the entity's role (actor=0, object=1, recipient=2, motive=3, location=4, manner=5). This encodes *what role this entity plays* in the current action, independently of its lexical content.

- **Primitive one-hot (11 dims):** A binary vector with a 1 in the position of the detected CD primitive. This encodes *what kind of action* the entity is participating in, so an "actor" in an ATRANS event and an "actor" in a PROPEL event produce distinguishably different embeddings.

The resulting matrix has shape `(N_entities, 81)` and is projected to `(N_entities, model_dim)` for injection into the model's cross-attention key/value sequence. In the current implementation the projection is a fixed random matrix; in production it should be a trained `nn.Linear(81, model_dim)`.

**Value added:** Entity embeddings carry structured semantic information — identity + role + action type — that is invisible to a standard text encoder. When prepended to the cross-attention context, they give the model's attention heads a structured, role-differentiated representation of each participant. This directly addresses the entity-role conflation problem described above.

---

### Also computed here: SRPS (Semantic Role Preservation Score)

After videos are generated and captioned, `compute_srps()` evaluates how well the generated caption preserves each semantic role from the original CDFrame. The caption is re-parsed into a CDFrame, each role slot is compared using cosine similarity on char n-gram vectors, and a weighted sum is computed:

| Role | Weight | Justification |
|---|---|---|
| actor | 35% | The agent of action is the most semantically critical role |
| object | 25% | The thing acted upon is the second most critical |
| recipient | 20% | The receiving party is essential for transfer and communication events |
| motive | 10% | Causality is important but often absent in short captions |
| location | 5% | Scene setting contributes to faithfulness but is a secondary role |
| manner | 5% | Adverbial modifiers are often lost but are the least critical |

```
SRPS = 0.35 × sim(actor) + 0.25 × sim(object) + 0.20 × sim(recipient)
     + 0.10 × sim(motive) + 0.05 × sim(location) + 0.05 × sim(manner)
```

This metric provides a quantitative measure of semantic role preservation that is directly tied to the theoretical foundations of the framework (CD theory).

### Input

```python
TemporalCGChain from Stage 2
```

### Output

```python
VideoScript(
    title = "John Gives Book",
    total_duration_s = 3.0,
    frames = [
        FrameConditioningSignal(
            primitive = "ATRANS",
            structured_prompt = "John transfers book to Mary in the kitchen
                                 because she needs it for the exam.
                                 [medium shot, natural lighting]",
            simplified_prompt = "John gives Mary book in the kitchen
                                 because she needs it for the exam.",
            layout = [
                LayoutSpec(entity="John",        role="Actor",     x=0.15, y=0.20, w=0.25, h=0.60),
                LayoutSpec(entity="Mary",        role="Recipient", x=0.60, y=0.20, w=0.25, h=0.60),
                LayoutSpec(entity="book",        role="Object",    x=0.37, y=0.45, w=0.26, h=0.35),
                LayoutSpec(entity="the kitchen", role="Location",  x=0.00, y=0.00, w=1.00, h=1.00),
            ],
            entity_embeddings = {
                "actor:John":       np.array([...], shape=(81,)),
                "object:book":      np.array([...], shape=(81,)),
                "recipient:Mary":   np.array([...], shape=(81,)),
                "location:the kitchen": np.array([...], shape=(81,)),
                "motive:she needs it for the exam": np.array([...], shape=(81,))
            },
            visual_properties = {camera: "medium_shot", lighting: "natural",
                                  motion_type: "object_exchange"},
            duration_s = 3.0,
            confidence = 0.85
        )
    ]
)
```

### Value added

Stage 3 is the stage that makes SCDG-T2V different from all standard T2V approaches. The three signals together provide the diffusion model with: (1) a semantically complete, role-explicit prompt it can encode meaningfully; (2) explicit spatial guidance for where each entity should appear; and (3) structured entity representations that preserve role identity through the encoding process. None of these are available to a model receiving only a raw text prompt.

---

## Case Study: Deep Atomic Decomposition & Instrumental Chains

To recap the first three stages, let's trace the complex instrumental sentence:
***"John hit Mary by throwing a stick at her."***

### Stage 1: Semantic Parsing (The Mechanics)
The `SemanticParser` detects the instrumental clause and merges two causal chains into a single **5-frame storyboard**:

| Frame | Word | Primitive | Description |
|---|---|---|---|
| **0** | throwing | **MOVE** | John initiates the throw (arm movement). |
| **1** | throwing | **PROPEL** | John applies force to the stick. |
| **2** | throwing | **PTRANS** | The stick travels through the air toward Mary. |
| **3** | hit | **MOVE** | John moves toward the impact point (contact prep). |
| **4** | hit | **PROPEL** | Final force application (collision with Mary). |

### Stage 2: Conceptual Graph (The Structure)
Each frame becomes a graph. The system preserves **Entity Identity** across all 5 frames:
- **John** (Person) is the `Agent` for all 5 actions.
- **Stick** (Object) is the `Theme` for Frames 0-2.
- **Mary** (Person) is the `Theme`/`Recipient` for Frames 3-4.
- **Causal Links**: `CAUSES` edges connect Frame 2 (travel) to Frame 3 (pre-contact), making the physics explicit.

### Stage 3: Conditioning Conversion (The Signals)
The graph is converted into visual instructions:
- **Structured Prompts**: 
    - *Frame 2*: `"John moves carrying a stick to Mary. [tracking shot, ambient lighting]"`
    - *Frame 4*: `"John applies force to Mary. [wide shot, dynamic lighting]"`
- **Spatial Layout**: 
    - **John** is anchored in the **Foreground** (left).
    - **Mary** is anchored in the **Foreground** (right).
    - **Stick** is tracked in the **Midground** (center).
- **Entity K/V**: Custom 81-dim vectors ensure the model's attention heads always associate "John" with the "Actor" role and "Mary" with the "Object" role.

**Result**: Before the first tensor even reaches the diffusion model, the pipeline has already "pre-visualized" the entire physical narrative of the throw and the hit.

---

---

## Stage 4 — Diffusion Adapter

**File:** `diffusion_adapter.py`  
**Class:** `DiffusionAdapter`

### Purpose

Stage 3 outputs Python objects with numpy arrays. Stage 4 **repackages these into the exact tensor format and parameter set expected by a diffusion video backbone**, making the framework model-agnostic. The same SCDG output can feed CogVideoX, LaVie, Zeroscope, AnimateDiff, or any other backbone without modifying any upstream stage.

### Problem it solves

Different diffusion models expect different tensor shapes, latent resolutions, and model dimensions. A CogVideoX backbone uses a 2048-dim Expert Transformer with a 32×56 latent space. LaVie uses a CLIP-768-dim UNet with a 64×64 latent. Without an adapter layer, each new model would require rewriting Stage 3. The adapter encapsulates all model-specific transformations in one place.

### What it does — step by step

**Step 4.1 — Text conditioning passthrough**

`structured_prompt` and `simplified_prompt` are passed through as strings. The `cfg_scale` set by Stage 3 is forwarded directly to the generation call.

**Step 4.2 — Mask rasterisation**

Normalised `[x, y, w, h]` bboxes from Stage 3 are converted to binary float32 masks at the target latent resolution. Entities are sorted by depth (background first, foreground last) so that the mask channels are in a consistent z-order:

```
(N_entities, latent_H, latent_W)  dtype=float32

For CogVideoX (32×56):   (5, 32, 56)
For SD / LaVie  (64×64): (5, 64, 64)
```

**Step 4.3 — Entity embedding projection**

81-dim entity embeddings from Stage 3 are projected to the model's cross-attention dimension via matrix multiplication:

```
(N, 81) × (81, model_dim) → (N, model_dim)
```

The projected vectors are then L2-normalised. The projection matrix is currently a fixed random matrix (seeded for reproducibility); in production it should be replaced with a trained `nn.Linear(81, model_dim)` layer.

**Step 4.4 — Frame count calculation**

```
num_frames = max(1, int(duration_s × fps))
```

Duration comes from the CD primitive's typical duration (PROPEL=2s, SPEAK=4s, PTRANS=5s). Default fps is 8. This ensures that action-heavy primitives (PROPEL, PTRANS) generate enough frames to show the motion while cognitive primitives (MBUILD) generate shorter clips.

**Step 4.5 — Noise schedule selection**

The lighting style from Stage 2's visual properties is mapped to a noise schedule hint:

```
natural / dynamic / focused → "linear"   (sharper transitions, more detail)
soft / warm / cosine        → "cosine"   (smoother transitions, softer scenes)
```

**Presets for common backbones:**

| Function | Model | model_dim | latent_H | latent_W |
|---|---|---|---|---|
| `cogvideox_conditioning()` | CogVideoX | 2048 | 32 | 56 |
| `stable_diffusion_conditioning()` | SD / LaVie | 768 | 64 | 64 |
| `lavie_conditioning()` | LaVie | 768 | 64 | 64 |
| `pyramidal_flow_conditioning()` | Pyramidal Flow | 1152 | 64 | 64 |

### Input

```python
Dict returned by SCDGPipeline.run(text)  ← includes all Stage 1–3 outputs
```

### Output

```python
VideoConditioningBundle(
    title            = "John Gives Book",
    total_duration_s = 3.0,
    total_frames     = 24,   # 3.0s × 8fps
    num_events       = 1,
    frames = [
        FrameConditioningBundle(
            structured_prompt = "John transfers book to Mary ... [medium shot, natural lighting]",
            simplified_prompt = "John gives Mary book in the kitchen ...",
            cfg_scale         = 7.5,
            spatial_masks     = np.array(shape=(5, 64, 64), dtype=float32),
            mask_labels       = ["Location", "Object", "Actor", "Recipient", "Motive"],
            entity_kv         = np.array(shape=(5, 768),   dtype=float32),
            entity_labels     = ["location:the kitchen", "object:book",
                                  "actor:John", "recipient:Mary",
                                  "motive:she needs it for the exam"],
            duration_s        = 3.0,
            num_frames        = 24,
            camera_hint       = "medium_shot",
            lighting_hint     = "natural",
            noise_schedule    = "linear"
        )
    ]
)
```

**PyTorch conversion:**

```python
masks_t = adapter.to_torch(adapter.add_batch_dim(frame.spatial_masks))
# → torch.Tensor  shape (1, 5, 64, 64)

kv_t = adapter.to_torch(adapter.add_batch_dim(frame.entity_kv))
# → torch.Tensor  shape (1, 5, 768)
```

### Value added

The adapter makes the entire framework **plug-and-play** with any diffusion backbone. Changing from LaVie to CogVideoX requires only swapping the preset function — no changes to Stages 1, 2, or 3. It also enforces a clean boundary between the semantic processing pipeline (Stages 1–3) and the model-specific integration (Stage 4), which is important for reproducibility and for ablation studies where only the model is swapped.

---

## Stage 5 — Model Integration

**File:** `torch_integration_example.py`

### Purpose

This file provides a **reference integration pattern** showing exactly how the three conditioning signals are consumed by a HuggingFace-compatible diffusion backbone. It is not a runnable script out of the box — it requires an actual T2V model to be loaded — but it documents the contract between the SCDG-T2V framework and the generation model.

### What it does

```python
# ── Load SCDG pipeline and run Stages 1–4 ──────────────────────────
from main import SCDGPipeline
from diffusion_adapter import DiffusionAdapter

pipeline = SCDGPipeline()
result   = pipeline.run("John gives Mary a book in the kitchen.")
adapter  = DiffusionAdapter(latent_h=64, latent_w=64, model_dim=768)
bundle   = adapter.prepare(result)
frame    = bundle.frames[0]

# ── Signal 1: Structured prompt → CLIP text encoder ────────────────
from transformers import CLIPTokenizer, CLIPTextModel
tokenizer    = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")

tokens   = tokenizer(frame.structured_prompt, return_tensors="pt", truncation=True)
text_emb = text_encoder(**tokens).last_hidden_state     # (1, 77, 768)

# ── Signal 3: Entity K/V → prepend to cross-attention context ──────
kv_t           = adapter.to_torch(adapter.add_batch_dim(frame.entity_kv))   # (1, N, 768)
augmented_ctx  = torch.cat([kv_t, text_emb], dim=1)                         # (1, 77+N, 768)

# ── Signal 2: Spatial masks → passed to spatial attention ──────────
masks_t = adapter.to_torch(adapter.add_batch_dim(frame.spatial_masks))      # (1, N, 64, 64)

# ── Generate video ──────────────────────────────────────────────────
latents = model.generate(
    encoder_hidden_states = augmented_ctx,   # Signal 1 + 3 combined
    spatial_masks         = masks_t,          # Signal 2
    guidance_scale        = frame.cfg_scale,  # Per-primitive CFG
    num_frames            = frame.num_frames, # Primitive-appropriate length
)
```

The key architectural choice visible here is that Signal 3 (entity K/V) is **prepended** to the text token sequence before passing to cross-attention. This means the model's attention heads can attend to explicit structured entity representations alongside the text tokens, without requiring any modification to the attention architecture.

### Value added

The integration example establishes a clear **framework-to-model interface contract**. Any researcher who wants to test SCDG-T2V on a new backbone can follow this pattern exactly, substituting their model's generation call. The three signals map directly to the three conditioning hooks available in most modern diffusion architectures: text conditioning, spatial attention, and K/V injection.

---

## Visualisation — `visualizer.py`

### Purpose

Provides publication-quality diagrams of the pipeline internals for thesis figures, conference posters, and debugging.

### What it produces

| Output file | Contents | When to use |
|---|---|---|
| `*_full.png` | Three-panel figure per event: CG diagram + bbox layout preview + conditioning info panel | Thesis methodology figure showing the full pipeline |
| `*_unified.png` | All events merged into one graph with PRECEDES and SAME_ENTITY edges highlighted | Illustrating temporal and co-reference structure for multi-event prompts |
| `srps_scores.png` | Grouped bar chart of SRPS per role (left) and overall SRPS gauge per event (right) | Results section showing per-role semantic preservation |

All figures use a dark background with colour-coded node types (blue=Person, green=Object, orange=Place, red=Action) and colour-coded edge types (dark=Agent, green=Theme, blue=Recipient, pink=Cause, orange=Location).

---

## Evaluation — Two Complementary Methods

### Why two methods are needed

The two evaluations measure different things and answer different questions:

| Question | Method |
|---|---|
| Are the conditioning signals structurally richer? | Automated SRPS |
| Do humans prefer the SCDG-generated videos? | Human preference evaluation |

SRPS can be computed without a real GPU and without generating any video — it measures the quality of the conditioning signals themselves. Human evaluation requires real generated videos but is the only method that directly validates the claim that SCDG-T2V produces better videos as perceived by people.

---

### Method A — Automated SRPS Evaluation

**File:** `ab_test_video_generation.py`

#### Purpose

Quantitatively compare the conditioning signal quality and, when real captions are available, the semantic role preservation of generated videos — without any human involvement.

#### What it measures

| Metric | Definition |
|---|---|
| **SRPS** | Weighted cosine similarity between original CDFrame roles and roles re-parsed from a generated caption |
| **ΔSRPS** | SRPS(SCDG) − SRPS(Baseline). Positive = SCDG preserves more roles |
| **CLIP-SIM proxy** | Char n-gram cosine similarity between original prompt and generated caption (proxy for CLIP embedding similarity) |
| **Prompt enrichment** | `len(structured_prompt) / len(raw_prompt)`. How much richer the SCDG prompt is |
| **Role completeness** | Fraction of the 6 role slots that are filled (0–1) |
| **Spatial specificity** | Variance in entity mask coverages. Higher variance = more specific spatial layout |
| **CFG delta** | Difference in guidance scale between baseline (fixed 7.5) and SCDG (per-primitive) |

#### Two operating modes

**Simulated mode** (no GPU required):

```
py ab_test_video_generation.py
```

Uses the hardcoded baseline/SCDG captions from `TEST_SUITE`. Measures conditioning signal quality only.

**Real mode** (after actual video generation):

```
py ab_test_video_generation.py --mode real \
    --baseline-captions baseline_caps.txt \
    --scdg-captions scdg_caps.txt
```

Reads captions produced by a video captioner (e.g., BLIP-2) run on the middle frame of each generated video. Measures actual semantic role preservation in the generated output.

---

### Method B — Human Preference Evaluation

**Files:** `setup_ab_test.py`, `human_eval_scorer.py`

#### Purpose

Directly measure whether human evaluators — who do not know which video used SCDG conditioning — prefer the SCDG-generated videos over the baseline, across five semantic and visual dimensions.

#### Why blind evaluation is essential

If evaluators know which video used the proposed method, confirmation bias will inflate the SCDG win rate. The evaluation is therefore designed as a **blind A/B test**: each evaluator sees two videos labelled only "Video A" and "Video B", with the assignment of which video is which randomised per prompt and recorded in a hidden column that only the scorer script reads.

#### Workflow

```
Step 1:  py setup_ab_test.py
         → creates human_eval_template.csv (12 rows, blinded)

Step 2:  Generate 24 videos
         output/videos/T01_baseline.mp4, T01_scdg.mp4 … T12_scdg.mp4

Step 3:  Distribute human_eval_template.csv to evaluators.
         Each evaluator fills in five columns per row:
           actor_pref    →  A | Tie | B
           object_pref   →  A | Tie | B
           location_pref →  A | Tie | B
           overall_pref  →  A | Tie | B
           quality_pref  →  A | Tie | B
         Saves as human_eval_<name>.csv

Step 4:  py human_eval_scorer.py human_eval_alice.csv human_eval_bob.csv
         → computes win rates per role per annotator
         → computes average win rate across all annotators
         → computes Cohen's kappa (2 annotators) or Fleiss' kappa (3+)
         → saves output/human_eval_results.json
```

#### What it measures

| Metric | Definition |
|---|---|
| **SCDG win rate** | % of (prompt, role) pairs where SCDG was preferred |
| **Tie rate** | % of (prompt, role) pairs where neither was preferred |
| **Weighted semantic win rate** | Win rate weighted by role importance (mirrors SRPS weights) |
| **Inter-annotator kappa** | Agreement between evaluators. κ > 0.6 = substantial, κ > 0.8 = near-perfect |

---

### Combined Final Report

After both evaluations are complete, a single unified report merges the automated metrics and the human preference results:

```
py ab_test_video_generation.py --mode real \
   --baseline-captions baseline_caps.txt \
   --scdg-captions scdg_caps.txt \
   --human-eval output/human_eval_results.json \
   --export output/full_results.json
```

The printed report shows the SRPS table followed immediately by the human preference win rate table and inter-annotator kappa. The exported JSON contains both evaluations in a single file suitable for importing into statistical analysis tools.

---

## End-to-End Summary

| Stage | File | Input | Output | Value Added |
|---|---|---|---|---|
| 1 | `semantic_parser.py` | Raw English text | CDFrames — 6 semantic roles + CD primitive | Makes roles explicit; removes ambiguity in who does what to whom |
| 2 | `conceptual_graph.py` | CDFrames | Typed directed graphs; temporal + co-reference links | Makes relationships traversable; enables spatial inference and entity tracking |
| 3 | `conditioning_converter.py` | Graphs | Structured prompt + spatial masks + entity embeddings | Three targeted signals that address the three weaknesses of standard T2V conditioning |
| 4 | `diffusion_adapter.py` | VideoScript | Model-ready numpy tensors; per-model presets | Model-agnostic packaging; enables plug-and-play backbone swapping |
| 5 | `torch_integration_example.py` | Tensors | Fed into real T2V model | Documents the framework-to-model interface contract |
| — | `visualizer.py` | Graphs + script | PNG diagrams | Thesis figures; pipeline debugging |
| — | `main.py` | Text | Runs full Stage 1–3 pipeline; JSON report | End-to-end orchestration; 14-case test suite covering all 11 primitives |
| — | `setup_ab_test.py` | — | Caption placeholder files + blind human eval CSV | Scaffolding for both evaluation methods |
| Eval A | `ab_test_video_generation.py` | Captions | SRPS, CLIP-proxy, enrichment metrics | Automated quantitative evaluation; no GPU needed in simulated mode |
| Eval B | `human_eval_scorer.py` | Filled evaluator CSVs | Win rates, inter-annotator kappa | Human validation of perceptual quality; blind to eliminate evaluator bias |

---

*The pipeline is designed so that Stages 1–4 are self-contained and model-agnostic. The only integration work required to run a real end-to-end experiment is filling in the `model.generate()` call in `torch_integration_example.py` with your chosen diffusion backbone.*
