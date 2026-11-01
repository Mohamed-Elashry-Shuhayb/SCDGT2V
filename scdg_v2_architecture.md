# SCDG-T2V v2.0 — Professional Architecture & Data Flow

## High-Level Pipeline

```mermaid
flowchart TD
    subgraph INPUT
        A["📝 Raw Text<br/>'John hit Mary by throwing a stick at her'"]
    end

    subgraph STAGE1["Stage 1: Deep Semantic Understanding"]
        B1["🔬 spaCy NLP Engine<br/>Dependency Parse + NER + Lemma"]
        B2["🎯 CD Primitive Mapper<br/>verb lemma → CD primitive"]
        B3["⛓️ Verb Decomposer<br/>throw → MOVE·PROPEL·PTRANS"]
        B4["🔗 Coreference Resolver<br/>'her' → Mary"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph STAGE2["Stage 2: Scene Graph Construction"]
        C1["📊 Typed CG Builder<br/>Nodes + Edges + KG enrichment"]
        C2["⏱️ Temporal Chainer<br/>CAUSES / PRECEDES edges"]
        C3["👥 Entity Tracker<br/>SAME_ENTITY cross-frame"]
        C1 --> C2 --> C3
    end

    subgraph STAGE3["Stage 3: Cinematic Script Generation"]
        D1["🎬 LLM Screenwriter<br/>Rich cinematic scene descriptions"]
        D2["📐 Dynamic Layout Engine<br/>Physics-aware bbox placement"]
        D3["🧠 Real Embeddings<br/>SentenceTransformer 384-dim"]
        D4["📝 Prompt Composer<br/>Merge structure + cinema"]
        D1 --> D4
        D2 --> D4
        D3 --> D4
    end

    subgraph STAGE4["Stage 4: Diffusion Adapter"]
        E1["Signal 1: Structured Prompt"]
        E2["Signal 2: Spatial Masks (N,H,W)"]
        E3["Signal 3: Entity K/V (N,D)"]
    end

    subgraph STAGE5["Stage 5: Video Generation"]
        F1["🎥 CogVideoX-2B / LaVie<br/>Cross-attention injection"]
    end

    subgraph OUTPUT
        G["🎬 Generated Video<br/>Physically accurate action sequence"]
    end

    A --> STAGE1
    STAGE1 --> STAGE2
    STAGE2 --> STAGE3
    STAGE3 --> STAGE4
    STAGE4 --> STAGE5
    STAGE5 --> OUTPUT

    style STAGE1 fill:#1a1a2e,color:#fff
    style STAGE2 fill:#16213e,color:#fff
    style STAGE3 fill:#0f3460,color:#fff
    style STAGE4 fill:#533483,color:#fff
    style STAGE5 fill:#e94560,color:#fff
```

---

## Stage 1 — Deep Semantic Understanding (Detail)

```mermaid
flowchart LR
    subgraph IN["Input"]
        T["'John hit Mary by throwing a stick at her.'"]
    end

    subgraph SPACY["spaCy NLP"]
        S1["Tokenize + POS"]
        S2["Dependency Parse Tree"]
        S3["Named Entity Recognition"]
        S4["Lemmatization"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph EXTRACT["Role Extraction"]
        E1["nsubj → Actor"]
        E2["dobj → Object"]
        E3["dative → Recipient"]
        E4["advcl(because) → Motive"]
        E5["prep(in/at) → Location"]
        E6["advmod → Manner"]
        E7["agent(by) → Instrumental"]
    end

    subgraph CDMAP["CD Mapping"]
        M1["hit → PROPEL"]
        M2["throwing → MOVE·PROPEL·PTRANS"]
        M3["Merge: instrumental chain first"]
    end

    subgraph OUT["Output: 5 CDFrames"]
        F0["Frame 0: MOVE arm (throw)"]
        F1["Frame 1: PROPEL stick (throw)"]
        F2["Frame 2: PTRANS stick→Mary (throw)"]
        F3["Frame 3: MOVE arm (hit)"]
        F4["Frame 4: PROPEL Mary (hit)"]
    end

    IN --> SPACY --> EXTRACT --> CDMAP --> OUT
```

### Stage 1 Input/Output Example

**Input:**
```
"John hit Mary by throwing a stick at her in the park."
```

**spaCy Dependency Parse (intermediate):**
```
John    nsubj   ←── hit (ROOT)
Mary    dobj    ←── hit
by      agent   ←── hit
throwing  pcomp ←── by
a stick   dobj  ←── throwing
at her   prep   ←── throwing
in the park  prep ←── hit
```

**Output — `TemporalChain`:**
```python
TemporalChain(
  frames=[
    # ── Instrumental chain: "throwing a stick" ──
    CDFrame(event=0, primitive="MOVE",   actor="John", object="stick",
            body_part="arm", is_instrumental=True,
            raw_predicate="throwing"),
    CDFrame(event=1, primitive="PROPEL", actor="John", object="stick",
            is_instrumental=True, raw_predicate="throwing"),
    CDFrame(event=2, primitive="PTRANS", actor="John", object="stick",
            recipient="Mary", location="the park",
            is_instrumental=True, raw_predicate="throwing"),

    # ── Main action: "hit Mary" ──
    CDFrame(event=3, primitive="MOVE",   actor="John", object="Mary",
            body_part="arm", is_instrumental=True,
            raw_predicate="hit"),
    CDFrame(event=4, primitive="PROPEL", actor="John", object="Mary",
            location="the park", is_instrumental=False,
            raw_predicate="hit"),
  ],
  entities={"John": "Person", "Mary": "Person",
            "stick": "Object", "the park": "Place"},
)
```

---

## Stage 2 — Scene Graph Construction (Detail)

```mermaid
flowchart TD
    subgraph CG0["CG Frame 0: MOVE(throwing/arm)"]
        A0["🎬 MOVE(throwing/arm)"]
        J0["👤 John"]
        S0["📦 stick"]
        J0 -->|Agent| A0
        A0 -->|Theme| S0
    end

    subgraph CG1["CG Frame 1: PROPEL(throwing)"]
        A1["🎬 PROPEL(throwing)"]
        J1["👤 John"]
        S1["📦 stick"]
        J1 -->|Agent| A1
        A1 -->|Theme| S1
    end

    subgraph CG2["CG Frame 2: PTRANS(throwing)"]
        A2["🎬 PTRANS(throwing)"]
        J2["👤 John"]
        S2["📦 stick"]
        M2["👤 Mary"]
        P2["📍 the park"]
        J2 -->|Agent| A2
        A2 -->|Theme| S2
        A2 -->|Recipient| M2
        A2 -->|Location| P2
    end

    subgraph CG4["CG Frame 4: PROPEL(hit)"]
        A4["🎬 PROPEL(hit)"]
        J4["👤 John"]
        M4["👤 Mary"]
        P4["📍 the park"]
        J4 -->|Agent| A4
        A4 -->|Theme| M4
        A4 -->|Location| P4
    end

    A0 -.->|CAUSES| A1
    A1 -.->|CAUSES| A2
    A2 -.->|CAUSES| A4
    J0 -.->|SAME_ENTITY| J1
    J1 -.->|SAME_ENTITY| J2
    S0 -.->|SAME_ENTITY| S1
```

### Stage 2 Output (serialized):
```python
TemporalCGChain(
  cgs=[CG_0, CG_1, CG_2, CG_3, CG_4],
  unified_graph=DiGraph(
    nodes=14,  edges=22,
    temporal_edges=["CAUSES×4"],
    coref_edges=["SAME_ENTITY: John×4, stick×2, Mary×1, park×1"]
  ),
  statistics={
    "primitives_used": ["MOVE", "PROPEL", "PTRANS"],
    "entity_count": 4,
    "avg_confidence": 0.85
  }
)
```

---

## Stage 3 — Cinematic Script Generation (Detail)

```mermaid
flowchart TD
    subgraph CG_IN["From Stage 2: CG Chain"]
        G["5 Conceptual Graphs<br/>with CAUSES edges"]
    end

    subgraph LLM["LLM Screenwriter (Enricher)"]
        L1["Takes: CDFrame + primitive + roles"]
        L2["Returns: cinematic details<br/>appearance, emotion, camera, sound"]
        L1 --> L2
    end

    subgraph LAYOUT["Dynamic Layout Engine"]
        Y1["Primitive type → composition rules"]
        Y2["Actor count → spacing algorithm"]
        Y3["Action physics → trajectory bbox"]
        Y1 --> Y3
        Y2 --> Y3
    end

    subgraph EMBED["Real Embeddings"]
        EM1["SentenceTransformer encode<br/>'John as actor in throwing'"]
        EM2["Output: 384-dim vectors<br/>per entity per role"]
        EM1 --> EM2
    end

    subgraph COMPOSE["Prompt Composer"]
        P1["Merge: semantic roles<br/>+ cinematic details<br/>+ camera/lighting"]
        P2["structured_prompt<br/>simplified_prompt<br/>cfg_scale"]
        P1 --> P2
    end

    G --> LLM
    G --> LAYOUT
    G --> EMBED
    LLM --> COMPOSE
    LAYOUT --> COMPOSE
    EMBED --> COMPOSE
```

### Stage 3 Input/Output — Frame 2 (PTRANS: stick travels through air)

**Input (from CG):**
```python
CDFrame(primitive="PTRANS", actor="John", object="stick",
        recipient="Mary", location="the park",
        raw_predicate="throwing", body_part="",
        is_instrumental=True)
```

**LLM Enrichment Output:**
```json
{
  "scene_description": "A weathered wooden stick tumbles end-over-end through 
    the crisp afternoon air, spinning with the momentum of John's throw. 
    Dappled sunlight catches the grain of the wood as it arcs across the 
    park's green expanse toward Mary, who stands frozen in surprise.",
  "camera": {
    "type": "tracking_shot", "movement": "follow_object",
    "angle": "slightly_low", "speed": "fast"
  },
  "lighting": {
    "key": "bright_natural_daylight",
    "atmosphere": "dust_particles_in_sunlight"
  },
  "character_details": {
    "John": {"expression": "aggressive follow-through", "posture": "arm extended"},
    "Mary": {"expression": "startled", "posture": "flinching backward"}
  }
}
```

**Dynamic Layout Output (for PTRANS — trajectory):**
```python
[
  LayoutSpec(entity="John",     role="Actor",     x=0.05, y=0.20, w=0.25, h=0.65, depth="foreground"),
  LayoutSpec(entity="stick",    role="Object",    x=0.40, y=0.30, w=0.15, h=0.15, depth="midground"),  # mid-flight
  LayoutSpec(entity="Mary",     role="Recipient", x=0.70, y=0.20, w=0.25, h=0.65, depth="foreground"),
  LayoutSpec(entity="the park", role="Location",  x=0.00, y=0.00, w=1.00, h=1.00, depth="background"),
]
```

**Final Composed Prompt:**
```
structured_prompt: "A weathered wooden stick tumbles end-over-end through 
  the crisp afternoon air of a sunlit park, spinning from John's aggressive 
  follow-through toward Mary who flinches backward in surprise. Dappled 
  sunlight catches the wood grain. [tracking shot following object, 
  bright natural daylight, fast camera speed]"

simplified_prompt: "John throws stick to Mary in the park."
cfg_scale: 8.5  (PTRANS = motion-heavy)
duration_s: 2.0
```

---

## Stage 4 → 5 — Adapter to Video

```mermaid
flowchart LR
    subgraph S4["Stage 4: Diffusion Adapter"]
        T1["📝 structured_prompt<br/>→ CLIP/T5 text encoder<br/>→ (1, 77, 768)"]
        T2["📐 spatial_masks<br/>→ rasterize bbox<br/>→ (5, 64, 64)"]
        T3["🧠 entity_kv<br/>→ project 384→768<br/>→ (5, 768)"]
    end

    subgraph INJECT["Cross-Attention Injection"]
        I1["text_emb (1,77,768)"]
        I2["entity_kv (1,5,768)"]
        I3["concat → (1, 82, 768)<br/>augmented context"]
        I1 --> I3
        I2 --> I3
    end

    subgraph MODEL["CogVideoX-2B"]
        M1["UNet / DiT backbone"]
        M2["Cross-attention layers<br/>attend to augmented_ctx"]
        M3["Spatial attention<br/>guided by masks"]
        M1 --> M2 --> M3
    end

    subgraph OUT["Output"]
        V["🎬 Video frames<br/>16 frames × 512×512<br/>showing stick mid-flight"]
    end

    S4 --> INJECT --> MODEL --> OUT
```

---

## Full End-to-End Example

### Input
```
"Alice eats a sandwich quickly at the café because she is late for work."
```

### Stage 1 Output — 3 CDFrames (verb decomposition of "eat")
```
Frame 0: GRASP  — Alice grasps sandwich (hand)     [instrumental]
Frame 1: MOVE   — Alice moves jaw (chewing motion)  [instrumental]  
Frame 2: INGEST — Alice ingests sandwich             [main action]
```

### Stage 2 Output — 3 Connected CGs
```
[GRASP(eat/hand)] ──CAUSES──▶ [MOVE(eat/jaw)] ──CAUSES──▶ [INGEST(eat)]
       ↑                            ↑                          ↑
    Agent:Alice               Agent:Alice                Agent:Alice
    Theme:sandwich            Body:jaw                   Theme:sandwich
                                                         Location:café
                                                         Manner:quickly
                                                         Cause:late for work
```

### Stage 3 Output — 3 Cinematic Frames

````carousel
**Frame 0: GRASP (0.6s, close-up)**
```
"Alice's slender fingers wrap around a freshly pressed panini 
on a marble café counter. Steam rises from the toasted bread. 
Her eyes dart to the clock on the wall — 8:47 AM. 
[close-up on hands, warm café lighting, shallow depth of field]"
```
<!-- slide -->
**Frame 1: MOVE (0.4s, extreme close-up)**
```
"Quick, determined bites — Alice's jaw works rapidly as she 
chews through layers of mozzarella and prosciutto. Crumbs fall 
onto the paper wrapper. The café's espresso machine hisses 
in the background. 
[extreme close-up on face, warm interior light, fast motion]"
```
<!-- slide -->
**Frame 2: INGEST (3.0s, medium shot)**  
```
"Alice swallows the last bite and grabs her bag in one fluid 
motion, pushing back from the small bistro table. Morning 
sunlight streams through the café's floor-to-ceiling windows. 
Other patrons glance up as she rushes toward the door.
[medium shot, bright morning light, dynamic camera pan]"
```
````

### Stage 4 Output — Per-Frame Conditioning Bundle
```python
VideoConditioningBundle(
  title="Alice Eats Sandwich (and 2 more events)",
  total_duration_s=4.0,  # 0.6 + 0.4 + 3.0
  total_frames=32,       # at 8fps
  frames=[
    FrameConditioningBundle(
      primitive="GRASP", cfg_scale=8.0,
      spatial_masks=shape(4, 64, 64),   # Alice, sandwich, café, clock
      entity_kv=shape(4, 768),
      camera_hint="close_up", duration_s=0.6,
    ),
    FrameConditioningBundle(
      primitive="MOVE", cfg_scale=8.0,
      spatial_masks=shape(2, 64, 64),   # Alice face, sandwich
      entity_kv=shape(2, 768),
      camera_hint="extreme_close_up", duration_s=0.4,
    ),
    FrameConditioningBundle(
      primitive="INGEST", cfg_scale=7.0,
      spatial_masks=shape(5, 64, 64),   # Alice, sandwich, café, bag, door
      entity_kv=shape(5, 768),
      camera_hint="medium_shot", duration_s=3.0,
    ),
  ]
)
```

### Stage 5 Output — Generated Video
```
🎬 3 video segments stitched:
  Clip 1 (0.6s): Close-up of hands picking up sandwich
  Clip 2 (0.4s): Extreme close-up of eating
  Clip 3 (3.0s): Medium shot of Alice finishing and rushing out

Total: 4.0 seconds, 32 frames, 512×512 resolution
```

---

## Current vs. Proposed — Side by Side

| Aspect | Current v1.0 | Proposed v2.0 |
|--------|-------------|---------------|
| **NLP backbone** | Regex pattern matching (breaks on passive voice, pronouns) | spaCy transformer model (handles any English syntax) |
| **Verb coverage** | ~130 hard-coded verbs | spaCy lemmatizer + open CD mapping (unlimited verbs) |
| **LLM role** | Replaces parser (loses verb decomposition) | Enriches *after* parsing (adds cinema, keeps structure) |
| **Embeddings** | 64-dim char n-gram hash | 384-dim SentenceTransformer (real semantics) |
| **Layout** | Static templates per role | Dynamic physics-aware composition |
| **SRPS metric** | Char similarity (spelling match) | Cosine similarity on real embeddings |
| **Video output** | None (numpy arrays only) | CogVideoX-2B end-to-end generation |
| **Coreference** | String matching ("Mary" = "Mary") | spaCy/LLM coref ("her" → "Mary") |
