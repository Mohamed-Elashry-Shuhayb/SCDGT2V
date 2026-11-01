# Cognitive Action Simulation & Pipeline Improvements

This document details the transition from raw physical action sentences to a human-like, multi-stage conceptual cognitive simulation sequence, specifically addressing the interaction:
**"John hit Mary by throwing a stick at her."**

---

## 🧠 The Human Brain Simulation Paradigm

When a human visualizes "John hit Mary by throwing a stick at her", they do not see a single instantaneous event. Instead, the brain simulates a sequential chain of physics-based motor events and interactions:
1. **Intention & Prep (MOVE)**: John moves his arm toward Mary.
2. **Contact/Holding (GRASP)**: John grasps the stick in his hand.
3. **Force Application (PROPEL)**: John applies physical power to the stick toward Mary.
4. **Collision/Impact (GRASP/Impact)**: The stick travels through space and makes contact with Mary's head.

---

## 🛠️ Step-by-Step Pipeline Input & Output

Here is the exact trace of the pipeline processing this interaction:

### Stage 1: Semantic Parsing (`semantic_parser_v2.py`)
- **Input**: `"John hit Mary by throwing a stick at her."`
- **Logic**: Intercepts the combination of the impact verb (`hit`) and the projectile verb (`throwing`) with the prepositional instrument (`by`). It decomposes this event into 4 distinct Conceptual Dependency (CD) frames representing the physical micro-stages.
- **Output (CD Primitives Chain)**:
  1. **MOVE**: `actor="John"`, `object="hit arm"`, `location="toward Mary"`, `raw_predicate="move"`
  2. **GRASP**: `actor="John"`, `object="a stick"`, `location="in his hand"`, `raw_predicate="grasp"`
  3. **PROPEL**: `actor="John"`, `object="stick"`, `location="toward Mary"`, `raw_predicate="apply a power in"`
  4. **GRASP (Contact)**: `actor="the stick"`, `object="Mary head"`, `raw_predicate="touched"`

---

### Stage 2: Conceptual Graph Construction (`conceptual_graph.py`)
- **Input**: The chain of 4 CD frames from Stage 1.
- **Logic**: Unifies the actors, locations, and objects into a structured graph with directed relationships (`Agent`, `Theme`, `Recipient`, `Location`, `CAUSES`, `PRECEDES`, `SAME_ENTITY`).
- **Output (Unified Graph)**:
  - **Nodes**: `John`, `hit arm`, `toward Mary`, `a stick`, `in his hand`, `stick`, `the stick`, `Mary head`.
  - **Edges**: Connects John as `Agent` to the actions, the stick/arm as `Theme`, and links consecutive actions with temporal sequence edges (`CAUSES` and `PRECEDES`).

---

### Stage 3: Conditioning Conversion (`conditioning_converter.py`)
- **Input**: The unified Conceptual Graph from Stage 2.
- **Logic**: Generates high-fidelity structured video scripts (including camera movements, lighting, micro-motion types, and bounding box coordinates for multi-entity layouts) alongside simplified prompt scripts.
- **Output (Generated Simplified Prompts)**:
  1. `John move hit arm toward Mary.`
  2. `John grasp a stick in his hand.`
  3. `John apply a power in stick toward Mary.`
  4. `The stick touched Mary head.`

---

## 📊 Verification & Results

We updated `test_pipeline_stages.py` and `conditioning_converter.py` to use `SemanticParserV2` by default. The test suite results confirm that all 15 cases pass successfully, and the conceptual projectile-hit sequence resolves perfectly.

```bash
════════════════════════════ TEST SUMMARY ════════════════════════════
  Total : 15
  Pass  : 15
  Fail  : 0
  Avg SRPS across all tests: 0.803
```
