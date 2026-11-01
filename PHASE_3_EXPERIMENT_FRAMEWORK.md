# PHASE 3: EXPERIMENT FRAMEWORK & PROGRESS TRACKER

**Status:** LIVE - Real-time experiment execution  
**Start Time:** 2024-06-18  
**Experiments:** 4 / 4 (EXP1, EXP2, EXP3, EXP4)

---

## INVENTORY: What We Have

### Code & Infrastructure
✅ **SCDG Pipeline (fixed Phase 1)**
  - `semantic_parser_v2.py` — spaCy-based semantic parsing
  - `conceptual_graph.py` — CD graph construction
  - `cinematic_enricher.py` — LLM enrichment (new clean method)
  - `conditioning_converter.py` — SRPS metric & layout generation
  - `diffusion_adapter.py` — Conditioning bundle creation
  - `main.py` — Orchestrator

✅ **Test Sets**
  - Compositional test set (21 tests) — Tier A–E, difficulty 1–5
  - Sample cases from each tier ready to test

✅ **Metrics Infrastructure**
  - SRPS (Semantic Role Preservation Score) — role-level scoring
  - BLIP-2 caption extraction — for generated videos
  - FVD, LPIPS (available if CogVideoX used)

✅ **Models Available**
  - Ollama (llama3.2) — local, fast, for enrichment
  - Veo3 (if API available) — closed model baseline
  - CogVideoX (open source) — for structure injection testing

---

## EXPERIMENT DESIGN

### EXP 1: Clean Enrichment Validation (QUICK)
**Goal:** Verify Phase 1 fix eliminates repetition on all 5 degraded cases + 5 new compositional cases  
**Scope:** 10 test cases total  
**Duration:** ~10 min (no video generation)  
**Output:** Repetition metrics, quality scores

**Metrics:**
- Verb repetition ratio (target: <10%)
- Role preservation (target: >90%)
- Natural language quality (1–5 scale)
- No hallucinations (instrument naming)

**Cases to test (5 degraded + 5 new):**
```
Degraded (from Phase 1):
  1. S07: John kicks the ball
  2. M08: John kicks the ball toward the goal
  3. V01: John grabs the ball and throws it to Mary
  4. C18: Mary breaks the window by hitting with hammer
  5. E01: John gives Mary a book. Then she reads it.

New (sample from compositional set):
  6. A01: Multi-agent chain (John → Mary → David)
  7. B03: Causal chain (realize → call → respond)
  8. C01: Instrumental (hit BY throwing)
  9. D01: Attribute binding (tall John/red book, short Mary/blue book)
  10. E01: Explicit failure (tries to kick but misses)
```

---

### EXP 2: Veo3 A/B Testing (MEDIUM)
**Goal:** Test if cleaned SCDG prompts beat baseline on role preservation  
**Scope:** 12 cases from Tier A–C (hardest compositional cases)  
**Duration:** ~30–60 min (video generation time)  
**Output:** SRPS scores, role-wise comparison, winner analysis

**Setup:**
- For each case: generate 2 videos on Veo3
  - Baseline: raw prompt, CFG 7.5
  - SCDG: cleaned enriched prompt, primitive-specific CFG
- Same seed/settings (only prompt & CFG differ)
- Extract middle frame → caption via BLIP-2
- Compute SRPS (role preservation) for each frame

**Metrics per case:**
- SRPS by role: actor, object, recipient, location, motive, manner
- Overall SRPS (weighted average)
- Win/loss/tie
- Failure mode analysis (if Veo3 fails)

**Cases (12, from compositional set Tier A–C):**
```
Tier A (Role-Binding, 4 cases):
  A01: Multi-agent chain
  A02: Nested motive
  A03: Scope ambiguity
  A04: Consequential ordering

Tier B (Multi-Event, 4 cases):
  B01: Temporal vs causal
  B02: Location-coupled chain
  B03: Three-event causal
  B04: Complementary actions

Tier C (Instrumental, 4 cases):
  C01: Hit BY throwing ⭐
  C02: Cure BY prescribing
  C03: Multi-step means
  C05: Break window by hitting ⭐
```

---

### EXP 3: CogVideoX with Structure Injection (ADVANCED)
**Goal:** Test if spatial masks + entity K/V embeddings add value over text alone  
**Scope:** 8 cases (subset of Tier A–C, if model available)  
**Duration:** ~30–60 min (depends on GPU)  
**Output:** FVD, LPIPS, SRPS comparison across 3 conditions

**Setup:**
- For each case: generate 3 videos on CogVideoX
  1. **Baseline:** raw text only
  2. **SCDG-Text:** cleaned enriched text, no spatial masks
  3. **SCDG-Full:** enriched text + spatial masks + entity K/V
- Measure: FVD (visual coherence), LPIPS (motion), SRPS (roles)

**Metrics:**
- FVD improvement (lower is better)
- LPIPS improvement
- SRPS improvement
- Breakdown: text-only vs. full structure value

**Cases (8):**
```
  A01, A02 (role-binding)
  B03 (causal chain)
  C01, C05 (instrumental)
  D01, D02 (attributes)
  E01 (failure)
```

---

### EXP 4: SRPS Metric Validation (QUICK)
**Goal:** Verify SRPS discriminates correct vs. incorrect captions  
**Scope:** 10 captions (correct + 3 types of degraded)  
**Duration:** ~5 min (no video generation)  
**Output:** SRPS confidence scores, validation matrix

**Setup:**
- For 5 test sentences, generate 4 caption variants:
  1. Correct caption (reference)
  2. Role-swapped (actor ↔ recipient)
  3. Instrument lost (e.g., "hits" instead of "throws stick")
  4. Hallucinated (wrong entity)
- Compute SRPS on each
- Verify: correct >> swapped > hallucinated

**Expected result:**
```
Correct captions:     SRPS ~0.90–1.0
Role-swapped:         SRPS ~0.20–0.4  (should drop dramatically)
Instrument lost:      SRPS ~0.50–0.7  (moderate drop)
Hallucinated entity:  SRPS ~0.30–0.5  (low)
```

**Metric sensitivity (is SRPS doing its job?):**
- Correct vs swapped: gap > 0.5 (confident discrimination)
- Correct vs hallucinated: gap > 0.4 (confident)

---

## EXECUTION PLAN

```
START → EXP 1 (5 min)
          ↓
        EXP 2 (30–60 min, can run in background)
          ↓
        EXP 3 (30–60 min, if CogVideoX available)
          ↓
        EXP 4 (5 min)
          ↓
        SUMMARY (10 min)
          ↓
        ANALYSIS & CONCLUSIONS (15 min)
```

**Total estimated time:** 90–150 min (~1.5–2.5 hours)

---

## PROGRESS TRACKING

Each experiment will log:
```json
{
  "exp_id": "EXP1",
  "status": "IN_PROGRESS | COMPLETE",
  "timestamp": "2024-06-18T14:30:00Z",
  "cases_total": 10,
  "cases_passed": 8,
  "cases_failed": 2,
  "metrics": {
    "repetition_ratio_avg": 0.07,
    "role_preservation_avg": 0.95,
    "quality_score_avg": 4.2
  },
  "results_file": "exp1_results.json",
  "artifacts": ["prompts.json", "metrics.csv"],
  "next_step": "EXP2"
}
```

---

## Key Checkpoints

✅ **Pre-Exp Check:**
- [ ] Ollama running (for enrichment)
- [ ] BLIP-2 available (for captioning)
- [ ] Veo3 API key configured (for Exp 2)
- [ ] CogVideoX model available (for Exp 3)
- [ ] Compositional test set loaded

**During Exp Check:**
- [ ] All cases processed
- [ ] No crashes or timeouts
- [ ] Metrics computed correctly
- [ ] Results saved to JSON

**Post-Exp Check:**
- [ ] Results match expected ranges
- [ ] No data corruption
- [ ] Clear failure analysis if needed

---

## Expected Outcomes

**EXP 1:** All 10 cases pass (repetition <10%, roles >90%)  
**EXP 2:** SCDG wins on Tier A–C in 70%+ of cases (especially role preservation)  
**EXP 3:** Structure injection adds 2–5% SRPS over text-only  
**EXP 4:** SRPS correctly discriminates correct >> swapped captions

**If results differ:** Full root cause analysis documented

---

**READY TO BEGIN?** Confirm, and I'll start EXP 1 immediately.
