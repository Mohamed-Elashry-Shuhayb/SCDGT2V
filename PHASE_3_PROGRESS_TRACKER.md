# PHASE 3: LIVE PROGRESS TRACKER

**Session Start:** 2024-06-18T14:00:00Z  
**Status:** IN PROGRESS

---

## EXPERIMENTS STATUS

### EXP 1: Clean Enrichment Validation
- **Status:** 🟡 **RUNNING** (started ~1 min ago)
- **Type:** Text enrichment quality (no video)
- **Scope:** 10 test cases (5 degraded + 5 compositional)
- **Expected Duration:** ~10 min
- **Metrics:** Repetition ratio, role preservation, quality score
- **Output:** `test_results/exp1_results.json`
- **Progress:**
  - Cases processed: 0/10
  - Expected start: 14:00:00
  - Expected end: 14:10:00
  - ETA: ~10 min

---

### EXP 2: Veo3 A/B Testing
- **Status:** 🔴 **QUEUED** (waiting for EXP1 to complete)
- **Type:** Text-to-video A/B comparison
- **Scope:** 12 test cases (Tier A–C compositional)
- **Expected Duration:** 30–60 min (depends on Veo3 API responsiveness)
- **Metrics:** SRPS by role, visual quality, winner analysis
- **Output:** `test_results/exp2_results.json`
- **Progress:**
  - Cases processed: 0/12
  - Expected start: 14:10:00
  - Expected end: 14:40–15:10:00
  - ETA: Pending EXP1 completion

---

### EXP 3: CogVideoX with Structure Injection
- **Status:** 🔴 **QUEUED** (waiting for EXP2)
- **Type:** Structure injection comparison (text vs. text+masks)
- **Scope:** 8 test cases (subset of Tier A–C)
- **Expected Duration:** 30–60 min
- **Metrics:** FVD, LPIPS, SRPS (structure value)
- **Output:** `test_results/exp3_results.json`
- **Progress:**
  - Cases processed: 0/8
  - Depends on: CogVideoX availability
  - ETA: Pending EXP2 completion

---

### EXP 4: SRPS Metric Validation
- **Status:** 🔴 **QUEUED** (quick check at end)
- **Type:** Metric validation (no video)
- **Scope:** 10 caption variants (correct, swapped, hallucinated, etc.)
- **Expected Duration:** ~5 min
- **Metrics:** SRPS discrimination (correct vs. invalid)
- **Output:** `test_results/exp4_results.json`
- **Progress:**
  - Cases processed: 0/10
  - ETA: ~14:50:00 (after EXP1)

---

## REAL-TIME METRICS

### Aggregated Performance (So Far)
```
Total Cases Processed:        0/40
Total Time Elapsed:           ~1 min
Avg Time per Case:            N/A
Success Rate:                 N/A
```

### By Experiment
| Exp | Status | Cases | Pass % | Time | Notes |
|-----|--------|-------|--------|------|-------|
| 1   | 🟡 RUN | 0/10  | N/A    | —    | Running now |
| 2   | 🔴 Q   | 0/12  | —      | —    | Awaiting EXP1 |
| 3   | 🔴 Q   | 0/8   | —      | —    | Awaiting EXP2 |
| 4   | 🔴 Q   | 0/10  | —      | —    | Awaiting EXP1 |

---

## TIMELINE

```
14:00  ──────────────────────────────────────── Phase 3 Start
         │
         ├─ EXP1 (10 min) ───────────────────── 14:00–14:10
         │  • Quality validation (no video)
         │
         ├─ EXP4 (5 min) ────────────────────── 14:10–14:15
         │  • SRPS metric validation (quick)
         │
         ├─ EXP2 (30–60 min) ─────────────────── 14:15–14:45/15:15
         │  • Veo3 A/B testing (12 videos)
         │
         ├─ EXP3 (30–60 min) ─────────────────── 14:45/15:15–15:15/16:15
         │  • CogVideoX structure injection
         │
         └─ SUMMARY (10 min) ──────────────────── ~16:00 (final)

Total Est. Duration: 90–150 min (~1.5–2.5 hours)
```

---

## CURRENT BOTTLENECKS

- 🟡 **EXP1:** Waiting on Ollama/spacy for enrichment
- 🔴 **EXP2:** Requires Veo3 API + video generation (~30–60 min)
- 🔴 **EXP3:** Requires CogVideoX GPU + BLIP-2 captioning (~30–60 min)
- ✅ **EXP4:** Fast, can run anytime

---

## CHECKPOINT LOG

```
14:00:05 | Session started, EXP1 launched
14:00:30 | EXP1 processing case 1/10...
...
```

**Live updates below as experiments progress.**

---

## EXPECTED OUTCOMES

### EXP 1: Success Criteria
✅ All 10 cases pass  
✅ Repetition ratio < 10%  
✅ Role preservation > 90%  
✅ Quality score > 3.5/5  
✅ Instruments correctly named (100%)  

### EXP 2: Success Criteria
✅ SCDG wins on 70%+ of cases  
✅ Role preservation gap > 10% for multi-agent cases  
✅ Baseline fails on Tier C instrumental (80%+ cases)  

### EXP 3: Success Criteria
✅ Structure adds 2–5% SRPS over text-only  
✅ FVD/LPIPS improvements on 50%+ cases  

### EXP 4: Success Criteria
✅ Correct captions: SRPS 0.85–1.0  
✅ Role-swapped: SRPS drops to <0.4  
✅ Hallucinated: SRPS drops to <0.5  
✅ Discrimination gap > 0.5 (high confidence)  

---

## File Locations

```
Code:
  exp1_clean_enrichment_validation.py
  exp2_veo3_ab_testing.py (ready)
  exp3_cogvideox_structure.py (ready)
  exp4_srps_metric_validation.py (ready)

Results:
  test_results/exp1_results.json
  test_results/exp2_results.json
  test_results/exp3_results.json
  test_results/exp4_results.json

Final:
  test_results/PHASE_3_FINAL_SUMMARY.json
```

---

## Notes & Observations

- **EXP1 value:** Quick sanity check (5 min) before committing to 2+ hours of video generation
- **EXP2 value:** Ground truth for baseline – does text improvement help closed models?
- **EXP3 value:** Only meaningful if CogVideoX available; shows structure injection benefit
- **EXP4 value:** Validates metric before using it in EXP2/3; catches bugs early

---

**Last Updated:** 2024-06-18T14:00:00Z  
**Next Update:** When EXP1 completes (~14:10:00Z)
