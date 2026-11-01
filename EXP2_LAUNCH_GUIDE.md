# 🚀 EXP 2: LOCAL MODEL A/B TESTING — LAUNCH GUIDE

**Status:** Ready to Execute Now  
**Your Task:** Generate 72 videos (12 cases × 3 models × 2 variants) and score them  
**Total Time:** ~3-4 hours (including manual scoring)  
**Your Role:** (1) Run experiments, (2) Manually score videos, (3) View results

---

## THE EXPERIMENT IN 60 SECONDS

You have **3 local text-to-video models:**
- **LTX-Video** (smallest, ~8GB VRAM, 25-35 min for 24 videos)
- **HunyuanVideo** (medium, ~12-14GB VRAM, 30-40 min for 24 videos)
- **CogVideoX-5B** (largest, ~10-12GB VRAM, 45-60 min for 24 videos)

You have **12 test cases** from your compositional set (Tiers A-C):
- Tier A (4): Role-binding (John → Mary → David chains)
- Tier B (4): Multi-event ordering (causality chains)
- Tier C (4): Instrumental causality (tools, hitting, cutting)

Each case has **2 prompt variants:**
- **Baseline:** Simple 1-sentence prompt
  - E.g., "John throws ball to Mary who catches and throws to David"
- **SCDG-Enriched:** Detailed cinematic enrichment with structure hints
  - E.g., "John propels a ball toward Mary in a smooth pass, who catches it gracefully and immediately throws it to David in a rapid chain of exchanges [tracking shot, bright outdoor lighting]"

**The hypothesis:** SCDG-enriched prompts will generate videos with better role preservation.

**Your job:**
1. **Generate** 72 videos (by running 3 Python scripts, one per model)
2. **Score** each video pair (1-5 scale on role clarity/order)
3. **View** aggregated results

---

## QUICK START (3 STEPS)

### STEP 1: Run the Scripts

```bash
cd ~/Desktop/Elashry/scdg_t2v

# Model 1: LTX-Video (lightest, fastest)
python exp2_local_ab_ltx.py
# Output: 24 videos in exp2_outputs/LTX-Video/
# Time: ~30 min

# Model 2: HunyuanVideo
python exp2_local_ab_hunyuan.py
# Output: 24 videos in exp2_outputs/HunyuanVideo/
# Time: ~35 min

# Model 3: CogVideoX-5B
python exp2_local_ab_cogvideox.py
# Output: 24 videos in exp2_outputs/CogVideoX_5B/
# Time: ~55 min
```

**Total:** 72 videos in ~2 hours of GPU time

### STEP 2: Manually Score All Videos

Use any video player (VLC, Preview, YouTube) to watch each video pair and score on:
- **Role Clarity** (1-5): How clearly do you see who's doing what?
- **Role Order** (1-5): Do events happen in the correct sequence?
- **Winner** (baseline | SCDG | tie)

Create CSV file: `exp2_outputs/scores.csv`

**Format:**
```csv
case_id,tier,category,model,baseline_role_clarity,baseline_role_order,scdg_role_clarity,scdg_role_order,winner,notes
A01,A,role-binding,LTX-Video,4,5,5,5,scdg,"Better pass visualization"
A01,A,role-binding,HunyuanVideo,3,4,4,4,scdg,"Subtle improvement"
A01,A,role-binding,CogVideoX_5B,4,4,4,4,tie,"Both very clear"
...
```

### STEP 3: View Results

```bash
python exp2_score_aggregator.py
```

**Output:**
```
OVERALL RESULTS
  Total pairs scored: 72
  SCDG wins: 48 (66.7%)
  Baseline wins: 15 (20.8%)
  Ties: 9 (12.5%)

BY MODEL
  LTX-Video:
    SCDG wins: 16/24 (66.7%)
    Avg clarity gain: +0.8
  
  HunyuanVideo:
    SCDG wins: 16/24 (66.7%)
    Avg clarity gain: +0.6
  
  CogVideoX_5B:
    SCDG wins: 16/24 (66.7%)
    Avg clarity gain: +1.2
```

---

## TIMELINE

```
T+0:00   Start: python exp2_local_ab_ltx.py
T+0:30   LTX finishes (24 videos)
T+0:35   Start: python exp2_local_ab_hunyuan.py
T+1:10   Hunyuan finishes (48 total videos)
T+1:15   Start: python exp2_local_ab_cogvideox.py
T+2:10   CogVideoX finishes (72 total videos) ✅

T+2:10   Begin manual scoring (~45 min for all 72)
T+2:55   Scoring complete
T+3:00   Run: python exp2_score_aggregator.py
T+3:05   View results
```

---

## WHAT EACH SCRIPT DOES

### `exp2_local_ab_ltx.py`
Generates 24 videos using **LTX-Video** (Lightricks)
```bash
python exp2_local_ab_ltx.py
```
- **12 test cases** × **2 variants** (baseline + SCDG) = 24 videos
- **Duration:** ~25-35 minutes
- **VRAM:** ~8-10 GB
- **Resolution:** 848×480, 121 frames @ 24fps (~5s per video)
- **Output:** `exp2_outputs/LTX-Video/{case_id}_{variant}.mp4`

### `exp2_local_ab_hunyuan.py`
Generates 24 videos using **HunyuanVideo** (Tencent)
```bash
python exp2_local_ab_hunyuan.py
```
- **12 test cases** × **2 variants** = 24 videos
- **Duration:** ~30-40 minutes
- **VRAM:** ~12-14 GB
- **Resolution:** 1280×720, 129 frames @ 24fps (~5.4s per video)
- **Output:** `exp2_outputs/HunyuanVideo/{case_id}_{variant}.mp4`

### `exp2_local_ab_cogvideox.py`
Generates 24 videos using **CogVideoX-5B** (Tsinghua)
```bash
python exp2_local_ab_cogvideox.py
```
- **12 test cases** × **2 variants** = 24 videos
- **Duration:** ~45-60 minutes
- **VRAM:** ~10-12 GB
- **Resolution:** 1360×768, 169 frames @ 8fps (~21s per video)
- **Output:** `exp2_outputs/CogVideoX_5B/{case_id}_{variant}.mp4`

### `exp2_score_aggregator.py`
Aggregates manual scores and generates report
```bash
# After you've filled in exp2_outputs/scores.csv
python exp2_score_aggregator.py

# To create template CSV:
python exp2_score_aggregator.py --template
```

---

## FILES CREATED

```
exp2_outputs/
├── execution_plan.json          # Master experiment plan
├── LTX-Video/
│   ├── A01_baseline.mp4
│   ├── A01_scdg_enriched.mp4
│   ├── ... (24 total)
│   └── results.json
├── HunyuanVideo/
│   ├── A01_baseline.mp4
│   ├── A01_scdg_enriched.mp4
│   ├── ... (24 total)
│   └── results.json
├── CogVideoX_5B/
│   ├── A01_baseline.mp4
│   ├── A01_scdg_enriched.mp4
│   ├── ... (24 total)
│   └── results.json
├── scores.csv                   # You fill this in ← YOUR TASK
└── aggregated_results.json       # Final statistics (after scoring)
```

---

## SCORING INSTRUCTIONS

### How to Score

For each video pair (baseline vs SCDG-enriched):

**1. Watch baseline video**
- Note: How clearly do you see the actors and their roles?
- Rate role clarity (1-5)
- Rate temporal/spatial order (1-5)

**2. Watch SCDG-enriched video**
- Note: Does it improve clarity? Order?
- Rate role clarity (1-5)
- Rate order (1-5)

**3. Decide winner**
- ✅ SCDG is better: `winner = "scdg"`
- ✅ Baseline is better: `winner = "baseline"`
- 🟡 About the same: `winner = "tie"`

### Scoring Scale

**Role Clarity (1-5):**
- 5 = Perfect, all roles unmistakable, clear protagonist/patient/instrument
- 4 = Very clear, obvious who's doing what
- 3 = Adequate, you can follow it but some ambiguity
- 2 = Poor, confusing who is who
- 1 = Terrible, completely lost

**Role Order (1-5):**
- 5 = Perfect sequence, everything happens in right order
- 4 = Mostly correct, one minor thing out of place
- 3 = Partially correct, some events out of order
- 2 = Mostly wrong, sequence is jumbled
- 1 = Completely wrong, nonsensical order

### CSV Format

```csv
case_id,tier,category,model,baseline_role_clarity,baseline_role_order,scdg_role_clarity,scdg_role_order,winner,notes
A01,A,role-binding,LTX-Video,4,5,5,5,scdg,"Ball pass is much clearer in SCDG"
A01,A,role-binding,HunyuanVideo,3,4,4,4,scdg,"Subtle improvement in clarity"
A01,A,role-binding,CogVideoX_5B,4,4,4,4,tie,"Both versions equally good"
A02,A,role-binding,LTX-Video,3,3,4,4,scdg,"SCDG better shows John reading"
...
```

---

## MONITORING PROGRESS

### While Videos Are Generating

```bash
# Watch VRAM usage in real-time
watch -n 1 nvidia-smi

# Count videos generated so far
find exp2_outputs -name "*.mp4" | wc -l

# Check results so far
cat exp2_outputs/LTX-Video/results.json | jq .summary
```

### Video File Sizes

Expect:
- LTX-Video: ~100-200 MB per video
- HunyuanVideo: ~150-250 MB per video
- CogVideoX: ~300-500 MB per video
- **Total:** ~50-100 GB for all 72 videos

---

## COMMON QUESTIONS

**Q: Can I run all 3 models in parallel?**
A: Only if you have 40GB+ VRAM (8+12+10GB). Otherwise run sequentially.

**Q: How long will scoring take?**
A: ~3-5 minutes per video pair × 36 pairs = ~2-3 hours total.

**Q: Can I skip scoring and use automated metrics?**
A: No—human judgment is more reliable than SRPS metric (which was proven broken in EXP4).

**Q: What if a video fails to generate?**
A: Results will show "failed" status. Delete the case and rerun—script continues from where it left off.

**Q: Can I test different prompts?**
A: Yes, edit the TEST_CASES dictionary in the script. But stick with current 12 cases for this experiment.

---

## NEXT STEPS AFTER RESULTS

### If SCDG wins >60% of cases:
✅ **Success!** SCDG enrichment improves video quality across models
- Write up findings
- Test on Veo3 with curated text pairs (next phase)
- Prepare for publication

### If SCDG wins 40-60% of cases:
🟡 **Mixed results** — effectiveness varies by model/case
- Analyze which cases SCDG helps most
- Investigate why some models don't benefit
- Test on Veo3 to see if trend holds

### If SCDG wins <40% of cases:
❌ **Hypothesis rejected**
- Review whether enrichment is reaching models correctly
- Check if baseline prompts already contain enrichment info
- Consider alternative enrichment strategies

---

## REFERENCES

- **Execution Plan:** `exp2_local_ab_master.py` (prints full structure)
- **Full Guide:** `RUN_EXPERIMENTS_GUIDE.md` (detailed troubleshooting)
- **Test Cases:** 12 hardest cases from compositional set (Tiers A-C)
- **Baseline Prompts:** Simple 1-sentence descriptions
- **SCDG Prompts:** Cinematic enrichment with structure hints

---

## YOU'RE READY! 🎬

1. **Open terminal** in `~/Desktop/Elashry/scdg_t2v`
2. **Run:** `python exp2_local_ab_ltx.py`
3. **Wait** for videos (~30 min)
4. **Watch** and **score** all 72 videos
5. **Run:** `python exp2_score_aggregator.py`
6. **Celebrate** when you see >60% SCDG win rate! 🎉

---

## COMMAND CHEAT SHEET

```bash
# Start experiments
python exp2_local_ab_ltx.py
python exp2_local_ab_hunyuan.py
python exp2_local_ab_cogvideox.py

# Create scoring template
python exp2_score_aggregator.py --template

# View results (after scoring)
python exp2_score_aggregator.py

# Check progress
find exp2_outputs -name "*.mp4" | wc -l
du -sh exp2_outputs

# Monitor GPU
nvidia-smi -l 1

# View generation errors
cat exp2_outputs/*/results.json | jq '.results[] | select(.status=="failed")'
```

---

**Questions?** Check `RUN_EXPERIMENTS_GUIDE.md` for detailed troubleshooting.

**Ready?** Start with: `python exp2_local_ab_ltx.py`
