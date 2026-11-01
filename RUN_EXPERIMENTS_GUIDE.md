# EXP 2: LOCAL MODEL EXPERIMENTS — COMPLETE GUIDE

**Status:** Ready to Execute  
**Target:** 12 test cases × 3 models × 2 variants = 72 videos  
**Total Time:** 90-150 minutes (can parallelize across models)  
**Disk Space Needed:** ~50-100 GB (24 videos per model, ~500MB-1GB each)

---

## QUICK START

### Option 1: Start with the Fastest Model (RECOMMENDED)

**LTX-Video is lightest and fastest (~25-35 min for 24 videos):**

```bash
cd ~/Desktop/Elashry/scdg_t2v

# Install dependencies if needed
pip install diffusers transformers accelerate torch torchvision imageio

# Run LTX-Video experiments (24 videos)
python exp2_local_ab_ltx.py

# While that runs, prepare next model...
```

### Option 2: Run All Three Models in Sequence

```bash
# Model 1: LTX-Video (lightest, ~25-35 min)
python exp2_local_ab_ltx.py

# Model 2: HunyuanVideo (medium, ~30-40 min)
python exp2_local_ab_hunyuan.py

# Model 3: CogVideoX-5B (largest, ~45-60 min)
python exp2_local_ab_cogvideox.py
```

### Option 3: Parallel Execution (If GPU Memory Allows)

Open 3 terminals:

```bash
# Terminal 1: LTX-Video (~8GB VRAM)
python exp2_local_ab_ltx.py

# Terminal 2: HunyuanVideo (~14GB VRAM)
python exp2_local_ab_hunyuan.py

# Terminal 3: CogVideoX-5B (~12GB VRAM)
python exp2_local_ab_cogvideox.py
```

**Warning:** Total VRAM needed = 34GB. Only do this if you have 40GB+ VRAM.

---

## EXECUTION PLANS

### Plan A: Sequential (Recommended)

```
Timeline:
  T+0:00   Start LTX-Video (24 videos, ~30 min)
  T+0:30   Start HunyuanVideo (24 videos, ~35 min)  — LTX still running
  T+1:05   Start CogVideoX-5B (24 videos, ~55 min)  — Hunyuan still running
  T+2:00   All done

Total Wall Time: ~120 minutes (2 hours)
GPU Utilization: Always running 1-2 models (optimal for stability)
```

### Plan B: Run Fastest First + Parallel

```
Timeline:
  T+0:00   Start LTX-Video (24 videos, ~30 min)
  T+0:30   LTX finishes. Start Hunyuan + CogVideoX in parallel
  T+1:10   Both finish (largest waits for smallest)

Total Wall Time: ~70 minutes (1h 10m)
GPU Utilization: High (need 26GB VRAM for Hunyuan+CogVideoX)
Risk: May OOM if insufficient VRAM
```

### Plan C: One at a Time (Safe, No OOM)

```
Timeline:
  T+0:00   Start LTX-Video (24 videos, ~30 min)
  T+0:35   LTX done. Start HunyuanVideo (24 videos, ~35 min)
  T+1:10   Hunyuan done. Start CogVideoX-5B (24 videos, ~55 min)
  T+2:05   All done

Total Wall Time: ~125 minutes
GPU Utilization: Single model at a time (safest)
```

**Recommendation:** Start with Plan A or Plan C. Plan B only if you've confirmed your GPU has enough VRAM.

---

## BEFORE YOU START: Checklist

- [ ] CUDA installed and working: `nvidia-smi` shows GPU
- [ ] Python 3.9+: `python --version`
- [ ] Required packages: `pip install torch transformers diffusers accelerate imageio`
- [ ] At least 100GB free disk space for videos
- [ ] Internet connection (for downloading models first time)
- [ ] 30-120 minutes of uninterrupted GPU time

---

## WHAT EACH SCRIPT DOES

### exp2_local_ab_master.py
**Purpose:** Planning and setup (don't run this—just reference it)

```bash
python exp2_local_ab_master.py
```

**Output:**
- Prints execution plan (12 cases × 3 models × 2 variants)
- Saves `exp2_outputs/execution_plan.json` (full plan)
- Prints setup instructions for each model

### exp2_local_ab_ltx.py
**Generates:** 12 test cases × 2 variants = 24 videos  
**Model:** LTX-Video (Lightricks, lightweight)  
**Duration:** ~25-35 minutes  
**VRAM:** ~8-10 GB  
**Output:** `exp2_outputs/LTX-Video/{case_id}_{variant}.mp4`

```bash
python exp2_local_ab_ltx.py
```

**Progress Output:**
```
[1/24] A01 (A/role-binding) - baseline
     Prompt: John throws ball to Mary...
   Generating: 'John throws ball to Mary...'
     ✅ Saved: A01_baseline.mp4 (35.2s generation)

[2/24] A01 (A/role-binding) - scdg_enriched
     ...
```

### exp2_local_ab_hunyuan.py
**Generates:** 12 test cases × 2 variants = 24 videos  
**Model:** HunyuanVideo (Tencent)  
**Duration:** ~30-40 minutes  
**VRAM:** ~12-14 GB  
**Output:** `exp2_outputs/HunyuanVideo/{case_id}_{variant}.mp4`

```bash
python exp2_local_ab_hunyuan.py
```

### exp2_local_ab_cogvideox.py
**Generates:** 12 test cases × 2 variants = 24 videos  
**Model:** CogVideoX-5B (Tsinghua)  
**Duration:** ~45-60 minutes  
**VRAM:** ~10-12 GB  
**Output:** `exp2_outputs/CogVideoX_5B/{case_id}_{variant}.mp4`

```bash
python exp2_local_ab_cogvideox.py
```

---

## MONITORING PROGRESS

### Watch VRAM Usage (Real-time)

```bash
watch -n 1 nvidia-smi
```

**Healthy Output:**
```
NVIDIA-SMI 545.23.06    Driver Version: 545.23.06
GPU 0: NVIDIA RTX 4090                  Memory-Usage: 10512MiB / 24576MiB | 42%
```

- 🟢 VRAM usage stays below 80% of total = Good
- 🟡 VRAM usage 80-95% = Monitor closely
- 🔴 VRAM usage >95% = Risk of OOM, slow generation

### Watch Process Output

Each script prints:
```
[case_number/total] case_id (tier/category) - variant
     Prompt: ...
   Generating: ...
     ✅ Saved: filename.mp4 (duration_seconds generation)
```

✅ = Video generated and saved successfully  
❌ = Generation failed (see error message)

### Check Results Files

While a script is running, check intermediate results:

```bash
# List generated videos so far
ls -lh exp2_outputs/LTX-Video/*.mp4

# Check results metadata
cat exp2_outputs/LTX-Video/results.json | jq .summary
```

Expected output:
```json
{
  "total_videos": 24,
  "completed": 12,
  "failed": 0,
  "success_rate": 0.5
}
```

---

## OUTPUT STRUCTURE

After all experiments, you'll have:

```
exp2_outputs/
├── execution_plan.json              # Master plan (cases × models × variants)
│
├── LTX-Video/
│   ├── A01_baseline.mp4             ← Video files
│   ├── A01_scdg_enriched.mp4
│   ├── A02_baseline.mp4
│   ├── ... (24 total for this model)
│   └── results.json                 ← Metadata + success rate
│
├── HunyuanVideo/
│   ├── A01_baseline.mp4
│   ├── A01_scdg_enriched.mp4
│   ├── ... (24 total)
│   └── results.json
│
└── CogVideoX_5B/
    ├── A01_baseline.mp4
    ├── A01_scdg_enriched.mp4
    ├── ... (24 total)
    └── results.json
```

**Total files:** 72 videos + 3 result JSON files + 1 execution plan = 76 files

---

## ERROR HANDLING

### Error: "CUDA out of memory"

**Solution:**
1. Stop current script
2. Run only one model at a time (Plan C)
3. Reduce batch size (not available in these scripts, but built into pipeline)
4. Upgrade GPU or wait for more VRAM

### Error: "Model not found"

**Solution:**
```bash
# Ensure you're logged into Hugging Face
huggingface-cli login

# Then retry:
python exp2_local_ab_ltx.py
```

### Error: "ImportError: No module named 'diffusers'"

**Solution:**
```bash
pip install --upgrade diffusers transformers accelerate torch
```

### Slow Generation (>2 min per video)

**Normal for:**
- CogVideoX-5B with low-end GPU
- First generation (model loading overhead)
- GPU doing other tasks

**Try:**
- Run on dedicated GPU (close other apps)
- Reduce `num_inference_steps` in script (faster but lower quality)
- Use LTX-Video instead (fastest model)

### Video File is Corrupted/Won't Play

**Solution:**
1. Delete the corrupted file: `rm exp2_outputs/Model/case_id_variant.mp4`
2. Rerun script (it will regenerate just that case)
3. Or manually re-generate one case with the runner script

---

## QUALITY NOTES

### Why Videos Might Look Different

Each model has different:
- **Resolution:** LTX (848×480), Hunyuan (1280×720), CogVideoX (1360×768)
- **Duration:** LTX (5s), Hunyuan (5.4s), CogVideoX (21s)
- **Style:** Visual aesthetic depends on training data

This is expected and good—we're testing across diverse model architectures.

### Baseline vs SCDG-Enhanced

**Baseline:** Simple 1-sentence prompt  
Example: `"John throws ball to Mary who catches and throws to David"`

**SCDG-Enhanced:** Detailed cinematic enrichment  
Example: `"John propels a ball toward Mary in a smooth pass, who catches it gracefully and immediately throws it to David in a rapid chain of exchanges [tracking shot, bright outdoor lighting]"`

When scoring, note which version better shows:
- ✓ All actors present and clear
- ✓ Correct spatial/temporal relationships
- ✓ Clear role preservation (who does what)
- ✓ Instrument/object visibility
- ✓ Overall coherence

---

## NEXT STEPS AFTER VIDEOS ARE GENERATED

### 1. Manual Scoring (You Do This)

For each video pair (baseline vs SCDG), rate on 1-5 scale:

**Role Clarity:** How clearly do you see the roles?
- 5 = Perfect, all roles unmistakable
- 4 = Very clear, minor ambiguity
- 3 = Adequate, some confusion
- 2 = Poor, hard to tell who's doing what
- 1 = Terrible, completely lost

**Role Order:** Do actors/recipients/objects appear in right positions/order?
- 5 = Perfect sequence
- 4 = Mostly correct
- 3 = Partially correct
- 2 = Mostly wrong
- 1 = Completely wrong

**Overall Winner:** Which is better?
- ✅ Baseline wins
- 🟡 Tie
- ✅ SCDG wins

### 2. Generate Score Sheet

After manual scoring, create CSV:

```csv
case_id,tier,category,model,baseline_role_clarity,baseline_role_order,scdg_role_clarity,scdg_role_order,winner,notes
A01,A,role-binding,LTX-Video,4,5,5,5,SCDG,"Better pass visualization"
A01,A,role-binding,HunyuanVideo,3,4,4,4,SCDG,"Subtle improvement"
A01,A,role-binding,CogVideoX_5B,4,4,4,4,TIE,"Both very good"
...
```

### 3. Aggregate Results

Summary statistics:
- SCDG win rate per model (goal: >60%)
- Best-performing tiers (roles, multi-event, instrumental)
- Model comparison (which model best preserves roles?)

### 4. Test on Veo3

Use the 10 curated text pairs from the summary document (provided earlier) to manually test Veo3.
Score the same way.

---

## TROUBLESHOOTING CHECKLIST

| Issue | Cause | Solution |
|-------|-------|----------|
| "CUDA out of memory" | GPU doesn't have enough VRAM | Run models sequentially, not in parallel |
| Very slow generation | GPU is underpowered or busy | Close other apps, run on dedicated GPU |
| Videos won't play | Corrupted file or codec issue | Delete and rerun, ensure ffmpeg installed |
| Model download fails | No internet or Hugging Face auth | Check connection, run `huggingface-cli login` |
| Script crashes midway | OOM or hardware issue | Restart and rerun—will skip completed ones |
| Results JSON shows 0 completed | Error in generation | Check console output for error messages |

---

## ESTIMATED TIMELINE

```
T+0:00   Start LTX-Video (exp2_local_ab_ltx.py)
T+0:30   LTX finishes, 24 videos saved
T+0:35   Start Hunyuan (exp2_local_ab_hunyuan.py)
T+1:10   Hunyuan finishes, 48 total videos
T+1:15   Start CogVideoX (exp2_local_ab_cogvideox.py)
T+2:10   CogVideoX finishes, 72 total videos ✅

T+2:10   All videos generated, ready for manual scoring
T+2:30   (Optional) Test Veo3 with curated pairs while scoring
T+3:30   All scoring complete, aggregate results
```

**Total active time:** ~3.5 hours (spread over 1-2 GPU sessions)

---

## COMMANDS REFERENCE

```bash
# Start LTX (fastest)
python exp2_local_ab_ltx.py

# Start HunyuanVideo
python exp2_local_ab_hunyuan.py

# Start CogVideoX
python exp2_local_ab_cogvideox.py

# Monitor GPU
nvidia-smi -l 1

# Check results so far
ls -lh exp2_outputs/*/results.json | xargs head

# Count videos generated
find exp2_outputs -name "*.mp4" | wc -l

# Free up space if needed
du -sh exp2_outputs/
```

---

## Ready to Start?

1. Choose your execution plan (A, B, or C)
2. Open terminal in `~/Desktop/Elashry/scdg_t2v`
3. Run: `python exp2_local_ab_ltx.py` (or your chosen model)
4. Monitor with: `watch -n 1 nvidia-smi`
5. Wait for completion, check results.json
6. Repeat for other models

**You've got this! 🚀**
