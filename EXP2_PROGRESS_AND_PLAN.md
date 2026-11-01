# EXP2 — Progress & Resume Plan

**Experiment:** Local multi-model A/B test of SCDG-enriched vs baseline prompts for text-to-video.
**Design:** 12 test cases (Tiers A/B/C) × 2 variants (`baseline`, `scdg_enriched`) = **24 videos per model**.
**Last updated:** 2026-06-26 (regenerate counts with the status command below).

> Expanded from the original 3 models to **8 models** covering every open-source family in scope:
> Wan 2.1 & 2.2, HunyuanVideo, LTX-Video + LTX-2, CogVideoX, Mochi-1.

---

## 1. Current status (8 models / 192 videos target)

| # | Model | Output dir | Status |
|---|-------|-----------|--------|
| 1 | LTX-Video | `exp2_outputs/LTX-Video/` | ✅ 24/24 |
| 2 | HunyuanVideo (13B) | `exp2_outputs/HunyuanVideo/` | ✅ 24/24 |
| 3 | CogVideoX-5B | `exp2_outputs/CogVideoX_5B/` | ✅ 24/24 (MP4) |
| 4 | Mochi-1 | `exp2_outputs/Mochi/` | ✅ 24/24 |
| 5 | Wan2.1-T2V-1.3B | `exp2_outputs/Wan2.1-1.3B/` | ✅ 24/24 |
| 6 | Wan2.2-TI2V-5B | `exp2_outputs/Wan2.2-TI2V-5B/` | ✅ 24/24 |
| 7 | Wan2.2-T2V-A14B (MoE 27B) | `exp2_outputs/Wan2.2-A14B/` | ✅ 24/24 |
| 8 | LTX-2 (22B, video+audio) | `exp2_outputs/LTX-2/` | ✅ 24/24 |

> ✅ **GENERATION COMPLETE — 192/192 videos across 8 models.** Survived multiple machine
> restarts via resume logic. Next phase: scoring + automated metric (see §6).
>
> **NOTE:** Do NOT run two master runners at once. Two LTX-2 (2×22B) instances caused
> OOM kills and one video took 5.6 h from contention. Run LTX-2 **solo**:
> `setsid bash -c 'python3 exp2_local_ab_ltx2.py >> exp2_ltx2.log 2>&1' </dev/null & disown`

**Check live counts anytime:**
```bash
cd ~/Desktop/Elashry/scdg_t2v
for d in LTX-Video HunyuanVideo CogVideoX_5B Mochi Wan2.1-1.3B Wan2.2-TI2V-5B Wan2.2-A14B LTX-2; do
  echo "$d: $(ls exp2_outputs/$d/*.mp4 2>/dev/null | grep -v smoke | wc -l)/24"
done
```

---

## 2. How generation is orchestrated

A single master runner generates the remaining models sequentially, **resume-safe**
(skips any `*_<variant>.mp4` that already exists):

- **`run_exp2_remaining.sh`** → runs `Wan2.1-1.3B → Wan2.2-TI2V-5B → Wan2.2-A14B → LTX-2`
  - Wan variants use `exp2_local_ab_wan.py` with env var `WAN_MODEL=<key>`
  - LTX-2 uses `exp2_local_ab_ltx2.py`

**Is it running?**
```bash
pgrep -af run_exp2_remaining.sh          # master alive?
ps -C python3 -o pid,cmd | grep exp2     # which model on GPU
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
tail -f exp2_master.log                  # overall progress
```

**Per-model logs:** `exp2_wan_2.1-1.3B.log`, `exp2_wan_2.2-TI2V-5B.log`,
`exp2_wan_2.2-A14B.log`, `exp2_ltx2.log` (also `exp2_mochi_resume.log`, `exp2_cogvideox.log`, etc.).

---

## 3. Resume from another device / after a reboot

Everything is resume-safe. To continue generation:

```bash
cd ~/Desktop/Elashry/scdg_t2v
source venv/bin/activate

# (Optional) make sure nothing is already running on the GPU:
pgrep -af "exp2_local_ab|run_exp2_remaining"; nvidia-smi

# Relaunch the whole remaining chain (skips completed videos automatically):
setsid bash run_exp2_remaining.sh > exp2_master.log 2>&1 < /dev/null & disown
```

To run a **single** model on its own (also resume-safe):
```bash
WAN_MODEL=2.2-TI2V-5B python3 exp2_local_ab_wan.py   # or 2.1-1.3B / 2.2-A14B
python3 exp2_local_ab_ltx2.py                        # LTX-2
python3 exp2_local_ab_mochi.py                       # Mochi (already done)
```

### Launch gotchas learned (important)
- **Always detach with `setsid ... < /dev/null & disown`.** Plain `nohup ... &` children
  were getting reaped when the launching shell exited.
- **Only one downloader per HF repo.** A leftover `snapshot_download` of the same repo
  deadlocks the run on the HF cache lock (symptom: stuck at `Fetching N files: 0%`).
  Fix: `kill` stray downloads, `find ~/.cache/huggingface -name "*.lock" -delete`.
- **`pgrep -f "exp2_local_ab_mochi"` false-matches** your own check commands / stale shell
  snapshots. Verify with `ps -C python3 -o pid,cmd | grep exp2` instead.

---

## 4. Environment

- **GPU:** NVIDIA GB10 (Grace-Blackwell, ~128 GB unified memory). CUDA 13.0, driver 580.142.
- **venv:** `./venv` (Python 3.12). `diffusers==0.38.0`, plus `av` (PyAV, installed for LTX-2 export).
- **Models cached in:** `~/.cache/huggingface/hub/` (all 8 already downloaded).
- **Key insight:** on GB10 unified memory, `enable_model_cpu_offload()` is *counterproductive*
  for small/medium models (shuffles weights each step). Wan script keeps everything resident
  on CUDA except the 27B A14B MoE.

### Approx per-video timing (this GPU)
| Model | settings | ~time/video |
|-------|----------|-------------|
| LTX-Video | 832×480, 121f, 40 steps | ~1 min |
| CogVideoX-5B | 30 steps, 49f | ~6 min |
| HunyuanVideo | 480×640, 61f, 25 steps (reduced) | ~7 min |
| Mochi-1 | 848×480, 37f, 30 steps | ~8–11 min |
| Wan2.1-1.3B | 832×480, 81f, 30 steps | ~16 min |
| Wan2.2-TI2V-5B | 832×480, 81f, 30 steps | TBD (bigger) |
| Wan2.2-A14B | 480×832, 81f, ~16 steps + offload | slow (27B MoE) |
| LTX-2 | 768×512, 97f, 30 steps | slow (22B, +audio) |

Decision on file: **keep current quality, let it run** (~1–2 days total). To speed up the
heavy models, reduce `num_frames` (81→49) / steps in `exp2_local_ab_wan.py` / `exp2_local_ab_ltx2.py`.

---

## 5. Key files

**Generators (one per model):**
- `exp2_local_ab_ltx.py` — LTX-Video. *Defines the shared `TEST_CASES` imported by the others.*
- `exp2_local_ab_hunyuan.py` — HunyuanVideo (repo `hunyuanvideo-community/HunyuanVideo`, reduced settings).
- `exp2_local_ab_cogvideox.py` — CogVideoX-5B (saves MP4 directly; has resume skip).
- `exp2_local_ab_mochi.py` — Mochi-1 (`genmo/mochi-1-preview`, resume skip).
- `exp2_local_ab_wan.py` — Wan 2.1/2.2 via `MODEL_MAP` + `WAN_MODEL` env (resume skip).
- `exp2_local_ab_ltx2.py` — LTX-2 (`Lightricks/LTX-2`, video+audio via `encode_video`, resume skip).

**Orchestration:** `run_exp2_remaining.sh` (current master).
*(Deprecated: `run_exp2_wan_queue.sh`, `run_exp2_ltx2_after.sh` — replaced by the master.)*

**Scoring/aggregation:** `exp2_score_aggregator.py`, template at `exp2_outputs/scores_template.csv`.

---

## 5b. Evaluation phase — status (updated)

| Step | Status | Artifact |
|------|--------|----------|
| #1 MLLM role-preservation metric (Qwen2.5-VL, SRPS replacement) | ✅ done | `exp2_mllm_scorer.py`, `exp2_outputs/mllm_scores.json` |
| #3 VBench-aligned quality control (CLIP+DINOv2+flow) | ✅ done | `exp2_vbench_quality.py`, `exp2_outputs/vbench_quality.json` |
| Results writeup + per-tier breakdown | ✅ done | `EXP2_MLLM_RESULTS.md` |
| Consolidated conclusions | ✅ done | `EXP2_CONCLUSIONS.md` |
| #2 Human-validation subset (calibration) | ⬜ pending | — |

**Headline:** SCDG improves role preservation on 7/8 models (overall Δ +0.108; Tier C +0.203)
**with no quality cost** (consistency/flicker deltas within ±0.04). Caveat: MLLM metric not yet
human-validated (deltas trustworthy, absolutes likely inflated). Full detail + threats in
`EXP2_CONCLUSIONS.md`.

**Re-run evaluation:**
```bash
python exp2_mllm_scorer.py          # role preservation (Qwen2.5-VL, downloads ~16GB once)
python exp2_vbench_quality.py       # quality control
# add --smoke to either for a 1-video sanity check
```

## 6. Remaining work after generation finishes

1. **Extend the scoring template** to all 8 models (currently 3). The model list lives in
   `exp2_score_aggregator.py` (`--template`).
2. **Manual scoring** — watch each `baseline` vs `scdg_enriched` pair, fill
   `exp2_outputs/scores.csv` with: `case_id,tier,category,model,baseline_role_clarity,
   baseline_role_order,scdg_role_clarity,scdg_role_order,winner,notes` (1–5 scales;
   winner ∈ {baseline, scdg, tie}). Human scoring is intentional (SRPS metric was unreliable in EXP4).
3. **Aggregate:** `python exp2_score_aggregator.py` → win-rates by model/tier/category.
4. **Interpret:** SCDG wins >60% = success; 40–60% = mixed; <40% = hypothesis rejected
   (see `EXP2_LAUNCH_GUIDE.md`).

A quick side-by-side HTML viewer can be generated to speed up scoring 36+ pairs/model — ask for it.

---

## 7. TL;DR for resuming

```bash
cd ~/Desktop/Elashry/scdg_t2v && source venv/bin/activate
# 1. status
for d in LTX-Video HunyuanVideo CogVideoX_5B Mochi Wan2.1-1.3B Wan2.2-TI2V-5B Wan2.2-A14B LTX-2; do
  echo "$d: $(ls exp2_outputs/$d/*.mp4 2>/dev/null | grep -v smoke | wc -l)/24"; done
# 2. if generation not running, resume the chain (resume-safe):
pgrep -f run_exp2_remaining.sh || (setsid bash run_exp2_remaining.sh > exp2_master.log 2>&1 < /dev/null & disown)
```
