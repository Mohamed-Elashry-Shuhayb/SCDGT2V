# EXP2 — Architecture-Aware Analysis of the SCDG Effect

**Question:** *When and why* does SCDG enrichment help? Does the benefit depend on model
architecture? (Reads `mllm_scores.json`; produced by `exp2_arch_analysis.py`.)

---

## 1. SCDG benefit vs. architecture

| Model | Params | Text encoder | MoE | Baseline | SCDG | Δ |
|-------|-------:|--------------|:---:|---------:|-----:|---:|
| LTX-2 | 22B | T5-XXL | N | 0.515 | 0.844 | **+0.329** |
| CogVideoX-5B | 5B | T5-XXL | N | 0.375 | 0.521 | +0.146 |
| Mochi-1 | 10B | T5-XXL | N | 0.587 | 0.712 | +0.125 |
| Wan2.2-A14B | 14B | umT5-XXL | **Y** | 0.716 | 0.823 | +0.107 |
| Wan2.1-1.3B | 1.3B | umT5-XXL | N | 0.639 | 0.726 | +0.087 |
| Wan2.2-TI2V-5B | 5B | umT5-XXL | N | 0.500 | 0.587 | +0.087 |
| LTX-Video | 2B | T5-XXL | N | 0.571 | 0.628 | +0.057 |
| HunyuanVideo | 13B | **MLLM+CLIP** | N | 0.885 | 0.885 | +0.000 |

## 2. Correlations (Pearson, n=8 — illustrative, not conclusive at this N)

| Relationship | r | Reading |
|--------------|---:|---------|
| Δ vs baseline role-preservation | **−0.54** | SCDG helps **weaker-baseline** models more (ceiling effect) |
| Δ vs parameter count | **+0.61** | **Higher-capacity** models exploit the added structure more |

## 3. Mean SCDG Δ by text encoder

| Text encoder | mean Δ | models |
|--------------|-------:|--------|
| **T5-XXL** | **+0.164** | LTX-2, CogVideoX-5B, Mochi-1, LTX-Video |
| umT5-XXL | +0.094 | Wan2.1/2.2 family |
| MLLM+CLIP | +0.000 | HunyuanVideo |

---

## 4. The mechanistic story (this is what strengthens SCDG)

**SCDG compensates for weak *language-side* compositional parsing.**

- **HunyuanVideo** uses a **multimodal-LLM text encoder** — it already parses "who does what to
  whom" internally, so its *baseline* is highest (0.885) and SCDG adds **nothing** (redundant).
- Models with a **plain T5-XXL** text encoder can't internally resolve role structure as well;
  SCDG's *explicit* structuring fills that gap → **largest gains (+0.164 mean)**.
- **umT5** (Wan family) sits in between (+0.094).
- Independently, **larger denoisers** (LTX-2 22B, Wan2.2-A14B) can *render* the extra structure
  once given it (+r=0.61 with params) — capacity to execute, not just to parse.

**Two-factor model of when SCDG helps:**
> SCDG benefit ≈ (how poorly the text encoder parses composition on its own)
> × (how much denoiser capacity exists to render the clarified structure).
> Peak benefit = standard-T5 encoder + high capacity (LTX-2). No benefit = LLM encoder already
> saturates parsing (Hunyuan).

### Why this matters for the contribution
- **Predictive, not just descriptive:** SCDG is most valuable for the **majority of open T2V
  models** (which use T5/umT5 encoders), and least needed for the few with LLM-grade text
  encoders. That's an actionable design guideline.
- **Reframes the Hunyuan "tie" as confirmation**, not weakness: it's exactly the model whose
  encoder already does what SCDG externalizes.
- **Positions SCDG as a language-side complement** — cheap prompt-level structuring that buys
  weaker-encoder models much of the compositional fidelity that an expensive LLM text encoder
  would otherwise provide.

## 5. Caveats
- n=8; correlations are directional evidence, not significance. Params and encoder type are
  **confounded** (can't fully separate "capacity" from "encoder" here).
- MLLM-encoder group = 1 model (Hunyuan) — the strongest claim ("LLM encoders don't need SCDG")
  rests on a single point; would need more LLM-encoder models (e.g. newer HunyuanVideo / others)
  to confirm.
- Metric still awaiting human validation (Step #2) — see `EXP2_CONCLUSIONS.md`.

## 6. Follow-ups that would harden this
- [ ] After human scoring, recompute Δ on human labels and re-test the two correlations.
- [ ] Add ≥1 more LLM-text-encoder model to de-single-point the MLLM row.
- [ ] Per-tier × architecture: does the encoder effect concentrate in role-binding (A) — the
      most language-dependent tier?
