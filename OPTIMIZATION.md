# tok-ai-mini optimization research + cycle log

Erin 2026-12-19: rounds of optimizing between training/tuning, research
AI hacks/algorithms, optimize the shit out of them. Focus: medium
1,024,000 params exact, Tok-only, CPU (numpy training, Tok inference).

## Where we stand (honest baseline)

- Recipe: Adam (beta2=0.999), no weight decay, cosine LR, grad-norm
  clip 1.0 + elementwise clip, ReLU MLP, learned pos-emb, untied head.
- Data: ~100k unique Tok tokens (synthetic + Dr Useful + Gemini
  low-weight + expansion), pool repeated x3 = 277k tokens. Medium run
  300 steps x batch 8 x seq 128 = 307k token positions, so ~3 epochs
  over unique data. **Data, not params, is the binding constraint.**
- Param waste audit (medium): tok_emb 86k + head 86k = 172k (17%),
  pos_emb 43k (ctx 256 but seq 128: half never trained). Tying +
  RoPE would free ~129k params (12.6%) to reallocate to width/depth
  at the same exact count. Earlier short-run ablations said RoPE/
  SwiGLU/tied/RMSNorm lost at 150 steps on tiny; retest at medium
  scale in cycle round 2 before believing either way.

## Ranked tricks by payoff for 1M Tok-only CPU

### Tier 1 — implemented round 1 (`opt_cycle.py`)
1. **Muon optimizer** on hidden 2D matrices (orthogonalized momentum,
   Newton-Schulz), AdamW on embeddings/head/norms. Reported ~2x
   token efficiency vs AdamW at scale (Moonlight/Kimi K2); biggest
   single lever if it transfers to 1M. Cost: NS iterations on small
   matrices, trivial on CPU at this size.
2. **AdamW done right**: beta2 0.95 (LLM standard; 0.999 is stale),
   decoupled weight decay 0.1 on matrices only. Regularizes the
   many-epoch regime we are in.
3. **WSD schedule** (warmup-stable-decay): stable plateau + decay in
   last 20%. Cosine is welded to total steps; WSD lets us fork/
   continue training when new Tok corpus lands without redesigning
   the schedule. MiniCPM validated on small models; most final gain
   arrives in the decay phase either way.
4. **EMA shadow weights**: free at inference, often beats last
   iterate. Caveat: after a decay phase the gain shrinks (decay
   already did the averaging) — so we *measure* EMA vs raw, keep
   whichever wins held-out.

### Tier 2 — next rounds
5. **More unique Tok data** (expanded corpus worker): data-constrained
   scaling law says up to ~4 epochs repeat is nearly free, gains
   flatten by ~16 epochs. We are at ~3; every new unique program is
   worth more than any optimizer trick. Compile-verified synthetic
   expansion + tok-ui programs is exactly right.
6. **Tied embeddings + RoPE reallocation** at exact 1,024,000:
   free 12.6% params into d/mlp/layers. A/B in round 2.
7. **QK-norm + z-loss**: attention-logit stability at higher LR;
   cheap. Lets Muon LR go higher safely.
8. **Sequence packing / doc-boundary masking**: pool windows currently
   cross program boundaries; masking cross-doc attention (or packing
   with resets) stops teaching "random next program" transitions.
9. **Curriculum**: HF programming pretrain -> Tok finetune (ladder
   `hf` variant already tests this); WSD stable phase makes the
   fork cheap.
10. **Self-distillation / rejection sampling**: generate with medium,
    keep programs that compile with tokc, retrain on them. Compile
    rate is our verifier; this is RFT/STaR for Tok and directly
    optimizes the metric Erin cares about.

### Tier 3 — inference (Tok runtime)
11. **KV cache + fused axpy + int8 weights**: already done in v1/v2
    rounds (55 -> ~1,500 tok/s, int8 argmax-stable). Keep.
12. **Speculative decoding**: micro (128k) drafts, medium verifies.
    Already prototyped trigram draft (1.22 tok/forward). A trained
    micro draft should beat trigram; exact-distribution acceptance.
13. **Grammar-constrained decoding**: mask tokens that cannot lead to
    valid Tok syntax. For a code-only model this is a cheat code for
    compile rate — even a bracket/keyword-state mask helps. Biggest
    compile-rate lever after data.
14. **Min-p + repetition penalty**: already in; keep tuning.

### Explicitly not now
- MoE, GQA/MQA (heads already 4, KV tiny), FlashAttention (seq 128,
  numpy), FP8 (CPU), pruning/distillation to smaller (we *are* the
  small model), longer context (programs are short).

## Cycle protocol (every round)
train -> eval held-out bpc (synthetic/Dr Useful/expansion) + compile
rate -> keep/revert on mean Tok bpc -> log here with seed. Same seed,
same data order across arms; only the trick changes. Seed-and-replay
receipt: seed 20261219, command in each round entry.

## Round log

### Round 1 — Muon + AdamW(beta2 .95, WD .1) + WSD + EMA
Command: `python3 opt_cycle.py --preset micro --steps 150`
(micro proxy while medium ladder run occupies CPU; winner then runs
at medium 300 steps). Result: see `opt_cycle_micro.json`.
**Result: KEEP.** Baseline mean Tok held-out 2.5882 bpc
(synthetic 2.5794 / Dr Useful 2.6998 / expansion 2.4854), train loss
last10 2.772. Optimized **2.3499 bpc** (2.4061 / 2.5374 / 2.1062),
loss last10 2.170 — **delta -0.2383 bpc (-9.2%)** at identical seed/
data/steps. EMA arm 2.729 bpc: REVERT EMA at decay 0.99/150 steps
(too slow, lags the WSD decay — matches the averaging caveat).
Next: run winner at medium 300 steps
(`python3 opt_cycle.py --preset medium --steps 300`) once the ladder
medium baseline finishes, then round 2 = tied+RoPE reallocation.

### Round 2 — expanded corpus A/B on winner recipe + r2 mix + r3 wide
Command: `python3 cycle2.py --steps 300 --batch 8 --seq 128`
(seed 20261219, d204 L2 heads6 ctx256 mlp520 = 1,024,000 asserted,
Muon+AdamW(beta2 .95, WD .1)+WSD, no EMA; receipt
`cycle2_receipt.json`). Arm A r2 mix only (syn5/dr5/exp1/gem0, pool
295,652 tok): primary mean(synthetic, Dr) **2.0758 bpc**
(2.0618 / 2.0897), expanded held-out 2.822, compile 0/16. Arm B =
A + expanded train split x2 (583 blocks, 107,051 unique tok, 42% of
pool 509,754): primary **2.0418** (1.8907 / 2.1929), expanded
1.7756, mean incl. expanded 1.9531 vs 2.3245, compile 0/16.
**Result: KEEP expanded corpus** (delta -0.0340 primary). Caveats:
gain is synthetic-driven, Dr Useful regressed +0.103, expanded
held-out is template-adjacent to train (192 templates/537 programs)
so that drop is absorption not generalization, single seed.
Winner exported `weights_medium_cycle2.bin` (gitignored). Next:
expanded x1 vs x2 / Dr upweight, then tied+RoPE reallocation A/B
(still queued from round 1).

### Round 3 — constrained decoding + Dr-upweight fine-tune probe
Command: `python3 cycle3.py --dr-steps 40 --harvest-per-prompt 8`
(receipt `cycle3_receipt.json`, base = cycle-2 B checkpoint, held-out
reproduced exactly: primary 2.0418). Constrained decoding mask v2
(bracket stack, string/comment state, identifier whitelist of
declared names/keywords/types/builtins -- err/ok are not Tok
builtins, top-level-only fn/struct/enum, no operator/comma after
if/ret, no empty ret, no comma outside parens) + KV-cache stepper
(parity maxdiff 2.9e-6; sandbox reference BLAS ~0.8 GFLOPS makes
full-forward generation ~1.4 s/batch-token). Arms, 8 prompts x 2
seeds temp 0.8: A unconstrained 0/16, B mask 0/16, C mask +
stop-balanced + scaffold repair (bracket/string close, default ret,
stub main -- tokc requires main, fn prompts have none) 0/16.
Rejection harvest under C, 64 fresh seeds: **2/64 unique compiles
(3.1%)**, both degenerate (constant ret / unused variable) --
self-distillation prep proven mechanically, data not yet useful;
needs a quality filter (uses params, non-constant ret, main calls
the fn) and a stronger grammar mask (remaining errors are line-2
syntax inside calls/conditions). Corpus: `corpus-tok-selfdistill/`
(2 programs, not trained on).
Dr-upweight fine-tune A/B (40 steps x 8 x 128, half LR, fresh
optimizer, from cycle-2 B): control pool-B primary 2.0418 ->
2.0663, dr10 (dr x10) -> 2.0533. Dr10 beats control primary
-0.0130 and Dr held-out -0.0452 (2.1910, back to base 2.1929), but
**both arms worse than base**: continued training after WSD decay
hurts. Verdict: dr upweight direction KEEP for the next
from-scratch mix, fine-tune continuation REVERT, cycle-3 weights
not shipped as winner. Next: from-scratch 300-step retrain with
dr10 mix (Joel's box CPU/OpenBLAS 83.6 GFLOPS model-size vs
HD 4600 GL 19.8 -- GPU trainer not worth it; future i7 training
box still needs a drive, Toshiba rescue parked), tied+RoPE A/B
still queued, grammar mask v3 + harvest quality filter.

## Sources
- Muon: Keller Jordan et al. 2024; Moonlight/Kimi K2 scale results,
  summarized https://llm-primer.pages.dev/en/training/weight-update-and-optimizers/
- WSD: MiniCPM (Hu et al. 2024), same summary; WSD vs cosine and
  decay-phase gains https://fezcode.com/blog/series/how-llms-work/pretraining-run/
- Data-constrained scaling: Muennighoff et al., NeurIPS 2023 / JMLR
  2025, https://www.jmlr.org/papers/volume26/24-1000/24-1000.pdf
  (up to 4 epochs ~free, flattening by ~16)
- EMA/checkpoint averaging caveats:
  https://ml.co.ke/posts/decay-already-did-the-averaging/
- Speculative decoding / KV cache / quantization:
  https://www.scratchllm.com/learn/inference
- Sample-efficient small LM recipe (QK-norm, NorMuon, EMA, WSD):
  IMU-1, http://arxiv.cnoctave.top/pdf/2602.02522
