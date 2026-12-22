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

### Round 4 — Claude + Gemini author corpora wired in (x4 each)
Command: `python3 cycle4.py --steps 300 --batch 8 --seq 128`
(receipt `cycle4_receipt.json`, seed 20261219, same arch/recipe/
positions as cycle 2; pool-B component hash identical to cycle 2,
single change = added author corpora). Claude 150 blocks (135 train /
15 held, must-rejects 139-147 already excluded) + Gemini batches 3-7
165 blocks (151 train / 14 held per-batch every-10th, 35 must-rejects
already excluded); normalized-hash dedup vs each other and all pool-B
corpora dropped 0. Weights x4 each: author share 26.6% of the
694,458-token pool (claude 14.0% / gemini_new 12.6%, expanded 30.8%,
dr 21.8%, syn 15.8%, exp_old 5.0%), ~1.9 epochs over new unique data
at 307k positions. Base cycle-2 B checkpoint reproduced exactly
(primary 2.0418) and scored on the new held-outs unseen: claude
2.8866 / gemini_new 3.1226 bpc. Cycle-4 result: primary **2.0679
(+0.0261 worse**; synthetic flat 1.8933, Dr regressed again
2.1929->2.2426), but author_mean **3.0046->2.3432 (-0.6614**; claude
2.4299, gemini_new 2.2564), gemini_old 2.5829->2.2297 (-0.3532
transfer), expanded flat 1.7788, mean over all 7 held-outs
**2.3891->2.1557 (-0.2334)**, compile still **0/16** unconstrained.
**Result: KEEP the wiring, do not ship cycle-4 weights over cycle-2
on primary.** At fixed positions the bigger pool dilutes syn/dr
epochs (~3.0->~2.2) and Dr pays again; the old primary metric
(syn+Dr only) no longer covers where the data went -- mean_all7 /
author_mean are the honest breadth metrics now. Next: from-scratch
retrain with positions scaled to the pool (~450 steps) and/or the
queued Dr upweight folded in, then tied+RoPE A/B; grammar mask v3
still the compile-rate lever (bpc gains alone are not compiling).

### Round 5 — ALL Tok author corpora + 600 steps + Dr x8 (bundled)
Command: `python3 cycle5.py --steps 600 --batch 8 --seq 128`
(receipt `cycle5_receipt.json`, seed 20261219, same arch/recipe,
from scratch). Erin 2026-12-21 asked why not training + more rounds
adding whatever makes it better, so this bundles the queued changes
(not a single-change A/B): Claude 150 + Gemini-new 165 + Kimi 50 +
DeepSeek 267 ok + ChatGPT 400 blocks wired in (every-10th held out,
normalized-hash dedup dropped deepseek 4 / chatgpt 2, claude/gemini
counts preserved from cycle 4), weights claude/gemini_new/kimi x4,
deepseek/chatgpt x2, syn5/dr8/exp_old1/expanded x2, gem_old and
selfdistill excluded with reasons in the receipt. Pool 992,249
tokens, 325,712 unique train tokens, 614,400 positions, est. epochs
syn 3.1 / dr 4.95 / expanded 1.24 / authors 1.24-2.48. Bases scored
on all 10 held-outs (cycle-2 primary reproduced 2.0418, cycle-4
2.0679). Cycle-5 result: primary **2.0690** (flat vs cycle 4
+0.0011, +0.0272 vs cycle 2; Dr recovered 2.2426->2.2074 with x8,
synthetic regressed 1.8933->1.9307), author_mean **2.3242**
(-0.1418 vs cycle 4, -0.6135 vs cycle 2; kimi 2.8705, deepseek
1.6935, chatgpt 2.2220, claude 2.4517, gemini_new 2.3833),
mean_all10 **2.2374** (-0.0360 vs cycle 4), compile **0/16**
unconstrained and **0/16** constrained arm C. Expanded regressed
1.7788->1.9048 as its share fell 30.8%->21.6%. **Result: KEEP all
wiring; cycle-5 weights are the breadth candidate, cycle-2 still
wins primary -- ship call is Erin's, nothing pushed.** Breadth bpc
keeps improving while compile stays 0: the binding constraints are
now tokenizer/architecture waste and decoding, not corpus size.

### Round 6 queue — ranked for Tok IDE autocomplete (prep done, no train yet)
Erin 2026-12-21: more special math/optimizations/tricks toward IDE
autocomplete. Separable prep landed with cycle 5 (receipts in repo):
1. **Current-file cache-LM + identifier copy (inference, no retrain).**
   `cycle6_cache_eval.py` on cycle-5 checkpoint: bigram+unigram cache
   from the file prefix, lambda 0.2, suffix NLL/token 2.2653 ->
   **2.0690 (-8.7%)** on 5,807 held-out author tokens. Cheapest big
   win; Tok runtime needs a count table + interpolation, IDE passes
   current file. kNN-LM over hidden states is the stronger version
   (datastore + search in runtime, more work). Identifier whitelist
   already exists in cycle-3 mask (`allowed_names`).
2. **Tok-aware BPE + tied embeddings/RoPE reallocation (retrain).**
   bpe512 was trained on the multi-language corpus ('g_font[',
   'var(--', 'instruction' tokens; match/enum/!io/+= fragmented;
   1.595 chars/token held-out). `cycle6_prep.py` retrained on cycle-5
   train text only: vocab507 1.925, vocab771 **2.058** chars/token
   (header-stripped 771: 2.010 vs current-on-stripped 1.596, +26%
   chars per token = 128-token window sees ~257 vs ~204 chars).
   Operator-aware pre-tokenizer was worse (1.685), dropped. Current
   arch wastes 261,632/1,024,000 params (25.6%) on untied emb+head+
   pos; tied+RoPE exact-1M configs exist: vocab507 L2 d216 mlp620,
   vocab771 L2 d224 mlp496, vocab789 L3 d176 mlp480. model2.py and
   tok_ai_mini_v2.tok already support rope/tied flags + export
   header, so this is a config + tokenizer swap, then A/B vs cycle 5
   at equal positions. Also strip `// author/path.tok` header lines
   (11% of train chars, never occur in IDE code) and `</tok>` closers
   from the pool in the same round -- but that is a second change;
   fold into tokenizer round only if attribution is sacrificed
   knowingly, else A/B it separately.
3. **Grammar/parser-constrained decoding + compile reranking.**
   Cycle-3 mask v2 exists; cycle-5 constrained arm C still 0/16, so
   mask v3 (real Tok parser state, not bracket heuristics) plus
   generate-k + rerank by parse/compile errors is the compile-rate
   lever. Inference cost k forwards; IDE latency budget decides k.
4. **Fill-in-the-middle training.** Autocomplete at a cursor is
   infill, not suffix-only. Needs FIM special tokens (add to new
   tokenizer), pool transform (prefix/suffix/middle spans), FIM
   held-out eval. Literature: FIM training does not hurt L2R.
   Bundle with tokenizer round (same retrain) or A/B after it.
5. **Compile-verified augmentation + rejection self-distillation.**
   `cycle6_augment.py` prototype: identifier rename + constant
   mutation mutants compile **40/40** (rename/mutate/both) on author
   sample; strip expected-output headers, rename to plausible name
   pool (not v0_123) before training. Self-distill harvest needs
   quality filter (uses params, non-constant ret, main calls fn);
   cycle-3 harvest was 2/64 degenerate. Augmentation multiplies
   unique data cheaply; risk is template reinforcement.
6. **Near-dedup / template caps / author balancing / token-weighted
   loss.** Skeleton hash (identifiers/numbers/strings abstracted):
   expanded 583 train blocks = 229 skeletons, largest cluster 66;
   chatgpt 358/337, deepseek 237/224, others ~unique. Capping
   expanded per-skeleton (e.g. <=4) frees share for authors.
   Token-weighted loss (upweight identifiers/operators, downweight
   whitespace/comments) needs weighted CE in model2 backward --
   small change, A/B separately. Author balancing already via
   cycle-5 weights; revisit after template cap.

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

### Round 6 result — Tok BPE + tied/RoPE + FIM + header strip (bundled)
Command: `python3 cycle6.py --steps 600 --batch 8 --seq 128`
(receipt `cycle6_receipt.json`, seed 20261219, vocab771 = 768 BPE
merges trained on stripped cycle-5 train text + 3 FIM specials,
L2 d224 heads7 mlp496 tied+RoPE relu/rms0 = exactly 1,024,000,
half of each batch PSM fill-in-the-middle, `// author/path.tok`
headers + `</tok>` stripped from train pool; same corpus wiring/
weights/held-outs as cycle 5, 614,400 positions; runtime restart
killed the run at ~step 450, resumed from progress pickle, receipt
is the completed 600-step run). Pool 718,936 tokens (cycle 5:
992,249; tokenizer 2.003 chars/token held stripped vs 1.596) so
equal positions = more chars + ~1.38x epochs, part of the gain.
Held bpc: original text mean_all10 **2.2374 -> 1.5841**, primary
2.0690 -> **1.3371**, author_mean 2.3242 -> **1.7673**; stripped
text mean_all10 cycle5 2.1203 -> **1.2237**, primary 2.0753 ->
1.1359, author_mean 2.1960 -> 1.3539. Cache-LM on cycle-6
checkpoint: lambda 0.1 best, suffix NLL/token 1.7892 -> 1.7079
(-4.5%). Compile unconstrained still **0/16** (constrained not
run: cycle-3 mask hardcodes vocab512). **FIM failed its metric:**
teacher-forced middle NLL/token FIM 2.0100 / argmax 0.567 vs
cycle-6 L2R 1.6045 / 0.644 (75 held author blocks; first eval
capped prefix80/suffix60 = seq up to 168 beyond trained seq128,
corrected to prefix<=50/suffix<=40, still worse); greedy FIM
exact 0/48, edit-sim 0.266 vs cycle-5 L2R 0.444. Pre-registered
verdict rule (stripped bpc improves AND FIM beats L2R) therefore
reads REVERT as an FIM autocomplete candidate — but the
tokenizer/tied/RoPE/strip bundle is a large L2R/bpc win and
cycle-6 weights (`weights_medium_cycle6.bin`, gitignored,
load-verified 1,024,000) are the better L2R candidate; ship call
is Erin's, nothing pushed. Next FIM fix candidates: SPM format,
middle-only loss mask, block-aligned FIM spans, longer training,
train seq 256 so IDE prefix+suffix fits the trained length.
