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

### Cycle 7 prep — FIM fixes prototyped (SPM + middle-only + block-aligned), grammar-mask-v3

Local only, no long training (Erin's AIO busy), nothing pushed,
weights untouched. Code `cycle7_prep.py` + `tests/test_cycle7_prep.py`
(6 tests) + receipt `cycle7_prep_receipt.json`; `model2.py` gained
optional per-position `loss_weights` in forward/backward (None =
old plain mean, unit-tested identical loss+grads; masked grad
finite-difference checked).

Diagnosis of cycle-6 FIM failure (middle NLL 2.0100 vs L2R 1.6045),
three compounding causes: (1) loss dilution — middle is 12-43 of
128 FIM-row targets, so ~78% of FIM-row loss taught predicting the
already-given prefix/suffix; (2) PSM order puts the prefix tail
(cursor context, most predictive) a whole suffix away from the
middle in RoPE distance; (3) random token cuts practise mid-line
fragments, not cursor-in-a-block infill. Fixes prototyped:
SPM order (`<fim_suf>` suffix `<fim_pre>` prefix `<fim_mid>` middle
doc-sep, same specials/vocab), middle-only loss mask (weight 1 on
middle+doc-sep targets, L2R rows all-1, normalised by weight sum),
block-aligned spans (middle = whole lines, brace depth equal at
both cuts; fallback line -> any, tier reported). Tokenizer trap
found by the tests: vocab771 BPE merges newline+indent into one
whitespace piece (`"\n  "`), so line-start = code token after a
whitespace-with-newline piece; a naive `endswith("\n")` check
silently degenerates to random cuts. On 400 real pool spans
(seq128 geometry): block 388 / line 7 / any 5.

Teacher-forced eval on cycle-6 weights, identical 75-block
protocol (reproduces PSM 2.0100 / L2R 1.6045 exactly): **SPM
zero-shot 1.7708, argmax 0.6168** — a format the model never
trained on already beats trained PSM by 0.24 NLL/token, still
behind L2R 1.6045. Format order is a real lever; suffix
conditioning still not net-positive until trained properly.

Smoke fine-tunes from cycle-6 weights (24 steps/bundle, batch8
seq128, params discarded): at Adam LR 1e-3/Muon 0.01 fresh
optimizer, both bundles got worse (old PSM 2.0100->2.0439, new
SPM 1.7708->1.8908) -- too hot for fine-tuning, not evidence
about the bundle. At 10x gentler LR (1e-4/0.001): old PSM
1.9979 / SPM 1.7644 / L2R 1.5970; new SPM 1.7685 / L2R 1.6002
(block tier 93/96 FIM rows). Movements are ~0.01 NLL, i.e.
inconclusive at 24 steps; plumbing verified (tiers, masked loss,
no NaN, no harm at sane LR). The zero-shot SPM gap above is the
prep's actual signal.

Pre-register before any cycle-7 train: (a) seq256 (ctx already
256) — equal positions vs cycle 6 is batch8/seq256/300 steps or
batch4/seq256/600, do not silently double budget; (b) with
middle-only mask at fim_frac 0.5, FIM is only ~18% of weighted
loss mass at seq128 (~28/(128+28) per row pair; less at seq256
unless middle length scales) — decide fim_frac 0.5 vs 0.75 and
middle length range up front; (c) verdict rule: SPM middle NLL <
same-checkpoint L2R middle NLL on the 75-block protocol AND
stripped bpc not worse than cycle 6 by more than a stated margin.
From-scratch vs fine-tune-from-cycle6 also to decide: fine-tune
inherits PSM habits (smoke above), from-scratch is the clean read
but costs the full run.

Grammar-mask-v3 prototype (queue item 3): `grammar_mask_v3(prefix,
bpe)` in `cycle7_prep.py` ports cycle-3 mask v2 to vocab771 by
running `cycle3.piece_ok` over FimBPE pieces, plus explicit ban of
FIM specials 768-770 and doc-sep — needed because piece_ok's
in-string/in-comment early return allows specials there and
doc-sep almost everywhere (verified). Allowed counts on sample
prefixes: 604/771 after `fn main() !io {`, 78/771 after `ret `,
751/771 inside a string; ~2-8ms per mask build in Python (771
piece_ok calls) — fine for generate-k reranking, cache by prefix
state if used per-token in the IDE. Not yet wired into a
constrained-compile arm on cycle-6 weights; that is the next
cheap step (16 jobs, mask+repair, compare vs 0/16 unconstrained).

### Quantization eval — post-hoc, cycle-6 weights (2026-12-22)
Erin sent a Medium piece on quantization+distillation, asked
what's useful. Tested no-retrain rounding of cycle-6 weights
(`quantize_eval.py`, receipt `quantize_receipt.json`, tests
`tests/test_quantize.py` 4/4): 2-D matrices only, biases/norms
stay float32, symmetric scales, held-out stripped streams capped
8,192 tokens each (identical windows per variant; fp32 capped
mean_all10 1.2237 = receipt stripped number, so cap is not
distorting).

| variant | file est. | mean bpc | delta |
|---|---|---|---|
| fp32 | 4,104,747 | 1.2237 | — |
| int8 per-tensor | 1,049,199 | 1.2250 | +0.0013 |
| int8 per-channel | 1,065,175 | 1.2236 | -0.0001 (free) |
| int4 per-tensor | 539,935 | 1.3570 | +0.1333 |
| int4 per-channel | 555,911 | 1.2633 | +0.0396 (~3%) |
| int2 per-channel | 301,279 | 3.5234 | +2.30 (destroyed) |
| 1-bit per-channel | 173,963 | 2.8460 | +1.62 (destroyed) |

Verdict: **int8 per-channel is the shipping format** — 3.85x
smaller, zero measured loss; ideal for embedding in Tok IDE.
int4 per-channel is a real option if size ever binds harder
(7.4x, ~3% bpc cost). The article's 32x 1-bit headline does
NOT transfer post-hoc: 1-bit/int2 rounding destroys a model
this small (needs quantization-aware training, not rounding).
Compute stays float32 after dequant-on-load (forward ~2,000
tok/s seq128 both ways, dequant ~4ms), so no speed gain until
the Tok runtime grows int8 kernels — win is size/load only.
Distillation note: author-AI corpus is already text-form
teacher->student; true soft-target distillation is a later
cycle (train 10,240k rung on AIO, distill into 1,024k), not now.

### Grammar-mask-v3 constrained-compile arm — cycle-6 weights (2026-12-22)

Local only, cheap CPU, no training, nothing pushed, weights
untouched (md5 `139f3db2…ad46` before/after, asserted in-script).
Code `grammar_mask_eval.py`, receipt `grammar_mask_v3_receipt.json`
(all 48 programs + tokc error tails), tests
`tests/test_grammar_mask_eval.py` 4/4 (+ cycle7-prep 6/6 re-run).
Same 16 jobs as the cycle-6 baseline (8 prompts x seeds
100+10*pi+s, 80 tokens, temp 0.8/topk40/topp0.95/rep1.15, tokc
x86_64). Arms: A unconstrained paired re-run (baseline receipt
0/16 was float64 generate2; A is float32, cycle-3 sampler — same
settings, not bit-identical RNG), B mask-v3 per token, C mask-v3 +
stop-when-balanced. Every program compiled raw and after
cycle-3 `repair` (scaffold: close brackets/string, default ret,
stub main), so mask / early-stop / scaffold effects separate.
Cycle-6 rope+tied cannot use cycle-3 KV step (flags=0 only);
generation batches each prompt's 2 seeds through full forward.

| arm | raw | +repair | gen s |
|---|---|---|---|
| A unconstrained | 0/16 | 0/16 | 53.8 |
| B mask-v3 | 0/16 | 0/16 | 72.6 |
| C mask-v3 + stop-balanced | 0/16 | **1/16** | 47.6 |

Verdict: **mask-v3 alone does not move compile rate** (0/16 =
baseline). The only compile is C+repair, seed 110 `square`: stopped
at 26 tokens, body `if (x+1) > 0 { ret -1 } ret -1`, repair added
the stub main — compiles, semantically degenerate (constant -1),
n=16 so 1/16 is within noise of 0. Scaffold, not model skill.

What the mask does do: FIM-special/doc-sep emissions 4 (A) -> 0
(B/C), masked fallbacks 0/2258 calls, undeclared-name failures
after repair 5 (A) -> 0 (B). What it does not do: syntax. All 16
B-raw failures are tokc parse errors (`expected ')', got 24`,
`unexpected '!='`, `expected '{', got 'fasudwidffix'`…); C+repair
failures 13 parse / 1 alloc-form / 1 undeclared of 15. Root cause
is selectivity: allowed pieces mean 531, median 605 of 771 (78%),
min 76 — bracket/operator/identifier heuristics pass most of the
vocab, and the partial-declaration loophole (a name being spelled
may later close with `:=`) lets gibberish identifiers through.
Early stop is the one clear lever: C stopped balanced on 5/16
(9-26 tokens); B with identical seeds ran past the closed fn into
garbage (`fn (x:i64) -> !i64 {…`) on the winning seed — C's
program is a prefix of B's on 16/16. Next compile lever is a real
parser-state mask (v4) and/or generate-k + compile reranking, not
more heuristics of this kind; queue item 3 stays open in that form.

Mask latency, 2,258 calls as shipped (re-runs `_init_pieces` per
call): mean 5.8ms, median 3.81ms, p95 23.7ms, max 69.1ms.
Re-profiled on stored prefixes, medians 1.5-7.8ms varying by
prefix state, not length — p95 tail is likely sandbox contention
(other lanes running), not mask cost; median ~4ms/token is the
honest planning number, cacheable by prefix state in the IDE.

### Cycle 7 pre-registration — finalised defaults (no train yet)

Decisions the prep section left open, defaulted here so the run
needs only Erin's go + a free box; change any before launch, not
after seeing results. (a) Budget: equal positions to cycle 6
(614,400) at seq256 = batch4 x 600 steps (keeps step count /
optimizer schedule shape; batch8 x 300 is the alternative).
(b) FIM share: fim_frac 0.75 with middle-only loss and middle
12-43 tokens scaled x2 at seq256 (24-86), so FIM is ~35-40% of
weighted loss mass instead of ~18%; L2R rows keep the bpc anchor.
(c) Format/bundle: SPM + middle-only + block-aligned (prep bundle),
from scratch (fine-tune inherits PSM habits; smoke was
inconclusive), same corpus wiring/held-outs/seed as cycle 6,
vocab771, exact 1,024,000. (d) Verdict rule: KEEP iff SPM middle
NLL < same-checkpoint L2R middle NLL on the 75-block protocol
AND stripped mean_all10 bpc <= cycle-6 1.2237 + 0.02 margin;
else REVERT to cycle 6 as L2R candidate. (e) Compile eval in the
same run: arm C protocol above (mask-v3 + stop + repair labelled
scaffold) vs 0/16 baseline, plus generate-k rerank only if k and
latency budget are stated before generation. Train/ship call is
Erin's; AIO busy with rust training, nothing started.

### Fast trainer pieces (2026-12-22, Erin: build them)
Local only, nothing pushed. Shared `fasttrain.py` in tok-ai-model
+ rust-ai-mini (identical), wired into `cycle6.py` and
`train_rust.py`; tests `tests/test_fasttrain.py` 7/7 both repos.

Profile (sandbox, contended by other lanes, batch8 seq128):
forward ~1.57s, backward ~3.31s, Muon Newton-Schulz ~3.14s —
NS was ~39% of step, running float64. Fixes: NS now float32
(max-abs diff vs fp64 3.7e-05 on real grads; Muon reference is
bf16/fp32) and RoPE tables float32 (fp64 tables promoted rope
math). Softmax/logits GEMM is inside forward/backward shares.

Built:
- Larger batch: `--batch` even >=2 validated; `--lr-scale
  sqrt|linear|none` vs tuned batch8 (sqrt default, cap 4x;
  batch32 -> LR x2 sqrt). Baseline batch8 unchanged (scale 1.0).
- Batch prefetch: `--prefetch 2` producer thread, deterministic
  (same RNG order as inline, test-verified). Caveat: checkpoint
  rng_state is up to depth batches ahead, so exact-resume
  reproducibility wants `--prefetch 0`.
- Sequence packing: `pack_sequences` for doc-list corpora
  (phase-2 public data); current stream sampling is already
  implicit packing, no padding waste to reclaim there.
- Cadence: `--log-every` / `--ckpt-every` options both trainers;
  rust `run_aio.sh` env BATCH/LOG_EVERY/CKPT_EVERY/LR_SCALE.
- Threads: run_aio.sh exports OPENBLAS/OMP/MKL_NUM_THREADS=4
  (AIO i5-4590S physical cores) before numpy import.

Smoke (sandbox synthetic, contended): batch8 loss
6.712->6.535->6.205->5.736 over 4 steps, 175 tok/s; batch32
1 step loss 6.711 (same init), 231 tok/s (+32% tok/s sandbox).
Expected AIO: NS fp32 + batch32 should cut step time
materially vs 0.58s/step batch8 fp64-NS baseline; exact number
needs on-box run (OpenBLAS there vs sandbox BLAS here).

Next AIO run (AFTER current rust resume-to-12000 finishes and
Erin pulls; do NOT pull mid-train, bash reads run_aio.sh):
  BATCH=32 STEPS=3000 ./run_aio.sh train
  # 3000 steps x batch32 = 4x tokens of old 3000x8; for equal
  # tokens to a 12000x8 run use STEPS=3000 BATCH=32.

### Training-speed article eval — mixed precision / grad accum / ZeRO (2026-12-22)
Erin sent MachineLearningMastery "3 Ways to Speed Up Model
Training Without More GPUs" (mixed precision, gradient
accumulation, ZeRO offloading + data-pipeline/profile bonus).
All three are GPU-memory techniques; tested cheap in sandbox
(numpy 1.26.4, contended shared CPU, ~2-6 GFLOPS vs AIO
OpenBLAS 83.6 GFLOPS model-shape — ratios transfer, absolutes
do not; rerun on AIO for shipping numbers).

1. **Mixed precision: anti-win on CPU numpy.** Representative
   cycle-6 matmuls (1024x224 @ 224x672 etc): fp32 104-129ms,
   fp16 1012-2103ms (**~10-16x slower** — numpy CPU has no
   fp16 BLAS, it emulates/upcasts), fp64 ~same as fp32 here.
   bf16 not even available (no ml_dtypes). fp16-stored +
   cast-to-fp32 per matmul = 57.2ms vs 56.4ms fp32 direct:
   no gain, just precision loss. The article's 1.5-2x needs
   GPU tensor cores; i5-4590S Haswell has none (AVX2 fp32 is
   already our fast path). Keep fp32 training; int8 is for
   inference shipping (above), not training.
2. **Gradient accumulation: no speed, only memory.** We are
   not memory-bound: batch64 seq128 activations are trivial
   vs 10GB. Real fwd+bwd tok/s sandbox, seq128: batch8 380,
   batch16 270, batch32 316, batch64 402 (noisy/contended,
   flat within noise) — bigger batch does not buy throughput
   at these shapes, and accumulation is strictly batch-N
   with extra gradient-buffer adds. One real lever hiding
   here: optimizer pass (Muon Newton-Schulz hidden + Adam
   rest) is a fixed per-step cost (~1.15s proxy sandbox vs
   2.7s batch8 step; AIO total step 0.58s so ratio differs
   there). Fewer, larger steps amortise it — but that trades
   update count/LR schedule, a convergence decision, not a
   free speedup. If AIO profiling shows optimizer >~25% of
   step, try batch16 + LR retune as an A/B, not accum.
3. **ZeRO/offload: irrelevant at our scale.** 1M params:
   params+grads+Adam m/v ~16MB (+Muon momentum ~4MB). 10M
   rung: ~164MB (+41MB). AIO has 10GB. Sharding across
   devices we don't have solves a problem three orders of
   magnitude away. Gradient checkpointing likewise: trades
   compute for memory we are not short of — pure slowdown.
4. **Data pipeline: already free.** Batch sampling from
   token stream: 0.02ms batch8 / 0.10ms batch64 (stack) vs
   seconds per step. No workers/prefetch needed; corpus is
   pre-encoded arrays in RAM. Profiling bonus tip is the
   one that transfers: on AIO, split step time fwd/bwd vs
   optimizer vs checkpoint I/O before optimising anything.

What actually speeds AIO training, ranked: (a) keep fp32 +
OpenBLAS (already), verify OPENBLAS_NUM_THREADS=4 on box
(sandbox thread scaling flat 1/2/4 at 56-63ms — BLAS there
is not the AIO's); (b) profile optimizer share, batch16 A/B
only if it binds; (c) seq256 geometry decisions are budget
decisions (cycle-7 pre-register), not speed; (d) the real
multiplier remains the AIO itself (~7x sandbox) and, later,
a Tok/C trainer with int8/fp32 kernels if numpy overhead
ever binds. No code changes from this article.

### Parser-state mask v4 + generate-k rerank — cycle-6 weights (2026-12-22)

Local only, smoke-scale, no training, nothing pushed, weights
untouched (md5 `139f3db2…ad46` asserted before/after). Code
`parser_mask_v4.py` + `rerank_eval.py`, receipt
`rerank_v4_receipt.json` (all 64 candidates + tokc error tails),
tests `tests/test_parser_mask_v4.py` 5/5 +
`tests/test_rerank_eval.py` 2/2 (+ grammar-mask-eval 4/4 re-run;
no pytest in sandbox, test functions run directly).

**Mask v4** replaces v3's bracket/operator heuristics with a
subset Tok recursive-descent parser as a valid-prefix oracle:
piece allowed iff prefix+piece is a prefix of some program in the
grammar, final lexeme allowed partial (`re`->`ret`, `:`->`:=`,
unterminated string) via completion expansion. State beyond
syntax: declared-name whitelist with new identifiers only in
declaration positions (closes v3's gibberish-decl loophole in
expression position), brace/paren/bracket context via the grammar
itself, fn return kind/type (empty `ret` in value fn, `ret true`
in i64 fn banned), `!io` effect (print/readfile/nargs banned in
pure fns), callable names (`a()` on an i64 param banned), builtin
arity, and generation-only escape-hatch bans found by smoke
generation: no new `//` comments (model hides in comments,
closers swallowed, never balances), must exit an existing
comment, string cap 24 chars before a closing quote is forced,
no `//` completion for a trailing `/` (that dead end caused
11 masked fallbacks in an intermediate run; final run 0).
Grammar validation: 263/279 corpus .tok files parse (claude +
deepseek + dr-useful; the 16 rejects are 14 `use`-include callers
whose included names are unknown in-file, 1 must-reject
missing-!io, 1 must-reject `!!T`); 5,414/5,418 char-truncation
prefixes of valid files are valid prefixes (4 fails are
forward-referenced mutual-recursion calls, banned during
generation by design). Invalid prefix falls back to v3 mask
(don't freeze). Selectivity on generation prefixes (3,755 calls):
v4 allowed mean 216 / median 103 of 771 vs v3 on the same
prefixes mean 422 / median 599 (v3 receipt mean was 531 on its
own prefixes). At statement start v4 still allows ~560 (any
identifier is a potential `name :=`; v4 then forces `:=`).
Latency is the cost: v4 median 122ms/call in the final run
(mean 177ms, p95 495ms) under heavy sandbox contention from
other lanes; an earlier less-contended run measured median
~60ms. Either way ~15-30x v3's ~4ms median — fine for
generate-k reranking, needs prefix-state caching / a Tok-side
port before per-token IDE use.

**Arm D (v4 + stop-balanced, paired seeds = arm C jobs, 16):**
raw **1/16**, +repair **2/16**, stopped balanced 5/16, fallbacks
0, specials 0. Baselines (grammar_mask_v3_receipt): A
unconstrained 0/16 raw 0/16 repair, B v3 0/16 0/16, C v3+stop
0/16 raw 1/16 repair. Two intermediate v4 runs (before the
comment-completion fix) also read 1/16 raw, 3/16 repair — the
raw-compile gain over v3 is consistent but n=16, so 1-2 programs
is not a proven rate change. The one raw compile is degenerate
(`a:=136380` in main, Point unused); repair compiles are mostly
constant-return bodies. Scaffold/semantics caveat stands.

**Generate-k rerank** (same pool: k=8/prompt = 2 paired + 5 extra
sampled seeds 300+10*pi+s + 1 greedy, all v4+stop, 80 tokens;
selections per prompt, n=8 prompts):

| selection | raw | +repair |
|---|---|---|
| first candidate | 1/8 | 2/8 |
| greedy | 0/8 | 4/8 |
| model score (mean logprob) | 1/8 | 5/8 |
| compile-oracle (raw or repair) | 2/8 | 6/8 |
| pass@8 (any candidate) | 2/8 prompts | 6/8 prompts |

Pool: 3/64 raw, 14/64 +repair; stopped balanced 26/64.
Model-score reranking beats first/greedy on repair compiles
without a verifier; the compile oracle adds 1 prompt over
model-score (both raw and repair) — in the IDE tokc is available,
so oracle is deployable there at k compiles of latency, but it
measures verifier+model, not model alone. Honest limits: prompts
count/greet never compile in any candidate (0/16 pool each);
remaining pool repair failures are parse 20, type mismatch 8,
undeclared 6 — v4 is syntax+name+effect state, not a type
checker (float literals in i64 exprs, `ok()` outside !T context,
missing-ret-on-all-paths, char-literal length all still pass).
Next compile levers, in order: (1) simple type state in the mask
(literal/operand types, ok/err context, ret-path completeness at
block close); (2) mask latency (cache by parser state, or port
to Tok); (3) rejection-harvest under v4+oracle with the quality
filter (uses params, non-constant ret) for self-distillation —
pool repair-compile rate 14/64 is now high enough to harvest,
but most compiles are degenerate, so the filter is the work.
