# tok-ai-mini — an AI model written in Tok

Renamed from **tok-gpt** on 2026-12-18; weights and training history unchanged.

A tiny char-level GPT (transformer) whose **inference engine is
written in Tok**: token+position embeddings, pre-LN, multi-head
causal attention, ReLU MLP, temperature/top-k sampling. When
this engine was written Tok had no math builtins, so `exp`/`sqrt`
are implemented in Tok too; Tok gained math builtins on
2026-12-19 (tok-lang `39758c2`) — see the 2026-12-20 update at
the end of this file.

Honest scope: this is a 114k-parameter toy trained on code from our own repos. It generates code-flavoured text, not answers. **Training
happened in Python/numpy** (`train.py`, hand-written backprop,
gradient-checked); everything at run time — weights parsing
(float32 IEEE decode), transformer forward, sampling — is Tok.

## Run

```sh
bash build.sh            # needs ../tok-lang (or TOKC=/path/tokc.py)
./tok_ai_mini.elf weights.bin "<tok>
fn " 160 0.8 7
./tok_ai_mini.elf weights.bin "<python>
def " 160 0.8 7
#                weights   prompt  chars temp seed
./tok_ai_mini.elf --logits weights.bin "Tok is "   # raw next-char logits
```

On Joel's box: clone tok-lang and this repo side by side under
Workspace, `bash build.sh`, run as above. x86_64 Linux proven;
the Tok source is target-portable in principle (f64 everywhere).

## Architecture

| | |
|---|---|
| vocab | 80 chars (most frequent in code corpus) |
| d_model / heads / layers | 64 / 4 / 2 |
| context | 64 chars |
| MLP | 256, ReLU |
| params | 114,512 |
| weights.bin | ~458 KB float32, header `TOKG`PT01 + config + vocab |

Corpus (~600k chars, `corpus.py`, balanced + language-tagged
`<tok> <python> <js> <rust> <c> <asm> <html> <css> <sh> <md>
<sql> <json> <yaml>`): our own repos — Tok sources, tokc.py,
Pluto JS bindings, Pluto/risky Rust, gist/tok-ui C, generated
x86-64 + RISC-V assembly, tok-ui HTML/CSS, shell scripts, docs;
SQL/JSON/YAML from small hand-written seed examples repeated.
Prompt with a tag to steer the language. Tiny model = syntax
flavour per language, not a coding assistant yet.
Training: Adam, batch 32×64, cosine LR, manual numpy backprop
(analytic vs numeric gradient agree to 6 decimals).

## Proof

- Tok logits vs Python reference on `"Tok is "`: max abs diff
  ~5e-7, same argmax (`tests/test_tok_ai_mini.py`).
- Deterministic generation for a fixed seed.
- Speed measured in the report/README final numbers below.

## Retrain bigger

Edit `CFG` in `model.py` (d/layers/ctx/mlp) and corpus in
`train.py`, then `python3 train.py 3000`. The Tok engine reads
config from the weights header — no Tok changes needed. Bigger
d/ctx costs Tok speed roughly quadratically in ctx.

## Limits / next steps

- Char-level, 64-char memory, docs-flavoured babble. Not a chatbot.
- Full forward per generated char (no KV cache) — obvious next win.
- Quantization (int8 weights), a tok-ui chat front-end, training
  in Tok itself (backprop in Tok is very doable at this size),
  BPE tokenizer, longer context.
- CPU only, honestly. No GPU path exists in Tok today.

## Feed it new stuff (not just code)

Yes — any text works: markdown, docs, chat logs, stories, notes.

```sh
python3 train.py 300 --init weights.bin --extra my_notes.md --tag text --out weights_mine.bin
./tok_ai_mini.elf weights_mine.bin "<text>
" 160 0.8 7
```

- `--extra file` mixes your text (tagged `<text>`, or `--tag diary`
  etc) at ~25% of the corpus. Mixing old corpus in limits
  **catastrophic forgetting** of the code languages.
- Training bakes style/knowledge into weights; it is not memory or
  RAG lookup — it cannot quote your file back reliably, and facts
  blur. For exact recall you want retrieval, a later stage.
- Privacy: everything is local. Your fed text never leaves the
  box unless you share the weights — and weights can memorize
  chunks of training text, so treat fed checkpoints as private.
- `examples/feed_text.txt` is a small non-code sample to try.

## Optimization rounds (measured)

| round | change | tok/sec (user time) | quality |
|---|---|---|---|
| R0 | full forward recompute per token | ~55 | reference |
| R1 | KV cache + fused axpy matmul + no per-token alloc | ~1,500 | logits identical |
| R2 | layout: contiguous W rows, ReLU-sparse skip, hoisted scale; asm has 1060 xmm/SSE refs | included above | identical |
| R3 | int8 quantization (`quantize.py`) | same compute, weights 448K->112K | logits maxdiff ~0.15 trained, argmax same, argmax same |
| R4 | startup/size: 36K binary, ~8ms startup incl. weight load | — | — |

Further rounds hit diminishing returns at this size: per token is
~114k multiply-adds; next real wins are a bigger model (needs
trainer speed), KV-cache already done, or GPU (below).

## GPU note (honest)

Erin wants hardware acceleration everywhere, software only as a
loud fallback. Today Tok has **no GPU backend**, so tok-ai-mini is
CPU and says so. Design seam: `step_token`'s matmuls are the only
hot kernels; a future Tok GPU target (wgpu/Vulkan via Pluto's
stack, or CUDA/ROCm extern) would replace `mm()` and attention
behind the same weights format, with CPU as the logged fallback.
Not faked, not claimed.

## External datasets

- **Magicoder-OSS-Instruct-75K** (ise-uiuc, MIT, not gated):
  streamed 200 instruction/response pairs (~279k chars, mostly
  Python) via `fetch_magicoder.py`, tagged
  `<instruction>/<response>`.
- **CodeFeedback-Filtered-Instruction** (m-a-p, Apache-2.0, not
  gated, ~150k): streamed 200 pairs (~269k chars) via
  `fetch_hf.py codefeedback`, same tags. Fields query/answer/
  resource/lang.
- **the-stack-smol** (bigcode, gated-auto, 2.6GB, 30 languages x
  10k files): rows API returns 401 without accepting terms +
  token. Erin one-time: accept on HF page, token via Secure
  Vault/env, then `fetch_hf.py stack-smol` with HF_TOKEN header
  support / load_dataset streaming on the box.
- **The Stack v2**: gated + IDs-only + S3, see STACK.md.
Mix order used: our code corpus -> Magicoder -> CodeFeedback
(+ a little <text>), fine-tuned from the code checkpoint.

## Trick rounds v2 (measured, honest)

Erin: "any ai tricks or hacks... go ahead" + "algorithm speed ups
are also in favor". Implemented in `bpe.py`/`model2.py`/`train2.py`/
`tok_ai_mini_v2.tok`/`eval2.py`, each measured on held-out data
(last 4% of code+instruct, never trained on; bits/char = fair
char-vs-BPE metric). v1 baseline held-out: **2.806 bits/char**
(trained much longer, so ablation rows compare to each other).

### Ablations (tiny preset, 150 steps, same data/seed)

| run | change | params | held-out bits/char |
|---|---|---|---|
| A | BPE-512 + ReLU + learned pos + untied, old recipe | 157,824 | **3.538** |
| B | A + dropout/label-smooth/EMA/warmup/clip/AdamW | 157,824 | 3.676 raw (EMA 4.683, lag) |
| C | RoPE+SwiGLU+tied+RMSNorm + recipe | 140,992 | 3.661 raw |
| D | RoPE+GELU+tied+RMSNorm + recipe | 116,032 | 3.615 raw |
| E | D arch, old recipe | 116,032 | 3.788 |
| F | D arch + clip/warmup/AdamW/EMA.995 only | 116,032 | 3.666 raw |

Honest verdict: at 150 steps the fancy arch/recipe tricks **lose**
— dropout+label smoothing slow early learning, EMA lags, tied
embeddings shrink capacity. They are implemented, gradient-checked
(all act/rope/tied combos, err <1e-9) and Tok-parity-proven
(logits maxdiff ~5e-7 for every variant), ready for longer runs
where they usually pay off; the shipped v2 weights use the
ablation winner (A arch) trained longer. BPE itself is the big
structural win: 1.70 chars/token code, 1.86 instruct, so ctx128
tokens ≈ 220 chars of memory vs v1's 64, and each generated token
emits ~1.7 chars.

### Algorithmic speedups

- **Online-softmax (flash-style) attention** in Tok: single KV
  pass, running max/sum rescale, no score array.
- **Min-p + Gumbel-max sampling**: O(V) one pass replaces
  O(V·k) top-k + O(V²) top-p scans; exact categorical draw.
- **Repetition penalty** (CTRL-style) in Tok + Python.
- **Prefix/KV cache**: already KV-cached; prompt tokens processed
  once (see eval2 speculative/retrieval/prune/early-exit numbers).
- **Speculative n-gram decoding, retrieval prefix, magnitude
  pruning, early-exit**: measured in `eval2.py` output below.
- Dedup (exact 500-char blocks): only 500 chars removed — corpus
  was already clean. Curriculum code→instruct and doc separators
  + sequence packing (continuous windows) are in the trainer.
- Config presets tiny/base/big in `model2.PRESETS`; base
  (378k params) trained at ~4s/step on this 1.5-CPU sandbox —
  too slow here, fine on Joel's box.

### v2 run

```sh
bash build.sh
./tok_ai_mini_v2.elf weights2.bin "<python>
def add(a, b):
    return " 60 0.8 7        # weights prompt tokens temp seed [rep]
python3 train2.py tiny 800    # retrain (ablation-winner arch via make_cfg flags)
python3 eval2.py weights2.bin # bpc, compile rate, retrieval, speculative, prune, early-exit
python3 tests/test_tok_ai_mini_v2.py
```

### Final v2 + algorithmic measurements

Shipped `weights2.bin`: tiny preset, ablation-winner arch,
800 steps curriculum, 157,824 params, held-out **2.806 bits/char**
(same as v1, reached with BPE context ≈220 chars vs 64).
Tok inference: **1,159 tok/s = 2,287 chars/s** vs v1
1,576 tok/s = 1,602 chars/s (**+43% chars/sec**).
Coding eval (`eval2.py`): compile 2/8, repetition 0.03;
retrieval prefix compile 2/8 (no win yet, repetition worse);
speculative trigram draft **1.22 tokens/forward** (13/60 accepted);
magnitude pruning 30% bpc 2.833 (+0.027), 50% 2.947, 70% 3.480;
early-exit 1 layer bpc 3.144 (quality cost, ~2x speed);
repetition penalty 1.15 cuts repetition 0.162 -> 0.022;
batching B=8 vs B=1 in numpy: no win (10.4k vs 10.5k tok/s,
CPU-bound); prefix/KV cache avoids ~62% of forwards on a
100-token prompt + 60 generated vs recompute.

## v3: synthetic Tok corpus fed in (measured)

The synthetic Tok corpus (`corpus-tok-synthetic/`, 147 verified
programs + 30 instruct pairs, ~38.7k chars) was written after
`weights2.bin` was trained, so v2 had never seen it. v3
(`train3.py`, `weights3.bin`) feeds it in with everything else
held fixed: same tiny preset, ablation-winner A arch (flags=0),
existing BPE-512, 800 steps, curriculum, old recipe, seed 42 —
the shipped v2 config, not `train2.py` main() defaults.

Mix: original code+instruct training portions (original last-4%
held-out split intact) + synthetic remainder upweighted **x3**
(`<tok>` blocks to the code side, instruct pairs to the instruct
side). x1 would be ~3% of the pool and barely register in 800
steps; x3 is 13.6% of the code pool / 4.2% of the instruct pool,
~10.7% of sampled tokens, roughly doubling Tok exposure without
pushing synthetic epochs into pure memorisation. Held out first,
never trained on: every 10th synthetic block (15 of 157: 12 whole
Tok programs + 3 instruct pairs, ~3.5k chars). Caveat: standalone
and instruct samples share near-duplicate concepts (e.g.
`is_sorted` vs an instruct sorted-check), so Tok held-out bpc is
somewhat optimistic — equally for both models. Single seed/run,
no variance estimate.

| metric (held-out, lower better) | weights2 | weights3 |
|---|---|---|
| Tok synthetic held-out bits/char | 2.363 | **1.684** |
| original held-out bits/char | 2.806 | 2.799 |
| repetition (3 fixed-seed Tok prompts, temp 0.8) | 0.049 | 0.056 |

Tok bpc improves 0.68 bits/char (-29%) with the original
held-out essentially unchanged (-0.007, within run noise).
Baseline reproduced the shipped 2.806 exactly before training,
so the split/config replication is verified. Sample (seed 7,
`<tok>\nfn main() !io {\n  `): v2 drifts into asm-ish noise
(`for in len(pat) := 0..0 % 0.1];`); v3 emits the corpus idiom
shape — `print(argsum(x => 0)); print("\n")`, closes the brace,
starts the next `<tok>` doc — but it is still **not valid Tok**:
at 158k params this is idiom-flavoured babble, just much better
calibrated babble on Tok. Repetition ticked slightly up.

Verdict: **weights3.bin is the recommended shipped weights**
(Tok much better, nothing else measurably worse); weights2.bin
kept untouched for comparison. Tok inference verified:
`tok_ai_mini_v2.elf` runs weights3, logits vs Python maxdiff ~5e-7,
deterministic (`tests/test_tok_ai_mini_v2.py`, v2 tests intact).

```sh
python3 train3.py --baseline-only  # score weights2 on both held-outs
python3 train3.py                  # retrain v3 -> weights3.bin (~13 min sandbox;
                                   # needs local corpus.txt + instruct_mix.txt)
python3 train3.py --eval weights3.bin
./tok_ai_mini_v2.elf weights3.bin "<tok>
fn main() !io {
  " 60 0.8 7
```

## v4: Gemini Tok corpus mixed in at low weight (measured)

Gemini's 320 template Tok programs (`corpus-tok-gemini/`, 4 families:
arith / u8-narrow / struct-enum-match / slice-search, 320/320
compile-verified) landed after v3 trained. v4 (`train4.py`,
`weights4.bin`) adds them at the corpus README's recommended low
weight with everything else held fixed: same tiny preset,
ablation-winner A arch (flags=0), BPE-512, 800 steps, curriculum,
old recipe, seed 42, original + synthetic-x3 mix and both existing
holdouts intact.

Mix: held out first, never trained on — every 10th program within
each Gemini family (32 programs, ~6.2k chars). Train subsample from
the remaining 288: within-family index % 5 < 2 → 128 programs
(40/24/32/32, ~24.8k chars), x1, code side — 3.9% of the code pool,
~12.5% of the Tok slice (chars), inside the recommended 10–20%
band. Full 320 at equal weight would have made ~56% of Tok training
chars near-duplicates of 4 templates.

| metric (held-out, lower better) | weights3 | weights4 |
|---|---|---|
| Tok synthetic held-out bits/char | 1.684 | **1.661** |
| Gemini held-out bits/char | 2.311 | **0.928** |
| original held-out bits/char | **2.799** | 2.815 |
| repetition (3 fixed-seed Tok prompts, temp 0.8) | **0.056** | 0.136 |

Read honestly: the Gemini number is template-shape fit (held-out
programs are the same 4 templates, different constants) — it proves
the patterns landed, not general Tok ability. The diverse synthetic
held-out also improved slightly (1.684 → 1.661, -1.4%), so the
reinforcement transferred a little beyond the templates. Costs:
original held-out +0.016 bpc (small, plausibly run noise — single
seed, no variance estimate) and repetition up on the fixed prompts.
Baseline reproduced v3's 2.799 / 1.684 exactly before training.
Sample (seed 7, `<tok>\nfn main() !io {\n  `): v4 emits
`print("\n")`, closes the brace, starts the next `<tok>` doc with a
garbled `// gemini/...` header — idiom-shaped, still **not valid
Tok** at 158k params.

Verdict: **weights4.bin recommended for Tok-focused use** (Tok
metrics better, original cost within noise); weights3 kept for
comparison / lower repetition. Tok inference verified:
`tok_ai_mini_v2.elf` runs weights4, logits vs Python maxdiff ~5e-7,
deterministic (`tests/test_tok_ai_mini_v2.py`, v1–v3 tests intact).

```sh
python3 train4.py --baseline-only  # score weights3 on all three held-outs
python3 train4.py                  # retrain v4 -> weights4.bin (~14 min sandbox;
                                   # needs local corpus.txt + instruct_mix.txt)
python3 train4.py --eval weights4.bin
./tok_ai_mini_v2.elf weights4.bin "<tok>
fn main() !io {
  " 60 0.8 7
```

## v5: Dr Useful Tok corpus full weight (measured)

First clubhouse shared task (`t-4fec44379b9b`, lane `tok-ai-model`,
base `41c3521`): Dr Useful's corpus (`corpus-tok-dr-useful/`,
105 programs + 30 instruct pairs, all compile-verified, unique
templates) mixed at full weight x3 like the synthetic corpus,
everything else held fixed from v4 (tiny, flags=0, BPE-512,
800 steps, curriculum, old recipe, seed 42, synthetic x3,
Gemini low-weight, all existing holdouts intact). Whole-block
holdout first: every 10th of 145 blocks (14 blocks, ~5.2k chars)
never trained; remaining 131 blocks (~49k chars) x3, `<tok>` to
code side, `<instruction>` to instruct side.

| metric (held-out, lower better) | weights4 | weights5 |
|---|---|---|
| Tok synthetic held-out bits/char | 1.661 | **1.489** |
| Dr Useful held-out bits/char | 2.220 | **1.683** |
| Gemini held-out bits/char | 0.928 | **0.892** |
| original held-out bits/char | 2.815 | **2.780** |
| repetition (3 fixed-seed Tok prompts, temp 0.8) | **0.136** | 0.163 |

Every held-out improved — diverse Tok -10.4%, Dr Useful's own
-24.2%, even original -0.035 (v4's small original cost recovered).
Cost: repetition up again. Baseline reproduced v4 exactly
(1.661 / 2.815 / 0.136) before training. Sample still
idiom-shaped, not valid Tok at 158k params.

Verdict: **weights5.bin recommended** — best Tok and original
numbers yet; weights3 kept for lowest repetition. Tok inference
verified: `tok_ai_mini_v2.elf` runs weights5, logits vs Python
maxdiff ~5e-7, deterministic (`tests/test_tok_ai_mini_v2.py`).

```sh
python3 train5.py --baseline-only  # score weights4 on all four held-outs
python3 train5.py                  # retrain v5 -> weights5.bin (~13 min sandbox)
python3 train5.py --eval weights5.bin
./tok_ai_mini_v2.elf weights5.bin "<tok>
fn main() !io {
  " 60 0.8 7
```

## v6: HF streaming in 1.5 GB slices (measured increment)

Erin: keep streaming programming data from Hugging Face in ~1.5 GB
slices, train/checkpoint/eval per slice, resumable, prune raw slice.
`stream_train.py` + [STREAMING.md](STREAMING.md) is that trainer:
sequential rows-API streaming from five ungated datasets (Magicoder
MIT, CodeFeedback Apache-2.0, CodeAlpaca CC-BY-4.0, TokenBender
Apache-2.0, python-code-dataset-500k MIT; gated Stack refused),
chunk transactions with filter/dedup, checkpoint (params+Adam+RNG+
offsets) then raw-spool prune, held-out every 100th row, 35% replay
against forgetting. A 1.5 GB slice is the ingestion/checkpoint unit;
training samples a fixed compute budget per slice (honest CPU limit).

First bounded increment from weights5 (240 steps, 8,000 rows fetched,
6,525 accepted, 66 held-out, 713 dedup, 696 filtered, 15.1 MB of
slice 1 = 1.0%, raw pruned): HF held-out **2.404 -> 2.101 bpc**,
original **2.780 -> 2.710**, Tok synthetic **1.489 -> 1.538**
(forgetting cost, honest). `weights6.bin` is the streaming
checkpoint; slice 1 resumes from `stream_state/` (local, gitignored).
Report: `stream_report.json`.

```sh
python3 stream_train.py --max-examples 8000 --steps-per-chunk 30
python3 stream_train.py            # one full 1.5 GB slice
python3 stream_train.py --forever  # slice after slice
```

## Exact ladder + Tok 1M focus (in progress)

Erin exact ladder, vocab 512, shipped arch, mlp-tuned to the count:
micro **128,000** (d40 L4 ctx416 mlp132), mini **256,000**
(d56 L5 ctx192 mlp216), small **512,000** (d84 L6 ctx96 mlp240),
medium **1,024,000** (d168 L4 ctx256 mlp260), large **10,240,000**
(d352 L8 ctx192 mlp1032). Verified by `ladder_train.py --verify`.
Tok expansion corpus: 240/240 compile-verified synthetic programs
(`gen_tok_expansion.py`, `corpus-tok-expansion/`).

Per Erin, not all at once: micro shell / small Gambas / large are
paused (corpora built: `corpus-shell/` 496 blocks bash -n verified,
`corpus-gambas/` 240 pattern programs, no Gambas compiler in
sandbox); focus is **medium Tok-only** first. Medium baseline
(300 steps Tok-only from scratch): Tok synthetic held-out 2.224 bpc,
Dr Useful 2.290, expansion 2.087, compile rate 0/16 -- worse than
v5 mini157k (1.489) because 300 Tok-only steps from scratch is not
800 mixed steps; that gap is what the optimization rounds attack.
Rounds cycle train -> eval -> optimize arch/hyperparams/data/
inference -> retrain, keep/revert logged in `OPTIMIZE_LOG.md` with
seed-replay receipts in `optimize_rounds.json`
(`optimize_medium.py`).

## Update 2026-12-20: math builtins, expanded corpus, cycle 2

- **Tok now has math builtins** (pushed 2026-12-19: tok-lang
  `39758c2`, tok-js `0798d1e`): hardware sqrt/fabs/floor/ceil/
  round/trunc/fmin/fmax in both compilers, libm
  sin/cos/tan/asin/acos/atan/atan2/exp/log/log2/log10/pow/hypot
  as auto-externs. The intro line "Tok has no math builtins, so
  exp/sqrt are implemented in Tok too" describes the original
  engine; it still runs as-is, and a future inference round can
  swap the hand-rolled exp/sqrt for the builtins (parity re-proof
  owed before claiming identical logits).
- **Expanded corpus** (`90ea904`, local over pushed `8d85cd2`):
  537 compile-verified Tok programs + 110 tok-ui apps + 39
  instruct pairs, deduped against synthetic/Dr Useful/Gemini/
  expansion corpora (4,072 candidates rejected).
- **Streaming + exact ladder** (`65dd842`): see v6/ladder sections
  above; ladder micro 128k / mini 256k / small 512k / medium
  1,024k / large 10,240k exact, focus medium Tok-only.
- **Cycle 2** (`05fb262`): expanded corpus x2 A/B on the winner
  recipe (Muon + AdamW + WSD, wide arch, r2 mix), 300 steps:
  primary held-out **2.076 -> 2.042 bpc KEEP**, synthetic
  2.062 -> 1.891, Dr Useful held-out regressed 2.090 -> 2.193,
  compile rate still **0/16** — idiom-shaped, not valid Tok yet.
  Data, not params, is the binding constraint (~100k unique Tok
  tokens).
- **Status honest:** repo main `8d85cd2`; the 3 commits above
  (expanded corpus, streaming/ladder, cycle 2) are local, push
  awaiting Erin's word; binary weights do not ride snapshot
  pushes. stack-smol/Stack-v2 still gated (Erin HF terms + token
  via Secure Vault). Next options: Dr upweight to recover the
  regression, tied-embeddings + RoPE reallocation A/B, or pause.

## Cycle 3: constrained decoding + Dr upweight probe (2026-12-20)

`cycle3.py` on the cycle-2 medium checkpoint (primary held-out
2.042 bpc reproduced exactly, compile 0/16): grammar-mask decoding
(bracket/string state + identifier whitelist; err/ok are not Tok
builtins) with a KV-cache stepper (logits parity maxdiff 2.9e-6).
8 prompts x 2 seeds, temp 0.8: unconstrained 0/16, mask 0/16,
mask + stop-balanced + scaffold repair (default ret, stub main)
0/16. Rejection-sampling harvest under the scaffold arm: 2/64
unique compiles, both degenerate (constant ret / unused variable)
— self-distillation mechanics proven, data not yet useful;
`corpus-tok-selfdistill/` holds them, untrained. Dr-upweight
fine-tune A/B (40 steps, half LR): control primary 2.066, dr10
2.053, base 2.042 — upweight recovers Dr held-out (2.191 vs
control 2.236) but fine-tuning after WSD decay hurts overall, so
dr10 goes into the next from-scratch mix and cycle-3 weights are
not shipped. Receipt `cycle3_receipt.json`, log in
`OPTIMIZATION.md` round 3. CPU training stays the route: Joel's
box OpenBLAS 83.6 GFLOPS model-size beats HD 4600 GL compute
19.8, GPU trainer not worth building.

## Int8 shipping pack TOKGPTQ2 (2026-12-22, local)

`int8_pack.py` + `INT8_PACK.md`: per-channel int8 pack of the
cycle-6 weights, 4,104,747 -> 1,065,237 bytes (3.85x), CRC32
trailer, loader refuses corrupt/truncated packs, tests
`tests/test_int8_pack.py` 4/4. Quality basis int8-channel delta
-0.0001 bpc (`quantize_receipt.json`). Compute stays float32
after dequant-on-load: size/embedding win, no speed claim.
Identical packer in rust-ai-mini. Nothing pushed.

## Licence

GPL-3.0-or-later (see LICENSE). Dependencies keep their own licences.
