# Tok Q2 loader — tok_ai_mini_q2.tok (local, 2026-12-22)

Tok-language TOKGPTQ2 loader + inference, forked from
`tok_ai_mini_v2.tok` (same forward: BPE, RoPE, RMSNorm/LN,
SwiGLU/GELU/ReLU, tied/untied, KV-cache incremental `step_token`,
online-softmax attention). Legacy TOKGPT02 fp32 and v1 still load.
Nothing pushed.

## Loader contract (implemented, not pseudocode)

- Magic checked (`TOKGPTQ2` / `TOKGPT02` / `TOKGPT01`); anything
  else `REFUSE magic` exit 3.
- CRC32 (bitwise, in Tok) verified over all-but-trailer BEFORE any
  weight is trusted; mismatch `REFUSE crc` exit 4. A truncated
  file refuses as crc (its last 4 bytes are payload) — correct
  first guard.
- cfg sanity (positive dims, d % heads == 0, merge ids < vocab,
  n_tokens <= vocab) `REFUSE cfg`/`merge-id` exit 6.
- Merges + explicit n_tokens token strings (missing FIM-special
  strings tolerated: ids >= n_tokens print nothing).
- Tensors in model2.order, shapes derived from cfg/flags in Tok
  (`tensor_shapes`); per tensor kind 0 = f32 payload, kind 1 =
  axis byte + u16 n_scales + f32 scales + int8 payload, dequant
  `w = q * scale[channel]` into the flat f64 W the v2 forward
  already expects. Bad kind/axis/n_scales `REFUSE` exit 7,
  truncated payload exit 5, trailing bytes exit 8.
- f32 decode fixed for subnormals (v2 returned 0.0).

## Modes

`--dump w.bin` (cfg line + sum/sumsq/sample weights),
`--logits w.bin "prompt"`, `--greedy w.bin "prompt" n` (token ids,
KV-cache incremental), plus v2 sampling mode unchanged.

## Measured parity (tests/test_q2_loader.py, 4/4)

- Dump parity vs Python load_int8 on two shapes (relu/LN/tied/rope
  20,256 params; swiglu/RMS/untied/pos-emb 11,569): sum/sumsq/
  samples match.
- Logits vs Python forward on dequantized params: maxdiff
  7.8e-05 (scaled fixture), argmax same; greedy-16 KV-cache ids
  exactly match Python full-forward greedy.
- Refusals: magic/crc/truncated/trailing/axis/n-scales/kind all
  REFUSE with distinct exits (CRC fixed up in fixtures so the
  specific guard fires).
- Real 1M rust phase1 pack (`../rust-ai-mini/
  weights_rust_phase1.int8.bin`): dump sum 1144.695 vs Python
  1144.694999; `--logits "fn main() {"` maxdiff 4.1e-06, argmax
  115 both. Greedy ids run (600-step weights, quality not claimed).

Build: `./build.sh` now also builds tok_ai_mini_q2.elf.
Next: embed in Tok IDE (pack as asset, FIM prompt construction),
int8 kernels only if profiling says dequant-on-load hurts — it
doesn't at 1M (INT8_PACK.md).

## Round F addendum — IDE FIM ids modes + RoPE sin fix (2026-12-22)

- `--greedy-ids w.bin "768,12,769,34,770" n [stop]` and
  `--logits-ids w.bin "ids"`: a text prompt can never inject FIM
  specials 768/769/770, so the IDE seam (ide_fim.py, IDE_FIM.md)
  passes the PSM/SPM prompt as ids. stop=1 stops before emitting
  96/768/769/770. prompt+n > ctx and bad/out-of-vocab ids are
  `REFUSE ctx`/`REFUSE id` exit 9, never silent truncation.
- Bug found by seam parity: `ssn()` range-reduced by subtracting
  2pi at most 10 times, so RoPE angles were unreduced past
  position ~62 and logits diverged (maxdiff 4.5 at len 71 on the
  rust pack; short-prompt parity never saw it). Fixed to one-step
  k*2pi reduction; regression test
  `tests/test_ide_fim.py::test_q2_long_prompt_rope_parity`.
  tok_ai_mini_v2.tok still has the old ssn — legacy, not fixed here.

## Round I addendum — cache-LM + no_repeat in the elf (2026-12-22)

- `--greedy-ids w.bin ids n [stop [no_repeat [cache_lam
  [cache_pre_ids cache_suf_ids]]]]`: ide_fim.py's
  `banned_ngram_tokens` + `make_cache_hook` ported to Tok
  exactly (uni 0.3 / bi 3.0 / floor 0.01, segment bigrams
  never across the cursor, chain pairs along
  prefix-tail+generated, P=(1-lam)P_model+lamP_cache;
  banned tokens excluded before argmax/stop check, as in
  `greedy_complete`).
- Elf defaults stay RAW (no_repeat=0, cache_lam=0, lam=0 path
  scores on raw logits) so round-G/H baseline trajectories
  are unchanged; the seam passes its defaults explicitly
  (`q2_greedy_ids`: no_repeat=4, cache_lam=0.0 — cache stays
  scoring-only/greedy opt-in per round H).
- Cache segments default to the prompt's own prefix/suffix
  (PSM/SPM parsed in Tok, L2R = whole prompt); the two extra
  id args (`-` = empty segment) override, e.g. whole-file ids
  beyond the kept window (round J). Malformed FIM layout
  under cache, bad no_repeat/lam, lone cache segment, extra
  args: `REFUSE cache`/`args`/`id` exit 9.
- Parity: elf ids == Python `greedy_complete` ids exactly,
  both packs x PSM/SPM x {nr4, cache.1+nr4, cache.9,
  whole-override cache.9+nr4, empty-prefix cache.1+nr4} at
  cap16 (`test_q2_cache_no_repeat_parity`); probe at cap32
  incl. raw/cache.1/whole.1 also 56/56. lam=0.9 rows are
  cache-dominated so formula drift would flip ids there.
