# tok-ai-mini — status (2026-12-20)

Tiny AI model, inference in Tok, training Python/numpy.
Repo Erinsahootie/tok-ai-mini, main `3ebf472` (stack pushed
`90ea904` expanded corpus, `65dd842` streaming+ladder,
`05fb262` cycle 2 + docs, Erin approved 2026-12-20), binary weights
excluded from snapshot pushes.

- Tok math builtins landed 2026-12-19 (tok-lang `39758c2`,
  tok-js `0798d1e`): sqrt/fabs/floor/ceil/round/trunc/fmin/fmax
  hardware both compilers; libm trig/exp/log/pow/hypot
  auto-externs. Engine's hand-rolled exp/sqrt predate them;
  builtin swap + parity re-proof is a future round.
- Versions: v3 synthetic 1.684 bpc, v4 +Gemini low-weight 1.661,
  v5 +Dr Useful full weight 1.489 (every held-out improved),
  v6 HF streaming 1.5GB slices (HF 2.404->2.101, Tok forgetting
  1.489->1.538 honest).
- Exact ladder: 128k/256k/512k/1,024k/10,240k; focus medium
  1,024,000 Tok-only, don't train all sizes at once.
- Expanded corpus: 537 Tok programs compile 537/537 + 110
  tok-ui apps validate 110/110 + 39 instruct pairs.
- Cycle 2: primary 2.076->2.042 bpc keep, Dr regressed
  2.090->2.193, compile 0/16. Idiom-shaped, not valid Tok.
- Cycle 3 (2026-12-20, local, receipt cycle3_receipt.json):
  constrained decoding A/B/C all compile 0/16, rejection harvest
  2/64 degenerate compiles (corpus-tok-selfdistill/, untrained);
  Dr-upweight fine-tune dr10 primary 2.053 vs control 2.066 vs
  base 2.042 -- upweight helps, fine-tune-after-decay hurts, not
  shipped. Next: from-scratch retrain dr10 mix, tied+RoPE A/B,
  grammar mask v3 + harvest quality filter.
- Owed: push decision, HF gated datasets terms+token, Joel's-box
  longer training (CPU/OpenBLAS route; GPU trainer not worth it).
- Cycle 4 (2026-12-21, local): Claude+Gemini-new x4 wired, primary
  2.068 (+0.026 vs cycle 2), author_mean 3.005->2.343, compile 0/16.
  Keep wiring, don't ship over cycle 2 on primary.
- Cycle 5 (2026-12-21, local, receipt cycle5_receipt.json): ALL Tok
  author corpora wired (Claude/Gemini-new/Kimi/DeepSeek/ChatGPT,
  1,032 author blocks, dedup dropped 6), 600 steps, Dr x8, pool
  992k tokens / 326k unique. Primary 2.069 (flat vs cycle 4),
  author_mean 2.324, mean_all10 2.237, compile 0/16 unconstrained
  and constrained. Breadth candidate; cycle 2 still wins primary;
  ship call Erin's, nothing pushed.
- Cycle 6 queue (prep receipts landed): current-file cache-LM
  (-8.7% suffix NLL, inference-only), Tok BPE vocab771 + tied/RoPE
  exact-1M reallocation, grammar mask v3 + compile rerank, FIM,
  compile-verified augmentation (mutants 40/40), expanded template
  caps. Ranked detail in OPTIMIZATION.md round 6.
- Cycle 6 (2026-12-22, local, receipt cycle6_receipt.json): Tok
  BPE 768+3 FIM specials=771, tied+RoPE d224 L2 mlp496 exact 1M,
  50% PSM fill-in-the-middle, headers stripped, 600 steps.
  Held bpc original mean_all10 2.237->1.584, primary 2.069->1.337,
  author_mean 2.324->1.767; stripped mean 2.120->1.224. Cache-LM
  lambda0.1 -4.5% suffix NLL. Compile still 0/16. FIM middle NLL
  2.010 vs L2R 1.605 -- FIM failed its pre-registered metric, so
  verdict REVERT as FIM candidate, but tokenizer/arch bundle is a
  large L2R win; cycle-6 weights are the better L2R candidate,
  ship call Erin's, nothing pushed.
