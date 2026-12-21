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
