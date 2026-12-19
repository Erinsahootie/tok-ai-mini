# Synthetic Tok corpus for tok-ai-mini

Tok is the scarcest language in tok-ai-mini's diet — no public dataset
has it — so this corpus is synthetic: diverse, idiomatic Tok
programs written to be taught from.

- **147 verified programs** (114 standalone + 3 multi-file module
  apps + 30 instruct-pair solutions), every one compiled with
  `tokc.py --target x86_64` (export samples with `--lib`).
  Spot-checked by running: bubble sort, state machine, xorshift,
  module app.
- **30 instruct pairs** in `instruct/instruct_pairs.txt`
  (`<instruction>…<response>` + fenced Tok), solutions also saved
  as `instruct/pair_NN.tok` and compile-verified.
- **6 tok-ui `.tui` snippets** in `tok-ui/` — marked, not
  tokc-compiled (they are UI markup, not Tok programs).
- `corpus_tok_synthetic.txt` — everything combined with `<tok>`
  tags, ready to mix into training. ~38.7k chars.

Categories: `basics/` `algorithms/` `strings/` `structs/`
(structs + enums/match) `errors/` (!T, ok/err, ?) `floats/` (f64)
`systems/` (bitwise, arena, buffers, PRNG) `cli/` (argv, files,
exit) `interop/` (extern/export) `modules/` (use, multi-file).

Rules every sample follows (from tok-lang AGENTS.md): implemented
subset only — no `ptr T`, nested slices, closures, `++`, ternary,
format strings, implicit conversions. Bitwise is i64-only. Slices
cost 2 argument registers (6 max on x86_64 — pack into structs).
`!io` propagates. Match is exhaustive, enum arms are bare variant
names, construction is `Shape.Circle(3)`.

Dr Useful writes the other half — see `ASK-DR-USEFUL.md`.
