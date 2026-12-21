# Gemini batch4 verification (2026-12-20, Hootie)

40 programs, ids 188–227 (float register pressure, struct
layout/`addr()` to C, cross-target parity), relayed by Erin
from Gemini. Zip `tok_batch4.zip` sha256
`c227d7f86d87634bf7c9ac076b9c22e8e071667cced03950f1d35ffa67ebf111`.

```sh
TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py   # x86-64 opt + --no-opt
```

## Result as delivered: 35/40 exact in both modes (x86-64)

70/80 mode-runs vs the manifest as written; **no
opt-vs-`--no-opt` divergence** (the batch3 BCE fix was already
in — 149/150-style divergence does not recur here). All
10 must-rejects (200–203, 213–218) correctly rejected with
clear messages. All C-ABI programs (204–212) pass x86-64
both modes, including `memcpy`/`memset`/`memcmp`/`modf`/
`frexp` through `addr()`.

Failing ids as delivered — none is a compiler bug on x86-64:

- **189 `189_flt_deep_expr_tree` — manifest arithmetic.**
  Expected `14.5`; correct is
  (2+3)·2.5 + (4−3) + 0.5 = `14.0`, printed both modes.
- **194 `194_flt_large_2pow52_passthrough` — manifest
  arithmetic + format.** `4503599627370496.0 + 0.5` ties to
  even at spacing 1 → 2^52, not …497; `print(f64)` is
  scientific outside `[1e-4, 1e15)` (SPEC), so `4.5036e15`
  both modes. Program is correct Tok.
- **196 `196_flt_8_args_plus_locals` — invalid as written.**
  8 `f64` params + `depth:i64` = 9 argument registers;
  internal f64 crosses in the integer register and the
  x86_64 subset allows 6 (`sum8 needs 9 argument registers;
  x86_64 subset allows 6`). Gemini's grounding assumed SysV
  xmm counting, which applies to `extern fn`, not Tok fns.
  Rewritten within the limit (6 `f64` params + global
  `depth` + 8 locals, recursive) → `90.0`.
- **199 `199_flt_print_formatting` — manifest format guess.**
  Expected Python-style `9e-05,1e+15`; Tok prints
  `9.0e-5,1.0e15` per SPEC, both modes.
- **224 `224_xtarget_enum_recursive_slice` — invalid as
  written.** Match-expression arms are single expressions;
  the `Branch` block arm fails with `match with block arms
  is a statement, not an expression`. Rewritten with a
  `sum_kids` helper, arms single expressions → `15`.

Manifest rows 189/194/196/199/224 corrected as above;
196/224 programs rewritten, same ids/filenames.

## After corrections: 80/80 x86-64, no divergent ids

## Cross-target (corrected programs, opt + --no-opt)

Non-extern, non-reject programs only (25 programs, 50
mode-runs per target; extern C-ABI 205–208/210 need a
target libc and were x86-64 only here):

- **wasm (Node host): 50/50**, byte-identical stdout/exit.
- **riscv64-linux (bundled `rv64_linux_emu`, no qemu in
  sandbox): 48/50.** One real divergence:

- **212 `212_abi_struct_value_no_alias` — tokc riscv64 bug.**
  x86-64 and wasm print `1,2,3` exit 0 both modes;
  riscv64-linux prints `0,0,trap: index out of bounds`
  exit 1 both modes. Minimized: a call to a function taking
  a struct by value (`mutate_copy(c:Cell)`) zeroes caller
  locals on riscv64-linux — after the call `a.v`, `b.v` and
  `len(xs)` all read 0. Each piece alone (struct copy,
  `[]Cell` literal, `for item in xs`) passes riscv64; the
  struct-by-value call is the trigger. Not fixed here —
  Erin's call (BCE fix work was in tok-lang concurrently).

## Corpus handling

- `programs/` — all 40, original numbering; 196/224 as
  rewritten above.
- `MANIFEST.md` — as delivered, rows 189/194/196/199/224
  corrected as above.
- `corpus_tok_gemini_batch4.txt` — 30 `<tok>` blocks,
  8,692 chars: compiled programs only; must-rejects
  200–203/213–218 excluded from training (kept as compiler
  tests). 212 included — source is correct Tok, the bug is
  riscv64 codegen. 0 exact duplicates vs Claude / expanded /
  synthetic / Gemini batch3 / template corpora.
- Not appended to `../corpus_tok_gemini.txt` and not wired
  into the trainer; not pushed. Diverse corner-case
  programs — full weight when wired in.
