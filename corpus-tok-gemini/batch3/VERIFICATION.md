# Gemini batch3 verification (2026-12-20, Hootie)

40 programs, ids 148–187 (optimiser/BCE + SSE2 vectorisation
corners), relayed by Erin from Gemini after Claude hit his free
limit writing the same batch. Zip `tok_batch3.zip` sha256
`3fe654e8973eef56b14c626d487439e042492cfa3ddae43a4a9d3fda89432b5c`.

```sh
TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py   # opt + --no-opt
```

Gemini's corrections were already in the zip's MANIFEST.md:
165 expected `0,2,0,0,0` and 172 expected `1,2,10,11,19,20`
(172 file is `172_vec_partial_overlap_2elem.tok` in the zip).
Both **pass exactly, opt and `--no-opt`**. The zip manifest
truncates after a garbled 173 row, so 174–187 expected values
were computed independently from SPEC semantics (shift count
masked to 6 bits, div-by-zero trap, i64-min / -1 wrap, u8 wrap).

## Result as delivered: 35/40 exact in both modes

72/80 mode-runs vs the manifest as written; the harness
(`run_all.py`, with 154's expected corrected to 15) reported
74/80, divergent ids `[149, 150]`. All vectorisation programs
passed both modes, including shifted/partial overlap fallback
(170, 171, 172), short-source trap (173), tiny trips (174),
f64 order preserved (168). All 4 must-reject programs
(184–187) correctly rejected with clear messages.

- **149 `149_bce_mutated_loop_var_trap` — tokc optimiser bug.**
  `--no-opt`: `trap: index out of bounds`, exit 1 (correct).
  Opt: printed `0`, exit 0. The bounds check for `xs[i]`
  inside `for i in 0..len(xs)` was eliminated even though the
  body mutates `i += 5` before the index.
- **150 `150_bce_reassigned_slice_shorter` — same bug.**
  `--no-opt`: trap, exit 1 (correct). Opt: printed `30`,
  exit 0; `xs` reassigned to a shorter slice inside the loop,
  check still omitted. These were the only opt-vs-`--no-opt`
  divergences: unsound bounds-check elimination, proof taken
  at loop entry and applied to the whole body.
- **154 `154_bce_offset_guard_safe` — manifest arithmetic
  wrong.** Manifest expected `12`; correct sum is
  (1+2)+(2+3)+(3+4) = `15`, which both modes print. Manifest
  row corrected to `15`.
- **160/161 shadowed `i`/`xs` — invalid Tok as delivered.**
  Bare block `{ ... }` as a statement is not Tok syntax
  (`line 5: unexpected '{'`). Rewritten to `if true { ... }`
  shadow scopes, same ids/filenames/expected trap; manifest
  rows updated.

## Fix + re-verification (2026-12-20, Erin: fix it)

BCE proof invalidation landed in both compilers (`tokc.py`
`Gen.bce_body_invalidates`, mirrored in `tokc.tok`): the
`for i in 0..len(xs)` proof is dropped when `i` or `xs` is
assigned/aug-assigned or shadowed (decl, nested loop
variable, match binding) anywhere in the body, and a global
slice gets no proof (a call could reassign it). Element
mutation (`xs[i] = ...`) and `addr(xs)` stay proven.
Regression cases in tok-lang `tests/run_tests.py` and
`tests/run_riscv_linux.py`; SPEC/books state the rule.

After the fix + corpus corrections: **80/80 mode-runs, no
divergent ids**, with `tokc.py` and with the self-hosted
compiler (stage B; bootstrap fixpoint byte-identical).

## Corpus handling

- `programs/` — all 40, original numbering; 160/161 as
  rewritten above.
- `MANIFEST.md` — as delivered in the zip (truncated at 173),
  with rows 154/160/161 corrected as above.
- `corpus_tok_gemini_batch3.txt` — 36 `<tok>` blocks, 8,111
  chars: compiled programs only; must-rejects 184–187
  excluded from training (kept as compiler tests).
  149/150/154/160/161 included — source is correct Tok.
- Not appended to `../corpus_tok_gemini.txt` (trainer-wired,
  template corpus) and not wired into the trainer; not pushed.
  Unlike the 320 template programs, these are diverse
  corner-case programs — full weight when wired in.
