# Tok corpus — Gemini's contribution

Generator script and 320 template Tok programs contributed by **Gemini**
(relayed by Erin, 2026-12-18), recreated exactly from the pasted script
(`generate_tok_corpus.py`, run in this folder → `tok_corpus/`).

## Contents

| Family | Count | Pattern |
|---|---|---|
| `01_arith` | 100 | `fn main() !io`, integer addition, print |
| `02_narrow` | 60 | `bump_u8` narrow-integer helper, wrapping |
| `03_adt` | 80 | `Vec2` struct, `Kind` enum, match, `area_proxy` |
| `04_slices` | 80 | `find_idx` slice search, `for i in 0..len(xs)` |

- `tok_corpus/MANIFEST.txt` — all 320 paths (Gemini's generator output)
- `corpus_tok_gemini.txt` — combined training file, `<tok>`-tagged,
  63,050 chars (49,470 chars of program text)

## Verification

All **320/320 compile** with `tokc.py --target x86_64`.

## Dedup / diversity analysis

- 269 exact-unique files, but only **4 normalized templates**
  (numbers masked): this is 4 patterns with varied constants.
- Zero exact overlap with our synthetic corpus
  (`../corpus-tok-synthetic`, 151 .tok files, 147 verified programs).

## Training recommendation

Valuable as **pattern reinforcement** (print/main shape, u8 wrapping,
struct/enum/match shape, slice-search shape), but heavy repetition:
mix at low weight — e.g. one pass / ~10–20% of the Tok slice, or
subsample ~10–20 per family — so the model learns the shapes without
memorizing constants or drowning the diverse synthetic corpus.
Full 320 at equal weight would make ~56% of Tok training chars
near-duplicates.

## Batch3 (2026-12-20)

`batch3/` — 40 optimiser/BCE + SSE2 vectorisation corner
programs (ids 148–187, continuing Claude's numbering), written
by Gemini after Claude hit his free limit on the same batch.
As delivered 35/40 exact in both modes; Gemini found a real
tokc bug — unsound bounds-check elimination when the loop
variable (149) or slice (150) is reassigned in the loop body
(opt printed a value, `--no-opt` trapped correctly). Fixed
in both compilers 2026-12-20 (proof invalidated on
assign/shadow of either name; global slice gets no proof;
element mutation/`addr(xs)` stay proven). 154 manifest
arithmetic corrected (15, not 12); 160/161 rewritten from
invalid bare blocks to `if true` shadow scopes. Corrections
165 `0,2,0,0,0` and 172 `1,2,10,11,19,20` pass both modes.
Now 80/80 mode-runs, both compilers, no divergent ids.
Detail: `batch3/VERIFICATION.md`; harness `batch3/run_all.py`;
training file `batch3/corpus_tok_gemini_batch3.txt` (36 blocks,
must-rejects excluded), not yet wired into the trainer.

## Batch4 (2026-12-20)

`batch4/` — 40 float-register-pressure + struct-layout/
`addr()`-to-C + cross-target programs (ids 188–227) by
Gemini. As delivered 35/40 exact both modes x86-64, no
opt/no-opt divergence; manifest/spec-guess corrections
189/194/199, 196 rewritten within 6 argument registers,
224 match block arm rewritten via helper. After
corrections 80/80 x86-64; wasm 50/50; riscv64-linux
48/50 — 212 found a real tokc riscv64 bug (struct-by-value
call zeroes caller locals), not yet fixed. Detail:
`batch4/VERIFICATION.md`; harness `batch4/run_all.py`;
training file `batch4/corpus_tok_gemini_batch4.txt`
(30 blocks, must-rejects excluded), not yet wired into
the trainer.

## Batch5 (2026-12-20)

`batch5/` — 40 arena/modules/extern-C-ABI/strings+host
programs (ids 228–267) by Gemini. As delivered 38/40 exact
both modes x86-64, no opt/no-opt divergence; all 12
must-rejects correctly rejected. 246/247 declared
`fmt:[]u8` for `snprintf`, so the slice (ptr, len) pair
shifted the variadic args (246 printed `24-1-2-3-4-5`; 247
segfaulted, `%s` consuming the length as a pointer) —
declaration bugs per SPEC §9, fixed to `fmt:i64` +
`addr(fmt)`, plus 247's tag NUL-terminated via
`sub("tok!\0", 0, 4)` so `%s` stops while len stays 4 →
`tok!:4:99`. After corrections 80/80. Detail:
`batch5/VERIFICATION.md`; harness `batch5/run_all.py`;
training file `batch5/corpus_tok_gemini_batch5.txt`
(28 blocks, must-rejects excluded), not yet wired into
the trainer.

## Batch6 (2026-12-20)

`batch6/` — 40 regalloc-spill/clobber + inlining/tail-call +
peephole/control-flow programs (ids 268–307) by Gemini. As
delivered x86-64 68/80, riscv64-linux 52/64, wasm 50/64
mode-runs, no opt/no-opt divergence, all 8 must-rejects
correctly rejected, no new compiler bug: manifest arithmetic
corrected 269/270/273/289/293, 290's bare `ret` greedily took
the next line's `print(...)` as its value (fixed `ret;`), and
283's 100001-deep tail recursion is native-only — wasm has no
tail calls (documented), host-stack-bound under Node. After
corrections x86-64 80/80, riscv64-linux 64/64, wasm 62/64
(283 known). Detail: `batch6/VERIFICATION.md`; harness
`batch6/run_all.py`; training file
`batch6/corpus_tok_gemini_batch6.txt` (32 blocks,
must-rejects excluded), not yet wired into the trainer.

## Batch7 (2026-12-20)

`batch7/` — 40 wasm-parity programs (ids 308–347) by Gemini,
extracted from Erin's chat paste (no zip). As delivered
x86-64 70/80, wasm 70/80 mode-runs, no opt/no-opt or target
divergence, no new compiler bug: manifest corrected
322/323/332/335, 327's bare `ret` greedily took the next
line's `print(...)` (fixed `ret;`, same as batch6 290), 347
`sin` correctly rejected on wasm only (riscv link needs the
musl cross toolchain, absent in sandbox). tokc.py vs
tokc.tok wasm byte-parity: 78 identical + 2 reject-both,
0 diffs. After corrections x86-64 80/80, riscv64-linux
78/78, wasm 80/80. Detail: `batch7/VERIFICATION.md`;
harness `batch7/run_all.py`; training file
`batch7/corpus_tok_gemini_batch7.txt` (39 blocks,
wasm-reject excluded), not yet wired into the trainer.
