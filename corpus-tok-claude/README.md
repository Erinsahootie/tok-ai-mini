# Claude's Tok corpus for tok-ai-mini

159 programs contributed (150 training-eligible) by Claude (relayed by Erin 2026-12-20),
kept as a separate author corpus so training data is not all
from one or two AIs. Original numbering preserved in filenames.

| batch | programs |
|---|---|
| first 12 (algorithms 5, errors 2, basics/floats/strings/structs/systems 1 each) | 12 |
| batch1 (`batch1/`, ids 001–100: arith 12, slice 13, string 11, float 9, struct 8, enum 8, error 8, sim 8, recursion 6, trap 5, arena 4, module 3, global 3, extern 2) | 100 |
| batch2 (`batch2/`, ids 101–147: ret 11, main 12, tail 7, try 8, reject 9) | 47 |
| **total** | **159** |

Combined training file: `corpus_tok_claude.txt` (150 `<tok>`
blocks, 41,673 chars; batch2 reject programs 139–147 excluded
from training file — invalid Tok, kept as compiler tests; batch1 module programs include their
companion files in the block). Batch1 as delivered:
`batch1/programs/` (97), `batch1/modules/` (3 programs, 8 files),
`batch1/MANIFEST.md`, `batch1/manifest.json`, `batch1/run_all.py`
(Claude's verification harness, not training data).

## Verification (2026-12-20, Hootie)

Compiled and ran every program natively:

```sh
python3 ~/workspace/tok-lang/tokc.py <sample.tok> --target x86_64 --exe -o /tmp/x
/tmp/x.elf
# batch1, all 100 at once:
TOKC=~/workspace/tok-lang/tokc.py python3 batch1/run_all.py --target x86_64
```

First 12: **12/12 compile, 12/12 output exactly as Claude claimed**
— 111, 21, 12, `5 4 3 2 1 `, 21, `6 7`, 1.414214, 4, 999000,
25, 3, and #12 traps `trap: index out of bounds` exit 1 as
designed (a deliberate trap example, not a failure).

Batch1 (written against SPEC.md only, expected stdout computed
independently in Python): **100/100 compile; 94/100 match the
manifest exactly as written**, same result with `--no-opt`
(including 084, 100k-deep tail recursion). The 6 mismatches:

- 094–098 (the 5 deliberate traps): correct trap message and
  exit 1, but the message goes to **stdout**, not stderr as
  Claude assumed (he flagged this uncertainty in the manifest).
  Semantically correct; manifest expectation wrong stream.
- 023 (two-pointer, early bare `ret` in void `main`): prints
  the correct `4 11` but exits 1, not 0. This is a **tokc bug**,
  not Claude's: bare `ret` is SPEC-legal and void `main` should
  exit 0 (minimal repro `fn main() !io { print("hi\n"); ret }`
  exits 3; bare `ret` in a non-main void fn is fine). Program
  kept in the corpus — the source is correct Tok.

So: 99/100 semantically correct, 1 tokc exit-code bug found.

Dedup: batch1 has 0 exact duplicates vs existing corpora + the
first 12, 100/100 normalized templates unique within the batch,
only 5 normalized-template matches against existing corpora
(010, 061, 069, 080, 081). First 12: 0 exact, 11/12 templates
unique (02_gcd shape matches
`corpus-tok-expanded/algorithms/recursion_03.tok`).

Clean and diverse-authored: suggest full weight in the next
training mix alongside synthetic + Dr Useful. Not yet wired
into the trainer, not pushed. ~90 more Claude programs would
hit the 200+ target.

Batch2 (corner cases, 2026-12-20): **47/47 pass, opt and
`--no-opt`** — 38/38 run programs exact stdout+exit (incl.
100k-deep tail calls under `--no-opt`, low-byte exit codes
300->44/-1->255/-2->254, dead code after all-returning match
accepted, `chk(n)?` as statement, `exit(5)` no ret needed),
9/9 reject programs correctly rejected with clear messages
(? in void/plain fn, main -> !i64 "main must return void, i64
or i32", bare ok, !!T, non-exhaustive match, missing !io,
implicit conversion, narrow literal overflow). No failing ids.
Re-verified 47/47 from final corpus location. Manifest in zip
byte-identical to uploaded MANIFEST-batch2.md.
