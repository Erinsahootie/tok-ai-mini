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
