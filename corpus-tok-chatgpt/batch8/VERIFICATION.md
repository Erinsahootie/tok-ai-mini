# ChatGPT batch 8 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Zip contained 50 `.tok` files
(ids 351-400) + manifest.json/manifest.csv/README.md; csv and json
agree exactly on all 50 rows (manifest is a bare list with `id`
fields and bare filenames). ChatGPT's README honestly notes outputs
were reasoned from the Tok documentation, not compiler-executed,
and that every program explicitly calls `print("\n")` — the
batch-5 newline reminder was addressed again.

## As delivered: 48/50 exact both modes, no opt/no-opt divergence

96/100 mode-runs, no tokc bug found. Both failures were manifest
miscounts — programs correct, manifest corrected in place in both
json and csv (Gemini 154 precedent), programs untouched:

- **380_matrix_border_product** — border of 1..9 (all but centre 5)
  is 1*2*3*4*6*7*8*9 = **72576**; manifest claimed `36288`
  (exactly half).
- **392_ascii_space_count** — `"a  b c   d"` has 2+1+3 = **6**
  spaces; manifest claimed `5`.

Everything else exact first try, newlines included: statistics
(running average, mean, range, medians, below-mean, cumulative/
alternating products, pairwise min/max, insert position, equal
pairs, distinct, frequency, first/last index, longest runs, local
peaks/valleys, circular sum) 351-370, matrix row maxima/column
minima/row+column swap/diagonal sums/identity/symmetric/row-column
total/border product 371-380, bits (popcount, trailing zeros,
lowest set bit, power-of-two, bit-field extract/insert, Gray
encode/decode, xor/modular checksums) 381-390, ASCII (upper/space
counts, replace spaces, trim, is-decimal, parse decimal, format
pair, vowels, palindrome) 391-399, batch checksum 400.

## Final

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location after manifest corrections). 0 exact duplicates vs
2,210 .tok files in all other tok-ai-model corpora, 0 within batch.
Training file `corpus_tok_chatgpt_batch8.txt`: 50 `<tok>` blocks,
10,839 chars. ChatGPT total now 400 programs (batches 1-8,
ids 1-400).

Honest size note: smaller again (8,252 bytes total, ~165/program
vs batch7's ~214 and Kimi batch1's ~645) — single-concept basics,
less training weight per batch. Not trainer-wired, not pushed.
