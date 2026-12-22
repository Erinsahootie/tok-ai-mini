# ChatGPT batch 6 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Zip contained 50 `.tok` files
(ids 251-300) + manifest.json/manifest.csv/README.md; csv and json
agree exactly on all 50 rows (manifest is a bare list with `id`
fields and bare filenames). ChatGPT's README honestly notes outputs
were reasoned from the supplied Tok documentation, not
compiler-executed, and that every program explicitly calls
`print("\n")` — the batch-5 newline reminder was addressed.

## As delivered: 49/50 exact both modes, no opt/no-opt divergence

98/100 mode-runs, no tokc bug found. The one failure was a manifest
miscount — program correct:

- **296 (ascii lowercase count)** — `text := "AbCxyz-9"` has four
  lowercase letters (b, x, y, z); program prints `4` both modes,
  manifest claimed `5\n`. Program kept as delivered, manifest
  corrected to `4\n` in json+csv.

Everything else was exact first try, newlines included: state/
traffic/counter 251-253, grid row/column/diagonal/border/
checkerboard/flatten/neighbors 254-260, bucket frequency/histogram/
first-unique/mode 261-264, interpolation/piecewise/clamp/step
265-270, base encode/decode/digit-sum 271-275, days/leap/weekday/
clock 276-280, DP stairs/coins/nonadjacent/grid-paths/frog
281-285, run-length/longest-run/prefix-xor/checksum/round-robin
286-290, queue/stack/bracket simulations 291-293, ASCII
digit/word/reverse/caesar 294-298, error-code select 299, final
total 300.

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs 2,110 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch6.txt`: 50 `<tok>` blocks, 11,164 chars.
This completes ChatGPT's 300 (batches 1-6, ids 1-300).

Honest size note: still small (8,756 bytes total, ~175/program vs
batch5's ~169 and Kimi batch1's ~645) — single-concept basics, less
training weight per batch, though topics reached DP/grid/queue/stack
simulations this time. Not trainer-wired, not pushed.
