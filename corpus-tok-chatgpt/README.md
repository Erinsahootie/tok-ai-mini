# Tok corpus — ChatGPT's contribution

Author-diverse Tok programs written by **ChatGPT**, relayed by Erin
(2026-12-21) as `tok_batch_001.zip` (50 programs + manifest.json/csv
+ README; separate uploads byte-identical to zip copies). Erin sent
SPEC.md + llms.txt with the ask, as she does each time.

## Batches

- `batch1/` — ids 01-50: basics, arrays/slices, bits, structs,
  enums/match, closures, float/math builtins, loops, globals,
  strings, arena, short-circuit. As delivered **49/50 exact** opt +
  `--no-opt`; one program corrected in place (04_countdown printed
  0 twice — see `batch1/VERIFICATION.md`). Final: **100/100
  mode-runs**, no divergence, 0 exact dups vs other corpora,
  training file 50 blocks / 8,929 chars. Programs are tiny basics
  (~134 bytes each), so less training weight than Kimi/Claude/
  Gemini batches. Not trainer-wired, not pushed.
- `batch2/` — ids 051-100: sorts/search, prefix/rotate/merge/
  partition, matrix, digits/Collatz, bit tricks, byte-string ops,
  struct/enum/closures. As delivered **48/50 exact** opt +
  `--no-opt`; both failures were manifest miscounts (58 frequency,
  91 vowels — programs correct), manifest corrected in place
  (see `batch2/VERIFICATION.md`). Final: **100/100 mode-runs**,
  no divergence, 0 exact dups vs other corpora, training file
  50 blocks / 11,350 chars. Still small (~175 bytes/program).
  Not trainer-wired, not pushed.
- `batch3/` — ids 101-150: array scans/pairs/runs, geometry/date/
  grade logic, enum/struct, closures, math builtins, arena, error
  values/`?`. As delivered **45/50 exact** opt + `--no-opt`; two
  manifest miscounts corrected (104, 116) and three programs
  rewritten (122-124 invented integer-literal `match` arms — not
  Tok; see `batch3/VERIFICATION.md`). Final: **100/100 mode-runs**,
  no divergence, 0 exact dups vs other corpora, training file
  50 blocks / 11,133 chars. Still small (~166 bytes/program).
  Not trainer-wired, not pushed.
- `batch4/` — ids 151-200: bit operations, divisibility/number
  theory, array statistics, matrix traversal, combinatorics,
  primes, ASCII text. As delivered **47/50 exact** opt +
  `--no-opt`; two programs fixed in place (157 amicable
  double-subtraction, 199 missing `i64(c)`) and one manifest
  miscount corrected (167 local maxima; see
  `batch4/VERIFICATION.md`). Final: **100/100 mode-runs**, no
  divergence, 2 exact dups vs ChatGPT's own batch2/batch3,
  training file 50 blocks / 9,037 chars. Smaller still
  (~148 bytes/program). Not trainer-wired, not pushed.
- `batch5/` — ids 201-250: array predicates/scans, adjacent
  analysis, interleave/zip/prefix products, divisors, bit
  packing/checksums, combinatorics, digit algorithms, piecewise,
  struct/enum/closures/globals. As delivered **0/50 exact** opt +
  `--no-opt` — every program omitted `print("\n")` while the
  manifest expected newline-separated output (49/50 values correct
  ignoring newlines); all 50 fixed in place and one manifest
  miscount corrected (230 checksum 694 -> 956; see
  `batch5/VERIFICATION.md`). Final: **100/100 mode-runs**, no
  divergence, 0 exact dups vs other corpora, training file
  50 blocks / 10,095 chars. Still small (~169 bytes/program).
  Not trainer-wired, not pushed.
- `batch6/` — ids 251-300: state/traffic/counter, grid sums/border/
  checkerboard/neighbors, frequency/histogram/mode, interpolation/
  piecewise/clamp, base encode/decode, date/clock, DP (stairs/coins/
  nonadjacent/grid paths/frog), runs/prefix-xor/checksum, queue/
  stack/bracket sims, ASCII ops. As delivered **49/50 exact** opt +
  `--no-opt` — newline reminder addressed, every program prints
  `print("\n")`; one manifest miscount corrected (296 lowercase
  count 5 -> 4, program correct; see `batch6/VERIFICATION.md`).
  Final: **100/100 mode-runs**, no divergence, 0 exact dups vs other
  corpora, training file 50 blocks / 11,164 chars. Still small
  (~175 bytes/program). Completes ChatGPT's 300 (ids 1-300).
  Not trainer-wired, not pushed.
- `batch7/` — ids 301-350: number theory (totient, Bezout, modular
  power/inverse), combinatorics (Pascal/Catalan/subset-sum),
  Kadane/majority/sliding windows, matrix saddle/spiral, graph
  BFS/DFS/components, state machines, ring buffers, ASCII
  tokenize/prefix/suffix. As delivered **50/50 exact** opt +
  `--no-opt` — first perfect ChatGPT batch, no corrections needed
  (see `batch7/VERIFICATION.md`). Final: **100/100 mode-runs**,
  no divergence, 0 exact dups vs other corpora, training file
  50 blocks / 13,222 chars. Biggest ChatGPT batch yet but still
  small (~214 bytes/program). ChatGPT total 350 (ids 1-350).
  Not trainer-wired, not pushed.
- `batch8/` — ids 351-400: statistics (running average, medians,
  pairwise min/max, longest runs, local peaks/valleys), matrix
  row/column/diagonal/identity/symmetric/border, bit-field/Gray/
  checksums, ASCII ops. As delivered **48/50 exact** opt +
  `--no-opt` — newline reminder addressed, every program prints
  `print("\n")`; two manifest miscounts corrected (380 border
  product 36288 -> 72576, 392 space count 5 -> 6, programs
  correct; see `batch8/VERIFICATION.md`). Final: **100/100
  mode-runs**, no divergence, 0 exact dups vs other corpora,
  training file 50 blocks / 10,839 chars. Small again
  (~165 bytes/program). ChatGPT total 400 (ids 1-400).
  Not trainer-wired, not pushed.

Trainer-wired in cycle 5 (`cycle5.py`, 2026-12-21): every-10th block held out, normalized-hash dedup vs all other corpora. See `cycle5_receipt.json`.
