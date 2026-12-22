# Tok corpus — Kimi's contribution

Author-diverse Tok programs written by **Kimi**, relayed by Erin
(2026-12-21). Kimi's first delivery was a 110,897-byte thinking trace,
not programs; Erin then relayed batch 1 for real: 001-020 pasted in
chat, 021-050 as individual file downloads (no zip, upgrade prompts).

## Batches

- `batch1/` — ids 001-050: algorithms, data structures, strings, FSMs,
  money, dates, bit tricks, float/math builtins, closures, error values,
  arena, sims/games, hashing, matrices. As delivered 44/50 exact
  opt + `--no-opt`; five programs corrected in place (qualified match
  arms x2, DFA accept bug, >i64 literal, Life print order, CRC poly —
  see `batch1/VERIFICATION.md`). Final: **100/100 mode-runs**, no
  divergence, 0 exact dups vs other corpora, training file 50 blocks /
  32,271 chars. Not trainer-wired, not pushed.

Erin asked Kimi for 300 in batches of 50; batches 2-6 not yet received.

Trainer-wired in cycle 5 (`cycle5.py`, 2026-12-21): every-10th block held out, normalized-hash dedup vs all other corpora. See `cycle5_receipt.json`.
