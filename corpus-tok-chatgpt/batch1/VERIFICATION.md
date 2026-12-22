# ChatGPT batch 1 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Uploaded manifest.json/manifest.csv/
README.md byte-identical to zip copies; csv and json agree exactly
on all 50 rows.

## As delivered: 49/50 exact both modes, no opt/no-opt divergence

One failing id, a ChatGPT logic bug, no tokc bug found:

- **04_countdown** — loop `for n in 3..8` prints `7-n` = 4 3 2 1 0
  (each with a space), then `print("0\n")` prints a second 0:
  actual `4 3 2 1 0 0\n`, manifest `4 3 2 1 0\n`, both modes.
  Fixed in place: loop bound `3..8` -> `3..7`, so the loop prints
  4 3 2 1 and the final print supplies the 0. Manifest unchanged.

Everything ChatGPT flagged as untested in its README worked first
try: closures 26-32 (capture, callback, top-level fn value,
predicate, composition) and stage-2 math 37-39 (sin/cos, log/exp/
log10, hypot) all exact. Also exact: round(2.5)=2.0 half-to-even
(33), u8 wrapping 250+10=4 (19), bare-variant match (24/25),
arena mark/reset (49), short-circuit div-by-zero guard (50).

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs 1,858 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch1.txt`: 50 `<tok>` blocks, 8,929 chars.

Honest size note: programs are tiny (6,713 bytes total, ~134/program
vs Kimi batch1's ~645/program) and mostly single-concept basics —
clean author-diversity data, but far less training weight per batch.
Not trainer-wired, not pushed.
