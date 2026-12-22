# ChatGPT batch 3 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Uploaded manifest.json/manifest.csv/
README.md byte-identical to zip copies; csv and json agree exactly
on all 50 rows (manifest is a bare list, like batch2). ChatGPT's
README honestly notes outputs were reasoned from SPEC.md + llms.txt,
not compiler-executed.

## As delivered: 45/50 exact both modes, no opt/no-opt divergence

Five failing ids, no tokc bug found:

- **104_first_repeated_value** — `xs=[6,3,8,2,3,6]`, program scans
  by first occurrence and prints `6\n` both modes; manifest claimed
  `3\n` (the value whose second occurrence comes earliest — a
  different reading of "first repeated"). Program kept as delivered,
  manifest corrected to `6\n` in json+csv.
- **116_weighted_sum** — `1*3+2*1+3*4+4*1+5*5 = 46`, program prints
  `46\n` both modes; manifest claimed `42\n` (arithmetic miscount).
  Manifest corrected to `46\n` in json+csv.
- **122_days_in_month / 123_grade_from_score /
  124_piecewise_integer_function** — compile-rejected both modes:
  `line 3: expected name, got <literal>`. ChatGPT invented
  integer-literal `match` arms (`1 => 31, ... _ => 0`); Tok `match`
  is enum/error-variant only (SPEC §8), no literal patterns. All
  three rewritten in place as if/else chains with identical
  semantics and expected outputs (`29 30\n`, `66\n`, `30 -1\n`);
  123 also needs `i64('B')` — char literals are u8, no implicit
  conversion to the i64 return.

Everything else exact first try: array scans/pairs/runs/predicates
101-117, geometry/triangle/leap-year 118-121, enum/struct
125-130, closures 131-135, math builtins incl. stage-2
hypot/sin/cos/exp/log/pow and round-half-to-even 136-146, arena
mark/reset 147, error values + `?` propagation 148-150.

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs 1,960 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch3.txt`: 50 `<tok>` blocks, 11,133 chars.

Honest size note: still small (8,311 bytes total after fixes,
~166/program vs batch2's ~175 and Kimi batch1's ~645) —
single-concept basics, less training weight per batch. Next ask
should keep pushing longer multi-function programs, and warn
ChatGPT off integer-literal match arms. Not trainer-wired, not
pushed.
