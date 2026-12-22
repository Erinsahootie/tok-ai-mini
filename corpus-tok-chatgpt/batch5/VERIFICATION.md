# ChatGPT batch 5 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Uploaded manifest.json/manifest.csv/
README.md byte-identical to zip copies; csv and json agree exactly
on all 50 rows (manifest is a bare list with `program` fields).
ChatGPT's README honestly notes outputs were reasoned from the
supplied Tok documentation, not compiler-executed. Verified after
batch4 (ids 151-200) was filed.

## As delivered: 0/50 exact both modes, no opt/no-opt divergence

Every program compiled and ran, but none matched the manifest
exactly, no tokc bug found:

- **All 50 programs omitted `print("\n")`.** Tok `print` adds no
  newline, yet the manifest expects newline-separated output for
  every program (e.g. 201 printed `332` vs manifest `3\n3\n2\n`;
  213 printed `123456` vs `1\n2\n3\n4\n5\n6\n`). ChatGPT wrote
  this batch as if `print` terminated the line, unlike batches
  1-4. Ignoring newlines, **49/50 values were correct**. All 50
  programs fixed in place by adding `print("\n")` after each of
  the 59 `print(...)` sites (standalone lines and one-line
  `for ... { print(x); print("\n") }` loops); manifest intent
  preserved.
- **230 (rolling checksum)** — the one wrong value even ignoring
  newlines: `h = (h * 31 + x) % 1000` over `[12, 7, 25, 4, 18]`
  gives 12, 379, 774, 998, **956**; program prints `956` both
  modes, manifest claimed `694\n` (arithmetic miscount). Program
  kept, manifest corrected to `956\n` in json+csv.

Everything else was value-correct first try: array predicates/scans
201-212, interleave/zip/difference/prefix-product 213-219,
multiplication row 220, divisors/perfect/lcm 221-225, bits/packing/
checksum 226-230, squares/triangular/lattice/combinatorics 231-238,
digit algorithms 239-243, piecewise/clamp 244-245, struct/enum/
closures/global 246-250.

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs 2,060 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch5.txt`: 50 `<tok>` blocks, 10,095 chars.

Honest size note: still small (8,446 bytes total after fixes,
~169/program vs batch4's ~148 and Kimi batch1's ~645) —
single-concept basics, less training weight per batch. Next ask
should keep pushing longer multi-function programs, no repeats of
earlier batches, and remind ChatGPT that Tok `print` adds no
newline. Not trainer-wired, not pushed.
