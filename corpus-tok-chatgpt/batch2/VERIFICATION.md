# ChatGPT batch 2 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Uploaded manifest.json/manifest.csv/
README.md byte-identical to zip copies; csv and json agree exactly
on all 50 rows (manifest is a bare list this batch, unlike batch1's
wrapped object). ChatGPT's README honestly notes outputs were
reasoned from SPEC.md + llms.txt, not compiler-executed.

## As delivered: 48/50 exact both modes, no opt/no-opt divergence

Two failing ids, both ChatGPT manifest arithmetic errors — the
programs are correct, no tokc bug found:

- **058_frequency_count** — `xs=[1,3,1,2,3,1,0]`, counts by value
  0..3 are `1 3 1 2`, program prints `1 3 1 2 \n` both modes;
  manifest claimed `1 1 1 2 \n` (miscounted the three 1s).
- **091_count_vowels_in_ascii** — `"systems programming"` has vowels
  e, o, a, i = 4, program prints `4\n` both modes; manifest claimed
  `5\n`.

Manifest expected outputs corrected in place in both
`manifest.json` and `manifest.csv` (Gemini 154 precedent); programs
untouched, as delivered.

Everything else exact first try: sorts/search 051-055, prefix/range/
frequency/rotate/merge/dedup/partition/grouping 056-065, dot/
Manhattan/matrix/Pascal 066-072, Collatz/digits/palindrome/Armstrong/
binary 073-080, bit tricks/Gray/xor-swap 081-087, byte-string ops
088-096, struct/enum/closures 097-100.

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs 1,910 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch2.txt`: 50 `<tok>` blocks, 11,350 chars.

Honest size note: still small (8,734 bytes total, ~175/program vs
batch1's ~134 and Kimi batch1's ~645) — slightly meatier than
batch1, still single-concept basics, less training weight per batch.
Not trainer-wired, not pushed.
