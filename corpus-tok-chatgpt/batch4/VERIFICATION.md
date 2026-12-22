# ChatGPT batch 4 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Uploaded manifest.json/manifest.csv/
README.md byte-identical to zip copies; csv and json agree exactly
on all 50 rows (manifest is `{batch, programs}` with `id` fields
this batch). ChatGPT's README honestly notes outputs were reasoned
from SPEC.md + llms.txt, not compiler-executed.

## As delivered: 47/50 exact both modes, no opt/no-opt divergence

Three failing ids, no tokc bug found:

- **157 (amicable pair)** — program summed proper divisors
  (`sa=284`, `sb=220` for 220/284) then tested `sa - a == b &&
  sb - b == a`, subtracting the number a second time; printed
  `no\n` both modes vs manifest `amicable\n`. Program fixed in
  place to `sa == b && sb == a`; manifest unchanged.
- **167 (local maxima)** — `xs=[1,5,2,7,3,4,1]` has three local
  maxima (5, 7, 4); program prints `3\n` both modes, manifest
  claimed `2\n` (miscount). Program kept as delivered, manifest
  corrected to `3\n` in json+csv.
- **199 (string byte checksum)** — compile-rejected both modes:
  `total += c` over `for c in s` — `c` is u8, no implicit
  conversion to i64. Fixed in place to `total += i64(c)`;
  prints `302\n` (84+111+107) as manifest claimed.

Everything else exact first try: bit operations 151-154/161-164,
divisibility/number theory 155-160/185-195, array statistics
165-178, matrix traversal 179-184, ASCII text 196-198/200.

## After correction

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 duplicates within batch; 2 exact duplicates vs
2,010 .tok files in all other tok-ai-model corpora, both repeats of
ChatGPT's own earlier batches: 179.tok == batch2
069_matrix_diagonal_sum.tok, 171.tok == batch3
116_weighted_sum.tok. Training file
`corpus_tok_chatgpt_batch4.txt`: 50 `<tok>` blocks, 9,037 chars
(includes those two repeats).

Honest size note: smaller still (7,388 bytes total after fixes,
~148/program vs batch3's ~166 and Kimi batch1's ~645) —
single-concept basics, less training weight per batch, and now
repeating itself. Next ask should keep pushing longer
multi-function programs and no repeats of earlier batches. Not
trainer-wired, not pushed.
