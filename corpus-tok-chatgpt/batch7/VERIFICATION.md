# ChatGPT batch 7 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from `manifest.json` + exit 0. Zip contained 50 `.tok` files
(ids 301-350) + manifest.json/manifest.csv/README.md; csv and json
agree exactly on all 50 rows (manifest is a bare list with `id`
fields and bare filenames). ChatGPT's README honestly notes outputs
were reasoned from the supplied Tok documentation, not
compiler-executed, and that every program explicitly calls
`print("\n")` — the batch-5 newline reminder was addressed again.

## As delivered: 50/50 exact both modes, no opt/no-opt divergence

100/100 mode-runs, no tokc bug found, no corrections needed — the
first ChatGPT batch to land perfect as delivered (batches 1-6 were
49, 48, 45, 47, 0-newlines, 49). Programs and manifest are filed
exactly as delivered.

Everything was exact first try, newlines included: number theory
(fibonacci table, prime gap/factors, totient, perfect/abundant,
lcm, Bezout, modular power/inverse) 301-310, combinatorics
(Pascal row, binomial, Catalan, subset-sum count/exists,
permutation parity, inversions) 311-317, array algorithms
(majority, Kadane, max-product, two/three-sum, sliding windows)
318-324, matrix transpose/trace/scalar-add/multiply/saddle/spiral
325-330, graph degree/edges/isolated/triangles/path/BFS/DFS/
component/indegree/relax 331-340, state machine/debounce/run
detector/event window/circular + ring buffers 341-346, tokenize/
prefix/suffix 347-349, final total 350.

## Final

**100/100 mode-runs PASS, divergent ids []** (verified from final
corpus location). 0 exact duplicates vs 2,160 .tok files in all
other tok-ai-model corpora, 0 within batch. Training file
`corpus_tok_chatgpt_batch7.txt`: 50 `<tok>` blocks, 13,222 chars.
ChatGPT total now 350 programs (batches 1-7, ids 1-350).

Honest size note: still small but the biggest ChatGPT batch yet
(10,681 bytes total, ~214/program vs batch6's ~175 and Kimi
batch1's ~645) — topics reached graph BFS/DFS and Kadane this
time, still single-concept basics, less training weight per batch.
Not trainer-wired, not pushed.
