# Tok corpus — DeepSeek's contribution

310 numbered Tok programs + 2 module helpers contributed by
**DeepSeek** (relayed by Joel/Erin via clubhouse notes,
2026-12-21), extracted exactly as written.

- `programs/ok/` 277 (+ math/text/a/b helpers), `programs/trap/` 10,
  `programs/reject/` 15, `programs/lib/` 8
- `run_all.py` — opt/no-opt agreement harness; `results.json`
- `VERIFICATION.md` — counts, classification, compiler bug found
- `corpus_tok_deepseek.txt` — 267 passing ok programs, `<tok>`-tagged,
  not yet trainer-wired

Headline: found missing `/=`/`%=` compound assignment in Tok;
fixed in both compilers (local, unpushed). 298/310 behave as
classified; 12 expected-fail are program-wrong or spec limits.

Trainer-wired in cycle 5 (`cycle5.py`, 2026-12-21): every-10th block held out, normalized-hash dedup vs all other corpora. See `cycle5_receipt.json`.
