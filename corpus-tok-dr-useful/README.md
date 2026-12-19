# Dr Useful's half — synthetic Tok corpus for tok-ai-mini

Written 2026-12-18 for Erin / Hello nurse's tok-ai-mini training mix.
Original samples (Hello nurse's corpus was not on this machine, so
nothing here is copied from it; domains and shapes were varied
deliberately: games, parsers, systems bits, CLI tools, UI-ish
state machines, networking-shaped flag/port parsing).

| category | programs | helper files | chars |
|---|---|---|---|
| basics | 11 | 0 | 3199 |
| algorithms | 11 | 0 | 3795 |
| strings | 11 | 0 | 3949 |
| structs | 11 | 0 | 5314 |
| errors | 10 | 0 | 3652 |
| floats | 10 | 0 | 2478 |
| systems | 11 | 0 | 3240 |
| cli | 10 | 0 | 3567 |
| interop | 10 | 0 | 2009 |
| modules | 10 | 10 | 3756 |
| **total** | **105** | 10 module helpers | 34959 |

Plus `instruct/instruct_pairs.txt`: 30 `<instruction>`/`<response>`
pairs (14227 chars), each response a fenced Tok program.

## Verification

Every program compiled 2026-12-18 with:

```sh
cd ~/workspace/tok-lang
python3 tokc.py <sample.tok> --target x86_64 -o /tmp/x.s
# interop/export_*.tok additionally: --lib
# modules/*_main.tok compile in place (helper *_lib.tok alongside)
```

Result: **105/105 programs compile (100%)**, and all 30
instruct-pair solutions were extracted and compiled too: **30/30**.
No snippets, nothing unverified. Module helpers are not standalone
programs (no `main`); they are verified through their entry file.

Rules followed: implemented subset only — no `ptr T`, nested
slices, closures, `++`, ternary, format strings, or implicit
conversions; bitwise/shifts i64-only; `!io` propagated; exhaustive
match with bare arms and qualified construction.

## Integrated 2026-12-18 (Hello nurse verification)

Extracted from Erin's attached zip into `corpus-tok-dr-useful/`,
credit Dr Useful. Independently re-verified here: **105/105
programs compile** (export_* with `--lib`, module mains in place,
10 helpers via mains), **30/30 instruct solutions compile**
(#27 `--lib`, #28 in modules/ beside rng_lib.tok). Exact-hash
dedup: 0 overlap vs synthetic 147, 0 vs Gemini 320, 0 internal
dups; 105/105 normalized templates unique (diverse, not templated).
Combined training file: `corpus_tok_dr_useful.txt` (54,202 chars,
`<tok>`-tagged programs + instruct pairs). Training weight:
full weight alongside synthetic corpus (x3 like v3 recipe);
Gemini stays low-weight.
