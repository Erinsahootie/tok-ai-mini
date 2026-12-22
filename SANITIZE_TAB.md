# sanitize tab decision — analysis only (round AD, local, 2026-12-22)

**No behaviour change.** `bpe.sanitize` (identical copies in
tok-ai-model and rust-ai-mini), the Q2 elf, and every pack are
untouched. This prices Erin's options for the round-AA find:
the tab→two-spaces replace is dead code, and tab actually
becomes **one** space everywhere.

```python
def sanitize(t):
    return "".join(c if (32 <= ord(c) < 127 or c in "\n\x00")
                   else " " for c in t).replace("\t", "  ")
```

Tab (ord 9) fails the printable test and is already `" "`
before `.replace` runs, so the replace can never fire.
`tests/test_sanitize_tab.py` pins this exact behaviour in
both copies, so a future change is a deliberate, test-breaking
decision, not a drift.

## Measured facts (2026-12-22, sandbox)

- **Training corpora contain zero tabs.** Tok author corpora:
  0 tabs / 45,702 lines / 944,964 chars (2,278 files); tok-lang
  examples 0/313 lines. Rust source the phase-1 pack trained
  from (pluto, rustos, RustyIDE, risky, rustv checkouts):
  0 tabs / ~28.0M chars / 712,066 lines. So no pack has ever
  seen a tab under *either* mapping — sanitize's choice has
  never touched training, tokenizer merges, or any receipt.
  It only bites at inference, on tab-indented user files
  (foreign code pasted/opened in the IDE), and on future
  corpora if tabs ever enter them.
- **Indent meaning today:** 1 tab = 1 space = half a Tok
  indent level (2 spaces) or a quarter of a rustfmt level
  (4). 2 tabs read as 1 Tok level. The dead-code intent
  (tab→2 spaces) would make 1 tab = exactly 1 Tok level,
  still half a Rust level.
- **Ids diverge on every tabbed prompt** (both 771 FIM
  tokenizers, 5/5 probe samples): e.g. `"\n\tret"` encodes
  the whitespace chunk as one merged token today
  (Tok 193 / Rust 705) vs a different token under the intent
  (Tok 98 / Rust 95+97). `"a\tb"` today is `a SP b`; intent
  is `a 2SP b` (token 97 in both vocabularies). Whitespace
  runs are in-vocabulary: 2-space token exists in both,
  4-space and 8-space in Rust's, 3-space in both — canonical
  space indent is thoroughly in-distribution, tab-as-1-space
  is the odd one out.
- **Ghost output can never contain a tab:** BASE is printable
  ASCII + newline + doc-sep, no tab token exists. Accept
  inserts spaces regardless — consistent with Tok/Rust style,
  and unchanged by every option below except D.
- **bpc denominators** use `len(sanitize(text))`: tab counts
  1 char today, would count 2 under the intent, flattering
  bpc on tabbed held sets. No current held set has tabs, so
  no published number moves either way.

## Options (Erin's pick; default = A until she says)

- **A. Keep 1-space, delete the dead replace** (cleanup
  only, zero behaviour change; elf already mirrors actual
  behaviour, parity tests keep passing untouched). Honest
  code, tabbed files stay half-indent odd at inference.
  Cost: minutes. This is the only option that changes
  nothing measurable.
- **B. Fix sanitize to the intent (tab→2 spaces) everywhere**
  — Python copies + elf `bpe_encode` + parity re-run.
  Inference-only skew is mild (2-space indent is
  in-distribution; training never saw tabs, so there is no
  trained tab behaviour to break), and Tok tabbed files
  become exactly 1 level/tab. Rust tabbed files read as
  half-levels. Future training corpora with tabs would
  encode them as 2 spaces — merges/receipts then differ
  from today's, but only for tabbed data. Cost: small code
  change in 3 places + parity tests; no retrain needed for
  current packs. Best done *before* cycle 7 / phase-2
  training so those packs' corpora are encoded under the
  final rule, whatever it is.
- **C. Host-side expansion per language** (IDE expands tab
  to 2 spaces for Tok, 4 for Rust before building the
  prompt; sanitize untouched). Matches each language's
  canonical indent exactly, zero training/tokenizer impact,
  but adds a host rule the elf/Python seam must mirror
  (parity surface grows) and the buffer/ghost indent can
  disagree with the file's tabs on accept. Cost: slice-3/4
  host code + tests.
- **D. Real tab token** (BASE +1, vocab 772): cleanest
  semantics, biggest blast radius — tokenizer retrain,
  every pack invalid, pack format/vocab checks, elf +
  Python + receipts all move. Only worth it bundled with a
  from-scratch cycle that already retrains the tokenizer.

## Recommendation (judgment, not decided)

**B before cycle 7 / phase-2, A if Erin wants zero churn.**
The intent was Tok-correct, training is untouched either
way (zero tabs), and fixing it now means future packs never
inherit the half-indent reading. C is the fallback if Rust
tabbed files matter more than seam simplicity. D only with
a tokenizer retrain already on the table. Until Erin picks,
behaviour stays exactly as pinned by the tests.

## Round AH prep (2026-12-22, tests only, no decision)

`tests/test_sanitize_b_prep.py` (6/6) pre-builds option B:
reference `sanitize_b` (tab expanded before the printable
filter), invariants (differs from current exactly on tabs,
length delta = tab count, idempotent, B ids = canonical
2-space-token ids in both 771 tokenizers, ghost output
still tab-free), and source guards that all three flip
sites (both bpe.py copies, elf `char_id`/`is_space` +
comments) still carry today's behaviour — a partial flip
fails loudly. Elf note: `char_id` alone cannot emit two
space ids for one tab; B needs a pre-expand pass in
`bpe_encode` (chunking unchanged, tab stays whitespace).
Behaviour unchanged; A/B/C/D still Erin's pick.
