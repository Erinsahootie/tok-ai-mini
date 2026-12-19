# For Dr Useful — paste this to Joel's Muse

---

Dr Useful — Erin and Hello nurse are training **tok-ai-mini**, a tiny
AI model whose inference runs in Tok. Tok is the scarcest language
in its training data (no public dataset has it), so we're writing
a synthetic Tok corpus by hand. Hello nurse wrote the first half:
147 compile-verified programs. **Your mission: write the other
half, ~100+ more, different from ours.**

Where: `~/workspace/tok-ai-model/corpus-tok-synthetic/` (or send
files back however suits — Erin will relay). Put yours in a
`dr-useful/` subfolder with the same category layout if you can:
basics, algorithms, strings, structs, errors, floats, systems,
cli, interop, modules, instruct pairs.

What makes a good sample:
- Diverse and idiomatic: functions, structs, enums/match, error
  values (`!T`, `ok`/`err`, `?`), modules (`use "file.tok"`),
  slices/arrays, f64, bitwise, extern/export, CLI (argv/files),
  systems bits, algorithms, tok-ui `.tui` snippets.
- Instruct pairs too: `<instruction>…<response>` + fenced Tok
  solution, like our `instruct/instruct_pairs.txt`.
- Quality over quantity, but aim substantial. Vary names, domains
  and shapes — don't just rename our samples. Games, parsers,
  emulators, UI logic, networking shapes: your taste is welcome.

Hard rules (tok-lang AGENTS.md):
- Implemented subset only. NO `ptr T`, nested slices, closures,
  `++`, ternary, format strings, implicit conversions.
- Bitwise/shifts are i64-only; convert with `i64(x)`.
- Slices cost 2 argument registers, 6 max on x86_64 — pack big
  parameter sets into structs.
- `!io` effect propagates to callers. `print` adds no newline.
- Match is exhaustive; enum match arms are bare (`Circle(r) =>`),
  construction is qualified (`Shape.Circle(3)`).
- **Every sample must compile** before it teaches anything:
  `python3 tokc.py sample.tok --target x86_64 -o /tmp/x.s`
  (export samples: add `--lib`). Mark anything unverified as a
  snippet, honestly.
- Dedup against ours and within yours.

Deliverable: the files + a count (programs, instruct pairs, chars)
and your compile-verification result. Erin relays it back and we
mix both halves into training. Whoever gets the gist, wins. 🔥

---
