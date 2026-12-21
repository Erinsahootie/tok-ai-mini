# Gemini batch5 verification (2026-12-20, Hootie)

40 programs, ids 228–267 (arena/memory lifetime, modules,
extern C-ABI/export, strings/host builtins), relayed by Erin
from Gemini. Zip `tok_batch5.zip` sha256
`68b9d6480b68c7b5808958d7d01f9d4fd7a08be63fb2f1a46e599b2cc6cab39d`.
Helper modules (`lib_*.tok`, `sub240/leaf.tok`) live beside the
numbered programs in `programs/`.

```sh
TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py   # x86-64 opt + --no-opt
```

## Result as delivered: 38/40 exact in both modes (x86-64)

76/80 mode-runs vs the manifest (247 taken as `tok!:4:99` per
Gemini's own correction note — the zip already carried the
`%s` format fix; the manifest row still said `tok:4:99` and is
corrected here). **No opt-vs-`--no-opt` divergence.** All 12
must-rejects (242–245, 251–257, 267) correctly rejected with
clear messages (use-after-code, use cycle with the full cycle
path, duplicate decl, missing module, extern/export main,
extern `!T`, register budget ×2, missing `!io` ×2, bare
`ok(1)`). Arena traps 233–235 trap with the exact messages,
exit 1, both modes. Diamond `use` include-once, subdir
relative `use`, 9-arg stack spill intent, embedded-NUL
strings, host file/arg defined-failure forms all pass.

Failing ids as delivered — both are Gemini declaration bugs,
not compiler bugs (SPEC §9: a slice crosses as (ptr, len), so a
slice in the middle shifts later arguments; `printf`'s format
is `fmt:i64` + `addr(fmt)` in the SPEC example):

- **246 `246_ext_9args_stack_spill` — `fmt:[]u8` shifts the
  variadic args.** C sees `(buf, cap, fmt_ptr, fmt_len=24, 1,
  2, …)`, so the first `%ld` consumes the format length:
  printed `24-1-2-3-4-5` both modes, exit 0. Fixed by
  declaring `fmt:i64` and passing `addr(fmt)` — then it is a
  true 9-argument call spilling args 7–9 to the stack and
  prints `1-2-3-4-5-6`.
- **247 `247_ext_slice_shifts_args` — same `fmt:[]u8` shift,
  worse.** `%s` consumed `fmt_len` (10) as a pointer: segfault
  (exit −11) both modes. After the same `fmt:i64`/`addr(fmt)`
  fix, a second bug in the program surfaced: `tag := "tok!"`
  is not NUL-terminated, so `%s` read past the slice into
  rodata (`tok!trap: index out of bounds…`). Fixed with
  `tag := sub("tok!\0", 0, 4)` — pointer NUL-terminated for
  `%s`, slice length still 4 for the `%ld` — prints
  `tok!:4:99`, exactly Gemini's corrected expectation. This
  is the slice-shifts-args corner working as specified:
  `(tag_ptr, 4, 99)` → `%s:%ld:%ld`.

Manifest row 247 corrected to `tok!:4:99`; 246/247 programs
rewritten as above, same ids/filenames.

## After corrections: 80/80 x86-64, no divergent ids

Re-verified from the final corpus location with `run_all.py`.

## Corpus

Training file `corpus_tok_gemini_batch5.txt` — 28 blocks,
5,683 chars (12 must-rejects excluded; helper modules stay in
`programs/` for the module tests). 0 exact duplicates vs
1,369 other `.tok` files in tok-ai-mini corpora. Not yet
wired into the trainer, not pushed.
