# Gemini batch7 verification (2026-12-20, Hootie)

40 programs, ids 308–347 (wasm linear memory/memory.grow,
integer traps/narrow/shifts, f64 IEEE + print format,
aggregates/error unions/host imports, stage-2 libm reject),
relayed by Erin from Gemini. No zip attached — Erin had no
time to run Gemini's bash blocks, so programs were extracted
from the chat paste (`chat.read_messages`, main chat) into
`programs/`, exactly as pasted, then corrected as below.

```sh
TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
# x86-64 + riscv64-linux (bundled emu) + wasm/Node, opt + --no-opt
```

## Result as delivered

- **x86-64: 70/80, wasm/Node: 70/80 mode-runs** vs the
  delivered manifest. riscv64-linux same failing ids
  (347 excluded there, see below).
- **No opt-vs-`--no-opt` divergence, no target divergence**
  among run programs. **No new compiler bug** — in
  particular the classic wasm traps Gemini targeted all
  behave: `INT64_MIN / -1` and `% -1` wrap without trapping
  (318, both modes, all targets), same i32 (319), div/mod
  by zero trap identically (320/321), arena/OOB traps
  identical (313–317), f64 min/max NaN + signed zero
  (329/330/334), memory.grow page crossing (308/309).
- Failing ids as delivered, all manifest/program, not tokc:

Manifest arithmetic/format wrong, program + compiler right,
identical on all targets both modes:

- **322** expected `-128,255,128`, correct `128,255,128`
  (`i32(127)+1` does not wrap; manifest thought i8).
- **323** expected `1,0,-1,-2`, correct
  `1,-9223372036854775808,-1,-2` (`1 << (-1 & 63)` is
  `1 << 63`, not 0).
- **332** expected `0.0001,9.9999e-05,1e+15,...`, correct
  `0.0001,9.999e-5,1.0e15,inf,-inf,nan` (Tok float print
  format, same lesson as batch4 199).
- **335** expected `19.625`, correct `24.75`
  (((2·1.5+3)·1.5+4)·1.5+5.25).

Program bug, not compiler:

- **327 `327_wasm_void_early_ret_exit0`** — compile-rejected
  `line 3: void function returns a value` on every target:
  bare `ret` on its own line greedily takes the next line's
  `print("never")` as its value (same as batch6 290).
  Fixed here by writing `ret;` → prints `done`, exit 0.

Environment limit, not a compiler result:

- **347 `347_reject_wasm_stage2_sin`** — wasm correctly
  rejects both modes with the clear libm message; x86-64
  runs it, prints `0.841471`. riscv64-linux assembly is
  emitted (`call sin`) but linking needs the musl cross
  toolchain, absent in the sandbox (present on Joel's box
  at `/opt/riscv64-linux-musl-cross`), so riscv 347 is
  excluded from the harness counts.

## tokc.py vs tokc.tok wasm byte-parity

Self-hosted compiler built stage-0 style
(`tokc.py tokc.tok --target x86_64 --elf`), then all 40
programs compiled `--target wasm` opt + `--no-opt` by both
compilers: **78/80 byte-identical .wasm, 2/80 reject-both**
(347 both modes, same libm message modulo filename prefix),
**0 diffs**.

## After corrections

Manifest rows 322/323/332/335 corrected as above; 327
carries `ret;`. Re-verified from the final corpus location:
**x86-64 80/80, riscv64-linux 78/78, wasm/Node 80/80
mode-runs, divergent ids []** (347 riscv excluded, above).

## Corpus

Training file `corpus_tok_gemini_batch7.txt` — 39 blocks,
6,337 chars (347 wasm-reject excluded). 1 exact duplicate
vs 1,456 other `.tok` files in tok-ai-mini corpora: 333 is
byte-identical to batch4 `198_flt_div_zero_no_trap.tok`.
Not yet wired into the trainer, not pushed.
