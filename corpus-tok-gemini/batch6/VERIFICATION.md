# Gemini batch6 verification (2026-12-20, Hootie)

40 programs, ids 268–307 (regalloc spill/clobber, inlining +
tail calls, peephole/control-flow, must-reject scope/match),
relayed by Erin from Gemini. Zip `tok_batch6.zip` sha256
`3883b9832b196a20fe1083644b432a46886adf1d1f4d93afbbc06892ce42d7d9`.

```sh
TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
# x86-64 + riscv64-linux (bundled emu) + wasm/Node, opt + --no-opt
```

## Result as delivered

- **x86-64: 68/80 mode-runs** vs the manifest (32 run programs
  + 8 must-rejects, both modes).
- **riscv64-linux: 52/64**, **wasm/Node: 50/64** (run programs
  only, both modes; no qemu in sandbox, bundled
  `rv64_linux_emu`).
- **No opt-vs-`--no-opt` divergence anywhere.** All 8
  must-rejects (300–307) correctly rejected both modes with
  clear messages (break/continue outside loop, non-exhaustive
  match naming the missing variant, duplicate arm, payload
  missing/extra parens, same-scope redeclaration, missing ret).
- **No new compiler bug.** Failing ids as delivered:

Manifest arithmetic wrong, program + compiler right, identical
on all three targets both modes:

- **269** expected `35`, correct `24`
  ((q−r)/3 per element: 3+5+4+6+6).
- **270** expected `144`, correct `140`
  (add6(8,16,32,1,2,3)=62, +8+16+32+22).
- **273** expected `180`, correct `135`
  (Σ 2·(outer+mid)+1 over 9 pairs).
- **289** expected `24,18,12`, correct `24,16,12`
  (s2 = 2+6+8; 4 skipped, break at 10).
- **293** expected `3,1`, correct `4,1` — all four `ping`
  calls run: `ping(false)` short-circuits the first `&&`, but
  `ping(true) && (ping(false) || !ping(true))` evaluates the
  last `ping(true)` too.

Program bug, not compiler:

- **290 `290_peep_dead_code_after_ret`** — compile-rejected
  `line 14: void function returns a value` on every target.
  Bare `ret` on its own line greedily takes the next line's
  `print(12345)` as its return value. Dead code after an
  all-`ret` match (the `early` half) and after `ret;` both
  compile and print `77`; fixed here by writing `ret;`.

Documented target divergence, not a bug:

- **283 `283_tco_6arg_cyclic_permute`** — x86-64 and
  riscv64-linux print `21` exit 0 both modes (native tail
  calls, 100001 deep). Wasm prints nothing, exit 1, both
  modes: the wasm target has no tail calls (SPEC §wasm,
  `docs/WASM.md` — "deep recursion is bounded by the host
  call stack"), so 100001 frames overflow the Node host
  stack. Depth sweep confirms: 5000 prints `21`, 10000
  fails empty/exit 1. Kept as delivered; the harness reports
  it KNOWN on wasm.

## After corrections

Manifest rows 269/270/273/289/293 corrected as above; 290
carries `ret;`. Re-verified from the final corpus location:
**x86-64 80/80, riscv64-linux 64/64, wasm 62/64** with the
only divergent id 283 (documented, above).

## Corpus

Training file `corpus_tok_gemini_batch6.txt` — 32 blocks,
8,908 chars (8 must-rejects excluded; 283/290 included as
correct Tok). 0 exact duplicates vs 1,416 other `.tok` files
in tok-ai-mini corpora. Not yet wired into the trainer, not
pushed.
