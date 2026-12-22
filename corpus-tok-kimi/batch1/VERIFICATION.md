# Kimi batch 1 verification (2026-12-21)

Method: `run_all.py`, tokc.py x86_64, opt + `--no-opt`, exact stdout
from each header + exit 0.

## As delivered: 44/50 exact both modes, no opt/no-opt divergence

Failing ids, all Kimi bugs, no tokc bug found:

- **016 fsm_traffic, 018 fsm_pattern_ab** — compile-rejected both modes:
  match arms written qualified (`Light.Red =>`, `Ph.Astar =>`); Tok match
  arms take bare variants. Fixed to `Red =>` / `Astar =>` etc.
  (Construction `Light.Red` was fine and kept.)
- **018 (second bug, masked by the first)** — DFA set `acc = 0` only when
  a further character was processed in Dead, so entering Dead on the
  last character still accepted: `abba` printed `yes`, expected `no`.
  Fixed: transitions into Dead clear `acc`.
- **024 bit_reverse** — compile-rejected: array literal
  `12297829382473034410` does not fit i64. Fixed to the same bit pattern
  as i64, `-6148914691236517206`; expected first column updated to match,
  reversed value `6148914691236517205` unchanged.
- **041 sim_game_of_life** — printed each grid after advancing, so every
  `gen N` label showed generation N+1 (blinker phase flipped vs header).
  Fixed: print grid before computing the next generation.
- **046 hash_crc16** — CRC-16/CCITT poly written `4099` (0x1003) instead
  of `4129` (0x1021); printed `943f/671c`, header `29b1/514a` is correct
  for poly 0x1021 (checked independently). Fixed constant.
- **026 bit_swar_count** — not a bug: header has explanatory comment
  lines after the expected output; harness pins `swar 10\nloop 10\n`.

## After corrections

**100/100 mode-runs PASS, divergent ids []** (re-verified from final
corpus location). 0 exact duplicates vs all other tok-ai-model corpora.
Training file `corpus_tok_kimi_batch1.txt`: 50 `<tok>` blocks, 32,271
chars. Not trainer-wired, not pushed.
