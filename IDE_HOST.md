# IDE host embedding — design + prototype (round T, local, 2026-12-22)

Code: `ide_host.py`, tests `tests/test_ide_host.py` (11/11 after round V).
**Not wired into tok-native-ide or tok-web-ide.** Flag default
**off**; nothing pushed, AIO untouched, no training. This is
the host half of the `ide_fim.py` seam (IDE_FIM.md), prototyped
in Python so the Tok host mirrors a tested state machine
instead of inventing one inside `ide.tok`.

## Defaults (measured seam defaults, unchanged)

| knob | default | why |
|---|---|---|
| enabled | **False** (`TOK_IDE_AI=1` to enable) | Erin's call; off = editor identical to today, backend never called, no pack load |
| fmt | `psm` | trained format; SPM untrained, L2R flip not decided |
| max_new | 16 | cap16 (rounds H/O) |
| no_repeat_ngram | 4 | cleared bar, both backends |
| cache_lam | 0.0 greedy | TF win didn't transfer to greedy (G/H/J) |
| debounce | 250 ms | judgment, unmeasured — tune on-box |
| min_prefix | 3 chars | avoid firing on empty/new file |

Round Q's **L2R + cache lam=0.08** is ready as the explicit
`HostConfig.l2r_cache()` profile. It is not the default;
adopting it (or SPM, or cycle-7) is Erin's pick among the
priced options.

## State machine (GhostSession)

`disabled → idle → debouncing → pending → ghost`, all time
injected in ms (host owns the clock; tests are deterministic).

- `on_edit(text, cursor, now)`: typing the ghost's head char
  consumes it (ghost shrinks, no new request); any other
  edit/cursor move invalidates the ghost and re-arms debounce.
- `begin(now) → (token, prefix, suffix)`: async seam. Real host
  runs the backend off the UI thread (Q2 elf subprocess or
  in-process Tok inference) and calls `complete(token, result)`.
  **Stale tokens are discarded** — an edit or disable mid-flight
  means the result is never shown. `poll(now)` is the
  synchronous prototype driver (begin+run+complete).
- `accept()` inserts the whole ghost at the cursor and returns
  `(text, cursor)`; the buffer is never mutated before accept,
  so undo/selection semantics stay the editor's. Partial
  (word/line) accept: round V below.
- `dismiss()` clears and does not re-arm (Esc means no).
- Suppression, counted in `stats`: empty/whitespace ghost,
  >512 chars, leaked `<fim_*>`/doc-sep text, backend exception
  (never raises into the editor — host logs, ghost just absent).

## Embedding into the real IDEs (next step, Erin's call)

- **tok-native-ide** (`ide.tok`, cursor+anchor selection model
  already): mirror GhostSession in Tok — ghost rendered as
  dimmed text after cursor without entering the buffer,
  Tab=accept / Esc=dismiss (check existing Tab binding first),
  backend = Q2 elf `--greedy-ids` subprocess (pack path from
  settings, absent pack = feature silently unavailable, flag
  still off by default). Inference must not block the X11 event
  loop: subprocess + poll, token = generation counter.
- **tok-web-ide** (`index.html` textarea): same state machine
  in JS, ghost via overlay div aligned to textarea metrics
  (textarea cannot render inline ghost), backend = tok-ai.js
  or fetch to a local server. Overlay alignment is the fiddly
  part; native first is the cheaper proof.
- Either host: settings toggle writes the flag; first enable
  shows which pack/format/cap is live (PSM cap16) so a bad
  suggestion is attributable, not mysterious.

## Not done / owed

- No latency measurement this round (sandbox load ~2.4–3.7;
  quiet-latency only if load low). Debounce 250 ms and the
  elf-per-request cost are unpriced on Joel's box — measure
  before enabling by default anywhere.
- (Round T list; partial accept / settings file / pack
  discovery landed in round V below. Multi-line ghost
  rendering + settings UI still owed.)

## Round V additions (2026-12-22, local only)

`tests/test_ide_host.py` now 11/11. Still not wired into
either IDE; flag default off, PSM cap16 unchanged.

- **Partial accept** `accept_partial("word"|"line")`: word =
  leading spaces/tabs + one word run or single punctuation
  char (leading newline taken with its indent); line =
  through first newline inclusive. Accepted head enters the
  buffer, remainder stays as ghost; returns
  `(text, cursor, remaining)`. Suggested bindings when wired:
  Tab = whole accept, Ctrl+Right / Alt+Tab = word (check
  existing bindings first — host UX, Erin's call).
- **Settings** JSON: `load_settings`/`save_settings`
  (atomic write). Missing file = defaults off; corrupt or
  typo'd file (unknown key, wrong type) raises and the host
  stays off — never guesses. `TOK_IDE_AI=0` env is a kill
  switch over a saved enable; `TOK_IDE_AI_PACK` overrides
  the saved `pack_path`. No settings UI yet; the file is
  the seam the toggle will write.
- **Pack discovery** `discover_pack` / `resolve_host_config`:
  order explicit `pack_path` > `TOK_IDE_AI_PACK` > known
  candidate names per language in search dirs
  (tok: `weights_medium_cycle6.int8.bin`,
  `tok_ai_mini.int8.bin`; rust:
  `weights_rust_phase1.int8.bin`, `rust_ai_mini.int8.bin`).
  Header-only TOKGPTQ2 validation (36-byte read, sane cfg);
  full CRC is `verify_pack_crc()` for first-enable checks.
  Explicit/env bad pack raises (no silent fallback to a
  different model); searched bad candidates are skipped.
  Enabled-but-no-pack resolves to **disabled** with a status
  string naming the reason. Verified read-only against both
  real sandbox packs (header + CRC clean).

Still owed: wiring into tok-native-ide (Erin's pick of
format/profile first), latency on Joel's box (sandbox load
~3.1–3.7 this round — quiet-latency skipped again), settings
UI, multi-line ghost rendering rules.
