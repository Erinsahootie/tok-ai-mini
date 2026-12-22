# tok-native-ide ghost wiring — code-read plan (round Y, local, 2026-12-22)

**Slices 1-4 landed local (rounds AA/AC/AE/AG), flag stays
default-off, no default-on anywhere, nothing pushed, AIO
untouched. Backend is the real Q2 elf subprocess (slice 4);
the stub survives only as the labelled --demo-ghost
fallback when no elf/pack is discoverable.** This is the code-read
of `~/workspace/tok-native-ide/ide.tok` (4,384 lines, v0.3.1)
against the tested Python reference (`ide_host.py` GhostSession,
IDE_HOST.md rounds T/V), so the wiring round mirrors a state
machine instead of inventing one in Tok. Line numbers are
ide.tok as read 2026-12-22; `tests/test_native_wiring_plan.py`
fails loudly if the load-bearing facts below drift.

Defaults carried in unchanged (Erin's flip call, not this doc):
enabled **off** (`TOK_IDE_AI=1` only), PSM, cap16,
no_repeat_ngram 4, cache_lam 0.0 greedy, debounce 250 ms
(unmeasured judgment), min_prefix 3 chars. Round-Q L2R +
cache 0.08 stays an explicit profile, not a default.

## What already exists (reuse, don't rebuild)

- **Config pattern**: `load_ai_config()` (ide.tok:2420) reads
  `~/.config/tok-ide/ai.conf` key=value, env wins
  (`apply_ai_env`/`getenv` extern :89, `copy_cstr` :2404).
  Ghost config mirrors it: `TOK_IDE_AI` / `TOK_IDE_AI_PACK`
  env over `~/.config/tok-ide/ghost.conf` (separate file from
  ai.conf — the AI panel's provider key must never share a
  file a settings toggle rewrites). Parse strict like
  ide_host.load_settings: unknown key / bad value = feature
  stays off + status line naming it, never a guess.
  `TOK_IDE_AI=0` is a kill switch over a saved enable.
- **Subprocess pattern**: `ai_send()` (:3091) writes request
  to /tmp, runs `system()` (:88), reads result file with
  arena mark/reset. Same shape for the elf, minus the secret
  handling (no key; still no shell interpolation of user text
  — prefix/suffix go in files, paths are fixed/validated).
- **Insert/undo**: `insert_str` (:859) → `edit_replace`
  (:780, kind 0 = never coalesces, chunked >2 KiB) is exactly
  accept(): one undo delta, cursor lands after the ghost,
  selection cleared. Buffer `text`/`text_len`/`cursor`
  (:158-160), selection anchor+cursor (:166, `has_sel` :627).
  Ghost text must never enter `text` before accept — dirty,
  token counter (`count_tokens` in draw), save, and F12 index
  all read `text`, so display-only is automatically clean.
- **Draw**: `draw()` (:1470) renders editor lines via
  `draw_code_line(ex+44, ly, start, i)` (:1582), cursor block
  after (:1588). Fixed-width font (`char_w`), preallocated
  scratch, **draw allocates nothing** (:241-243 — bump arena
  cannot reclaim). Ghost draw = one more `draw_buf` in
  C_MUTED (:137) on the cursor line, same discipline.
- **Selftest**: `--selftest` (:3428, ~139 `check(` calls) is
  headless and logic-only — the natural home for ghost state
  machine checks (below). `--demo`/`--screenshot` for the
  visual proof Erin judges.

## The three real blockers (found by reading, priced)

1. **Blocking event loop, no clock.** `main()` (:4189) sits in
   `XNextEvent(dpy, ev)`; externs are Xlib + `system`/`getenv`/
   `memcpy` only (:48-107) — no timer, poll, sleep, or clock.
   Debounce (250 ms after last edit) and async completion
   polling cannot work as-is: with no keystrokes, nothing
   wakes the loop. Fix, smallest first: add
   `extern fn clock_gettime` + `usleep` and restructure the
   loop to `XPending` (:66, already declared) + sleep-5ms
   when a debounce/result is outstanding, blocking
   `XNextEvent` otherwise (idle CPU stays zero when the
   feature is off or settled — non-negotiable). Alternative:
   `poll()` on `XConnectionNumber(dpy)` with timeout = time
   to next deadline; cleaner, one more extern, fd plumbing.
   Either is a main-loop change touching every event path —
   its own slice with selftest + demo proof, feature still off.
2. **No BPE in the IDE.** The elf's `--greedy-ids` needs token
   ids; ide.tok has no encoder/decoder and the pack's merges
   (671) live in the pack. Two routes:
   - **Elf-side FIM text mode (recommended)**: new
     `--greedy-fim <pack> <prefix_file> <suffix_file> <n>
     [fmt stop no_repeat cache_lam]` in tok_ai_mini_q2.tok,
     reusing its tested `bpe_encode` (:353), pack merges,
     stop/no-repeat/cache machinery, printing ghost *text*.
     IDE writes prefix/suffix temp files (ai_send pattern),
     reads ghost text. Truncation-to-ctx must mirror
     ide_fim.build_prompt exactly (budget = ctx-3-max_new,
     suffix ≤40%, prefix tail) — port + parity test vs Python
     on fixed cases, ids==Python style. One BPE implementation
     total, no drift.
   - Port BPE encode/decode + pack-merge parsing into ide.tok:
     duplicates ~200 lines of subtle code in a second repo,
     drifts from the elf, only win is no temp files. Not
     recommended.
3. **Key conflicts are real.** Tab (:2029) is always
   `indent_selection(false)`, Shift+Tab outdent; Esc (:2005)
   closes AI panel / clears selection; Ctrl+Right (:1992) is
   word_jump. Ghost bindings must be *conditional on a visible
   ghost* (standard, but it is a behaviour change Erin
   approves): Tab = accept whole **only when ghost shown**,
   else indent exactly as today; Esc = dismiss ghost first,
   else today's chain; Ctrl+Right = accept word only when
   ghost shown, else word_jump. Selection present = no ghost
   ever (GhostSession invalidates on selection; also Tab with
   selection must keep indenting). Typing the ghost's head
   char consumes it (insert_byte path), any other edit/cursor
   move invalidates + re-arms debounce — hook points are
   `editor_key` (:1970) entry and `handle_button` cursor
   placement, i.e. one `ghost_on_edit()` call after any
   mutation, comparing cursor+text_len+head char, not hooks
   inside every edit primitive.

## Async shape (no threads in Tok)

Mirror ai_send's file pattern, backgrounded:
`system("<elf> --greedy-fim ... > /tmp/tok-ide-ghost-<gen>.txt
2>/dev/null; echo $? > /tmp/tok-ide-ghost-<gen>.code &")` —
generation counter = GhostSession token. Loop poll (blocker 1)
checks the `.code` file; result shown only if gen is still
current (stale = discarded, file unlinked). Timeout: if no
code file after e.g. 2 s, abandon gen (elf is short-lived;
a hung elf must not wedge the editor — next request uses a
new gen, old process finishes into a file nobody reads).
Pack/elf discovery mirrors ide_host.discover_pack: explicit
path > env > candidate names beside the IDE binary / cwd;
absent pack or elf = feature silently unavailable, status
line says so once on enable attempt, editor identical to
today. First enable shows pack + `PSM cap16` in status so a
bad suggestion is attributable.

Multi-line ghost: cap16 middles can contain newlines.
Slice 1 renders **first line only** (dimmed, clipped to pane
width — draw_code_line already clips by construction if we
pass the clipped length; text after cursor on that line is
overdrawn by ghost, which is the standard ghost look but
must be Erin's visual call from a screenshot). Full
multi-line rendering (pushing following lines down) changes
editor geometry/scroll math — separate slice, not slice 1.

## Slices (each: selftest checks + demo/screenshot, flag off)

1. **Elf `--greedy-fim`** + parity tests vs ide_fim Python
   (same pack/cases → same ghost text). No IDE change.
   **DONE round AA 2026-12-22 local** (tests/test_greedy_fim.py
   5/5, both packs; see IDE_FIM.md rounds AA+AB for the exact
   contract, "-" empty-side sentinel, 8192-byte encode cap).
   Slice 2 done round AC (below); flag still default-off.
2. **Loop wakeup** (clock/usleep or poll externs, XPending
   drain) with feature absent — prove idle behaviour and
   event handling unchanged (`--selftest`, `--demo`, on-box
   typing feel is Erin's). **DONE round AC 2026-12-22 local**:
   `clock_gettime`+`usleep` externs, monotonic-ms deadline
   (`wake_deadline_ms`, default -1 disarmed, nothing arms it),
   pure `wake_wait_ms` (disarmed/clock-failed = block, due =
   0, else sleep capped 5 ms), `wake_arm/disarm/poll` (fires
   exactly once, clock failure disarms rather than spins).
   Loop: armed + `XPending==0` sleeps/fires, queued events
   always win; disarmed is one compare (`&&` short-circuits)
   then blocking `XNextEvent` as before. Selftest 146→158
   PASS (12 wake checks), `--demo` ok under Xvfb, strace
   disarmed shows no nanosleep/clock syscalls. Find: shipped
   binary already redraw-wakes ~1.7k poll/s idle under Xvfb
   (pre-existing, both binaries; may be Xvfb-only — on-box
   typing/idle feel is Erin's, not claimed). **Resolved
   round AF**: root cause was `draw()`'s `XCopyArea`
   queueing NoExpose (14) every frame (GC
   graphics_exposures default on; 4,858 in 5 s, ~970/s)
   and redraw-on-any-event drawing again. Fix:
   `XSetGraphicsExposures(dpy,gc,0)` + `event_marks_redraw`
   whitelist with a `need_draw` coalescing flag. After:
   3 s idle under Xvfb = 12 startup replies, 0 NoExpose,
   0 nanosleep, flag off and on. On-box feel Erin's.
3. **Ghost state machine in ide.tok**, backend stubbed to a
   fixed string: config load (default off), debounce,
   invalidate/consume, Tab/Esc/Ctrl+Right conditional
   bindings, first-line dim render, accept via insert_str.
   Selftest mirrors test_ide_host.py cases (stale token,
   suppression: empty/>512/leaked `<fim_*>`, dismiss no
   re-arm, partial accept word/line). **DONE round AE
   2026-12-22 local**: `ghost.conf` + `TOK_IDE_AI` strict
   config (bad = off + status, `=0` kill switch), 250 ms
   debounce arming the slice-2 wakeup (wake fire polls
   the stub and draws once), gen-token begin/complete,
   consume-on-type, mouse/key invalidation via one
   `ghost_after_change` hook, conditional Tab/Esc/
   Ctrl+Right only while visible (selection = no ghost,
   Tab indents), first-line `C_MUTED` render clipped to
   the pane, accept/partial via `insert_str` (one undo
   delta). Stub text `" + 1"`, status line says stub/no
   model. `--demo-ghost` screenshot eyeballed (muted
   ` + 1` after cursor). Selftest 158-186 PASS (28 new).
   Reversible defaults flagged for Erin: conditional
   Tab/Esc/Ctrl+Right, first-line-only, `C_MUTED`
   overdraw. Flag still default-off.
4. **Wire elf subprocess** (gen files, timeout, discovery,
   status attribution). Still default off; `TOK_IDE_AI=1`
   on Joel's box is the first real-latency measurement
   (debounce + elf-per-request cost unpriced until then —
   quiet-latency round feeds this). **DONE round AG
   2026-12-22 local**: background `( elf --greedy-fim pack
   pre suf 16 psm 4 0 > out; echo $? > code ) &` via
   system(), per-pid-per-gen /tmp files (prefix tail /
   suffix head windowed to the elf's 8192-byte cap, empty
   side `-`, user text never in the shell command),
   elf/pack paths validated to a safe charset (no spaces/
   quotes/metachars reach system()), 25 ms result poll on
   the slice-2 wakeup (wake_arm keeps the earliest
   deadline so debounce can't delay a poll), timeout
   default 2000 ms (`timeout_ms=` / `TOK_IDE_AI_TIMEOUT_MS`,
   100..10000) abandoning the gen with a status line —
   late results never show, per-request tokens make stale
   files unmistakable, superseded in-flight requests count
   stale and are never read. Discovery (enabled-only;
   flag off probes/runs nothing): `elf_path=`/`pack_path=`
   or `TOK_IDE_AI_ELF`/`TOK_IDE_AI_PACK` explicit (missing
   or unsafe = unavailable, no silent fallback to another
   model), else candidates `./`, `../tok-ai-model/`,
   `~/.local/bin` (elf), `~/.config/tok-ide/` (pack).
   Status attribution on enable: pack basename + `PSM
   cap16`. `--ghost-test <prefix> [suffix]` headless proof
   (flag off = backend never called, exit 1). Selftest
   186→196 PASS; tests/test_native_ghost_slice4.py drives
   flag-off/fake-ok/slow-timeout/failing/explicit-bad/
   unsafe/real-discovery; real ghost in sandbox after
   `s := 41` was ` { s += 1 }…`, screenshot
   tok-native-ide/ghost-slice4.png eyeballed (muted first
   line, attribution status). Idle Xvfb strace flag on/off:
   0 nanosleep/clock, ~11 startup reads. Find: extern
   slice args pass ptr+len, so `access()` must take
   `addr()` — a slice made C read len as the mode.
   On-box latency/feel still Erin's; quiet-latency round
   still owed (load1 >1 all round).
5. Erin decides: profile (PSM cap16 vs L2R+cache vs SPM
   after cycle 7), multi-line rendering, settings UI toggle,
   and only then any default-on discussion.

## Erin's options at this point

- **A. Slice 1 only** (elf FIM mode + parity): cheapest,
  unblocks everything, zero IDE risk.
- **B. Slices 1-3** (stubbed ghost in IDE, flag off): see and
  feel the ghost UX in screenshots before subprocess wiring.
- **C. Park wiring** until cycle-7/format decision: ghost
  quality is the open question, wiring doesn't change it;
  step0_tok/step0_rust receipts first.
- Binding/visual calls (slice 3 shipped reversible
  defaults, Erin's flip call): Tab-accept conditional
  (vs a dedicated key), Esc-dismiss-first, Ctrl+Right
  word, first-line-only render, ghost colour C_MUTED
  overdrawing suffix text. Slice 4 landed round AG (flag
  still off). Next Erin's calls: try `TOK_IDE_AI=1` on
  Joel's box (needs elf+pack beside the IDE or
  TOK_IDE_AI_ELF/PACK set) vs park for cycle-7/format;
  sanitize-tab option B (round AD, prep tests round AH)
  before cycle 7 either way; quiet-latency when load1<=1.
