# IDE embedding seam — FIM autocomplete for Q2 packs (local, 2026-12-22)

Code: `ide_fim.py`, tests `tests/test_ide_fim.py` (13/13) +
`tests/test_ide_fim_eval2.py` (3/3) +
`tests/test_ide_fim_eval3.py` (6/6, rounds K+L) +
`tests/test_ide_fim_eval4.py` (6/6, rounds M+N; first run
caught one stub overlap miscount 9 vs actual 8, test fixed,
bar/code unchanged) +
`tests/test_ide_fim_eval5.py` (6/6, round O) +
`tests/test_cycle7_prereg.py` (4/4, round P), receipts
`ide_fim_receipt.json` (seam demo) +
`ide_fim_eval_receipt.json` (rounds G+H, `ide_fim_eval.py`) +
`ide_fim_eval2_receipt.json` (round J, `ide_fim_eval2.py`) +
`ide_fim_eval3_receipt.json` (rounds K+L, `ide_fim_eval3.py`,
745.8s) +
`ide_fim_eval4_receipt.json` (rounds M+N, `ide_fim_eval4.py`,
345.5s) +
`ide_fim_eval5_receipt.json` (round O, `ide_fim_eval5.py`,
240.9s) + `CYCLE7_PREREG.md` / `cycle7_prereg.json` (round P,
pre-registered, not run).
Nothing pushed, AIO untouched. This is the
reference seam the Tok IDE host mirrors; the IDE itself is not
wired yet (host-side embedding is the next step, Erin's call).
Round T: host prototype `ide_host.py` + `IDE_HOST.md` (flag
default off, PSM cap16; L2R+cache lam=0.08 explicit profile).

## Contract

Cursor `(prefix_text, suffix_text)` -> `build_prompt()` ids ->
backend -> stop rules -> middle text inserted at cursor.

- Formats: `psm` (PRE prefix SUF suffix MID, **default, trained**
  on cycle6 + rust phase-1), `spm` (SUF suffix PRE prefix MID,
  cycle-7-prep proposal, **untrained** for both packs —
  `trained_format=False` in every prompt/receipt row), `l2r`
  (prefix only, no-suffix fallback).
- Budget: `len(ids) + max_new <= ctx` guaranteed by truncation
  (suffix head up to 40% of context budget, prefix tail the rest,
  slack flows either way). Q2 `--greedy-ids` refuses prompt+n>ctx
  rather than truncating, because its KV drop-oldest-half rebuild
  would destroy FIM structure.
- Literal `<fim_pre>` in user code encodes as ordinary text;
  specials enter only via build_prompt.
- Stop rules, in order: stop id 96/768/769/770 (never emitted,
  trained end-of-middle), max_new (default **16** since round H;
  trained middle 12–43, pass 32 for block completion), optional
  single-line newline stop, suffix-echo trim (overlap >=4 chars)
  on insertion, `no_repeat_ngram=4` blocking by default on
  both backends (round H measured, round I ported to the elf;
  pass 0 for raw baseline ids),
  opt-in `early_stop` truncation (off; did not clear the bar).
- Backends: Q2 elf `--greedy-ids ... 1 [no_repeat [cache_lam
  [cache_pre cache_suf]]]` (KV-cache, Tok) via
  `q2_greedy_ids()` (defaults no_repeat=4, cache_lam=0), or
  Python `greedy_complete(logits_fn)`. Elf raw defaults
  (0/0) keep G/H baselines reproducible.
  REFUSE lines raise, never a silent text-prompt fallback.

## Cache-LM (round G: measured on FIM held, lam=0.1 recommended)

`make_cache_hook(prefix_ids, lam, suffix_ids=)` interpolates
P=(1-lam)P_model+lamP_cache with the cycle6_cache_eval
bigram/unigram current-file cache (segment bigrams, never across
the cursor). Teacher-forced middle NLL, PSM, int8 packs
(`ide_fim_eval.py`, bar pre-registered: >=0.02 NLL gain on both
packs, argmax drop <=0.005):

| pack | cases | lam0 | prefix lam.1 | prefix+suffix lam.05/.1/.15/.2 |
|---|---|---|---|---|
| tok cycle6 | 75 author held, 1443 tok | 2.0097 | 1.9451 | 1.9305 / **1.9226** / 1.9286 / 1.9425 |
| rust phase1 | 80 held spans, 1920 tok | 3.2881 | 3.1918 | 3.1733 / **3.1397** / 3.1248 / 3.1206 |

Argmax accuracy rose at lam=0.1 on both (Tok .5662->.5690, Rust
.3255->.3318). TF bar cleared: `RECOMMENDED_CACHE_LAM = 0.1`,
`default_cache_hook(prompt)` (kept-window prefix+suffix, matching
the eval geometry; whole-file cache unmeasured) — **for scoring/
reranking**. Round H's greedy confirm (n=48/pack) did NOT
transfer: sim Tok .2602->.2590, Rust .1863->.1844, Rust repeats
37/48->42/48, so cache stays OFF as a greedy default.
`make_cache_hook`'s own lam defaults 0.0 — enabling is explicit.
Round I ported the cache into the Q2 elf (exact formula,
segments parsed from the prompt or whole-file override ids;
parity in Q2_LOADER.md) — greedy use stays explicit opt-in.

## Repetition / early-stop (round H: measured, defaults changed)

Greedy max_new=32, Tok 48 author-held + Rust 48 held spans;
truncation = post-hoc cuts of the elf trajectory, blocking =
Python re-run paired n=16/pack. Bar pre-registered: edit-sim
+>=0.01 both packs, repeat-6gram rate not up, mean tokens >=12.

| rule | Tok sim (base .2602) | Rust sim (base .1863) | rep6 Tok/Rust | tok |
|---|---|---|---|---|
| cap12 / **cap16** / cap24 | .2962 / **.3172** / .2863 | .1921 / **.1993** / .1970 | 1/48, 23/48 at cap16 | 16 |
| blank_line / repeat_line | .2767 / .2605 | .1866 / .1863 | ~unchanged | ~26-32 |
| loop-cut 4/6/8 | .2782/.2768/.2764 | .1819/.1799/.1922 | 0-2/48, 0-25/48 | 15-29 |
| all combined | .2933 | .1803 | 1/48, 0/48 | 24/17 |
| **no_repeat4** confirm n=48 | **.2611** | **.2280** | **0/48, 0/48** | ~31 |
| cache lam.1 greedy confirm | .2590 | .1844 | 10/48, 42/48 | 32 |
| cache+no_repeat4 confirm | .2628 | .2312 | 0/48, 0/48 | ~31 |
| no_repeat6 / cache+nr6 (n=16) | .2639 / .2655 | .1977 / .2202 | 0/16, 0/16 | 32 |

Baseline repeat-6gram middles: Tok 10/48, Rust 37/48 — Rust
loops hard. Verdict: **cap16, cap24 and no_repeat4 cleared the
bar** at n=16; the 48/pack confirm (`ide_fim_eval_confirm.json`)
kept no_repeat4's repeat kill with no sim loss (Tok +0.001 —
the n=16 Tok gain was subset luck — Rust +0.042). Defaults now
max_new=16 + no_repeat_ngram=4 on both backends (round I
Tok port; elf raw defaults unchanged, seam passes 4). Early-stop truncation did
**not** clear (blank/repeat rarely fire inside Rust loops;
loop-cut removes repeats but also content) and stays opt-in/off.
Cache lam=0.1's TF win did **not** transfer to greedy (above);
cache+no_repeat4 was marginally best on both (+0.002/+0.003 over
no_repeat4 alone, n=48) — candidate, not default.
No quality claim beyond these rows: 600-step packs, greedy,
edit-sim vs held middles (cap16 partly wins by matching true
middle length ~19-24 — shorter ghost text is the trade).

## Whole-file cache + SPM interaction (round J, `ide_fim_eval2.py`)

TF PSM/SPM x cache {kept-window, whole-file} x lam sweep, same
held cases as G (Tok whole = whole block, suffix mean 63 vs
kept 34, prefix already <=50; Rust whole = doc-sep-bounded
file, mean ~1929/1890 vs kept 50/40, cap 2000/2000), plus elf
greedy cap16+nr4 n=48/pack. Bars pre-registered in the script.

- **Whole-file cache does NOT replace kept-window for
  scoring**: lam=0.1 PSM NLL Tok 1.9205 vs kept 1.9226
  (+0.0021) but Rust 3.1733 vs kept 3.1397 (**-0.0336**) —
  far-file counts dilute the cache. Bar (>=0.01 both) failed;
  kept-window lam=0.1 stays the scoring cache.
- **Greedy cache still does not clear**: whole lam=0.1 vs
  none edit-sim Tok .3041 vs .3062, Rust .2245 vs .2195
  (rep6 0/48 everywhere at cap16+nr4). Cache stays
  scoring-only, greedy lam=0 default stands.
- **SPM (untrained) beat trained PSM everywhere**: TF no-cache
  NLL Tok 1.7710 vs 2.0097, Rust 3.2330 vs 3.2881; greedy
  sim Tok .3692 vs .3062, Rust .2545 vs .2195. Cache gain is
  slightly smaller under SPM (whole lam.1 interaction
  -0.0243 Tok / -0.0052 Rust) — prefix tail adjacent to MID
  already does part of the cache's job. Caveat before any
  default flip: SPM may win by prefix continuation while
  using the suffix less (infill quality vs suffix fit is not
  what edit-sim/NLL-vs-true-middle isolates), and no SPM bar
  was pre-registered. Default stays PSM; SPM flip or
  SPM-trained cycle 7 is Erin's call, suffix-ablation first.

## Suffix ablation + latency (rounds K+L, run 2026-12-22)

`ide_fim_eval3.py`, receipt `ide_fim_eval3_receipt.json`
(745.8s), tests `tests/test_ide_fim_eval3.py` **6/6** — first
run caught one stub expecting `mixed_inconclusive` for a case
the pre-registered K2 bar actually labels
`spm_prefix_continuation`; the test was fixed (genuine mixed
case added), the bar and verdict code unchanged. Same held
cases as G/J (Tok 75 author-held / 1443 middle tok, Rust 80
spans / 1920 tok), no cache. Default stays **PSM**; flip to
SPM vs train SPM in cycle 7 is Erin's call, not decided here.

### K — neither format demonstrably uses the suffix

TF middle NLL (argmax in receipt):

| pack / fmt | real | shuffled | empty | wrong | l2r |
|---|---|---|---|---|---|
| Tok PSM | 2.0097 | 2.0008 | **1.8104** | 2.0991 | **1.6049** |
| Tok SPM | 1.7710 | 1.7718 | 1.7787 | 1.8072 | — |
| Rust PSM | 3.2881 | 3.2810 | **3.2512** | 3.4003 | **3.1012** |
| Rust SPM | 3.2330 | 3.2334 | 3.2340 | 3.2854 | — |

- **K1 failed for both formats on both packs** (bar: real
  beats empty+shuffled+wrong by >=0.02). SPM suffix gain vs
  empty/shuffled is ~zero (Tok +0.0077/+0.0008, Rust
  +0.0010/+0.0004); only a wrong-file suffix hurts SPM
  (+0.0362/+0.0524), i.e. coarse distraction, not suffix
  content/order use. Trained PSM is worse: real suffix loses
  to empty (gain -0.1993 Tok / -0.0369 Rust) and to shuffled
  (-0.0089/-0.0071) — at 600 steps the suffix in PSM position
  is a penalty, not information.
- **K2 formal verdict: `mixed_inconclusive`** — neither
  pre-registered headline fired. Retention of the SPM
  advantage with empty suffix is only 0.1328 Tok / 0.3122
  Rust (<0.5 bar) because emptying the suffix improves PSM
  far more than SPM, shrinking the gap (real advantage
  0.2387/0.0551 -> empty 0.0317/0.0172); and SPM's suffix
  gain is not short of PSM's (difference +0.2070/+0.0379)
  only because PSM's gain is negative. The bar did not
  anticipate this pattern, so the label is inconclusive —
  but the substantive read is clear: SPM's J win is
  prefix-tail adjacency to MID plus avoiding the PSM suffix
  penalty, not suffix use. Plain **L2R (no suffix at all)
  beats both formats on both packs**, TF and greedy.
- **K3 greedy failed** (elf cap16+nr4, n=48/pack): SPM
  real-suffix advantage over PSM replicated (+0.063 Tok,
  sim .3692 vs .3062; +0.035 Rust, .2545 vs .2195; bar
  >=0.01) but SPM sim barely drops real->wrong (+0.0003 /
  +0.0049; bar >=0.01) — no generation-time suffix use.
  SPM empty/shuffled sim >= real (.3765/.3733 Tok,
  .2633/.2552 Rust), PSM empty >> real (.3652/.2514), L2R
  best (.4585/.2767). repeat6 0/48 in every row;
  suffix-echo trimmed ~0 chars everywhere.

So flipping the default to SPM would buy the real-suffix
sim/NLL win measured in J/K, but not suffix fit — the
middle still would not demonstrably join up with what
follows the cursor. Teaching suffix use is a training
question (SPM/FIM in cycle 7 / phase-2), and K also raises
an L2R-default candidate Erin has not been asked about;
neither is decided here, default stays PSM.

### L — latency bars failed as measured, measurement contended

Elf end-to-end cap16 (spawn+load+prefill+decode, serial,
n=48/pack, sandbox CPU only — never extrapolate to the AIO):

| pack | PSM median/p90 | SPM median/p90 | cap1 PSM median | load_int8 median | Python greedy median |
|---|---|---|---|---|---|
| Tok | 526.7/935.2ms | 684.6/1099.4ms | 783.8ms | 30.4ms | 2194.2ms (n=8) |
| Rust | 459.4/561.6ms | 499.8/1246.6ms | 995.3ms | 78.2ms | 2645.1ms (n=8) |

- **L1 failed**: median <=150ms + p90 <=250ms both packs
  not met (worst median 684.6ms, worst p90 1246.6ms);
  per-keystroke (<=50ms) also no. **L2 passed**: pack load
  median 30.4/78.2ms <=100ms, load-once is negligible.
- Caveat, load-bearing: this run shared the sandbox with
  parallel workers (loadavg ~3.7-4.4 during L), and cap1
  median exceeded cap16 median on both packs, giving
  negative incremental ms/token (-5.1/-34.4) — the numbers
  price contention + spawn/load variance, not clean elf
  decode cost. Re-measure L on a quiet sandbox before any
  host/debounce decision, and on the AIO only on Erin's go.
  Python greedy (~2.2-2.6s) is not a host backend either way.

## L2R candidate + stop-id (rounds M+N, run 2026-12-22)

`ide_fim_eval4.py`, receipt `ide_fim_eval4_receipt.json`
(345.5s), tests `tests/test_ide_fim_eval4.py` **6/6**. Same
held cases as G/J/K, real suffix only, no cache; TF all cases,
elf greedy cap16+nr4 n=48/pack (M) + cap32+nr4 (N). Bars
pre-registered in the script docstring before running.
Loadavg 1.38/3.50/3.36 -> 4.93/4.95/3.96 during the run:
**not quiet, so the L latency re-measure was not run** and
stays owed; M/N quality numbers are deterministic, contention
only stretched wall time. Default stays **PSM** — M makes L2R
a cleared candidate, it does not flip anything.

### M — L2R clears completion AND join non-inferiority

Completion replicated K exactly (deterministic): TF middle
NLL Tok PSM 2.0097 / SPM 1.7710 / **L2R 1.6049**, Rust
3.2881 / 3.2330 / **3.1012**; greedy sim Tok .3062 / .3692 /
**.4585**, Rust .2195 / .2545 / **.2767**. **M1 cleared both
packs** (sim +>=0.022 over both FIM formats, TF -<=0.132).

Suffix-join at cap16 (join TF = NLL of first 12 suffix tokens
given prefix+raw gen as plain code, the file as inserted;
window = boundary edit-sim, gen tail+suffix head vs true):

| pack / fmt | join TF NLL | gap closed vs oracle | window sim | joined sim | overlap>=4 | exact cont >=8 |
|---|---|---|---|---|---|---|
| Tok PSM | 3.1379 | -0.240 | .7026 | .6943 | 0/48 | 0/48 |
| Tok SPM | 3.0049 | -0.109 | .7343 | .7251 | 1/48 | 0/48 |
| Tok **L2R** | **2.9440** | **-0.049** | **.7588** | **.7595** | 1/48 | 1/48 |
| Rust PSM | 3.7728 | -0.087 | .6576 | .6246 | 0/48 | 0/48 |
| Rust SPM | **3.7664** | **-0.076** | **.6670** | .6356 | 0/48 | 0/48 |
| Rust **L2R** | 3.8111 | -0.156 | .6666 | **.6496** | 0/48 | 0/48 |

Baselines: oracle (prefix+true middle) join NLL Tok 1.8789 /
Rust 3.1712; no-middle (prefix alone) 2.8940 / 3.7246.

- **M2 cleared both packs, Rust narrowly**: L2R join TF NLL
  vs best FIM -0.0609 Tok (better) / **+0.0447 Rust (inside
  the +0.05 margin by 0.005)**; window sim +0.0245 / -0.0004
  (bar >=-0.01); overlap>=4 +0.0208 / 0.0 (bar <=+0.05).
  Duplication is a non-issue everywhere: mean raw overlap
  <=0.48 chars, exact continuation >=16 chars 0/48 all rows.
- **M3 verdict: `l2r_default_candidate_clears`.** But read
  the absolute join numbers, not just the relative bar:
  gap-closed is **negative for every format on both packs**
  — inserting any cap16 middle makes the suffix head *less*
  predictable than inserting nothing, and far from oracle.
  Cap16 middles are incomplete (true ~19-24 tok) and diverge,
  so the suffix arrives mid-construct either way; L2R joins
  least-badly on Tok and roughly ties FIM on Rust, it does
  not join *well*. Window/joined sims are also inflated by
  the identical suffix head on both sides.
- Sharpened Erin decision: flipping to SPM buys less than
  L2R on every M metric except Rust join-TF (by 0.045), and
  neither buys suffix use (K). L2R-as-default is now the
  strongest *measured* candidate for these 600-step packs,
  with the structural caveat that it ignores the suffix
  entirely (suffix-dependent edits unserved, and a future
  suffix-trained pack would need the FIM seam kept). Train
  SPM/FIM in cycle 7 remains the only route to actual suffix
  fit. Default stays PSM until Erin picks.

### N — stop-id is not a reliable boundary on either pack

TF after the true middle (trained end-of-middle position):
argmax-is-stop Tok PSM/SPM 1/75, L2R 0/75; Rust 0/80 all
formats. Mean P(stop set) 0.010-0.040, P(doc-sep) 0.003-0.024
— the packs barely know the middle ended. Premature stop at
middle start: argmax 0 everywhere (good, no early refusal).
Greedy stop-by-32 (cap32+nr4, n=48): Tok PSM 9/48, SPM 7/48,
L2R 7/48; Rust 2/48, 6/48, 1/48. Stop-by-16 <=1/48 every
row; mean cap32 length 30.4-31.9, len<8 0/48; cap32 first-16
ids matched cap16 48/48 every row (trajectory consistency).

- **N bar failed for every format** (needs argmax-stop >=0.5
  TF and stop-by-32 >=0.5 greedy, both packs; actual <=0.19).
  max_new remains the effective stop; cap16 cannot rise on
  stop-id trust on these packs. Re-check on longer-trained
  packs (AIO 12k / phase-2 / cycle 7) before raising cap —
  if doc-sep starts firing there, block completion gets safe.

## Cap tuning + cycle7 prereg (rounds O+P, run 2026-12-22)

### O — cap16 stays; shorter joins better, costs too much sim

`ide_fim_eval5.py`, receipt `ide_fim_eval5_receipt.json`
(240.9s), tests 6/6. One elf cap24+nr4 trajectory per
case/format (n=48/pack, same held cases), exact post-hoc cuts
8/12/16/24, no cache; bars pre-registered in the script.
Cap16 rows replicated round M exactly (sim + join NLL diff
<=0.0001 every pack/format — replication gate passed).
Loadavg 2.64/4.11/3.76 -> 6.56/3.98/3.66 (contended; quality
numbers deterministic). Default format untouched.

Mean across formats vs cap16 (sim gain / join-TF delta):

| cap | Tok sim | Tok join | Rust sim | Rust join |
|---|---|---|---|---|
| 8 | -0.0518 | -0.0567 | -0.0331 | -0.0574 |
| 12 | -0.0175 | -0.0043 | -0.0097 | -0.0025 |
| 24 | -0.0231 | +0.0472 | -0.0038 | +0.0187 |

- **O3 verdict: `cap16_stays`** — no cap cleared O1 (sim
  +>=0.01 mean both packs, no fmt drop >0.005, join worsening
  <=+0.02, mean tokens >=8). Cap16 is the sim peak on Tok
  every format and Rust SPM/L2R (Rust PSM cap24 sim .2232 vs
  .2195, join worse); cap24 also reintroduces overlap>=4
  (Tok PSM 2/48) — repeat6 stayed 0/48 everywhere (nr4).
- Join improves as cap shrinks (less divergent text before
  the suffix; window sim also best at cap8/12), and **O2:
  Rust FIM cap8 gap-closed turns positive** (PSM +0.0567,
  SPM +0.0083 — the only positive rows in M+O; Tok best is
  L2R cap16 -0.0493). But cap8 sim cost (-0.052/-0.033 mean)
  far exceeds the 0.01 join-first allowance, so no
  join-first candidate either. Tradeoff is real and priced:
  join-first ghost text exists at cap8 on Rust FIM, at ~1/3
  of the completion quality given up.
- Read with M/N: cap is not the lever. Join at usable length
  needs a suffix-using pack (cycle 7), stop-id needs training
  too; cap16+nr4 stands until then.

### P — cycle7 pre-registration (not run, Erin's call)

`CYCLE7_PREREG.md` + `cycle7_prereg.json`, tests
`tests/test_cycle7_prereg.py` 4/4 (arm/loss-mass/time
arithmetic + exact batch mix). Recipe fixed before any run:
from scratch seed 20261219, cycle6 data/pool unchanged,
seq256 batch8, rows L2R2/SPM-FIM5/PSM-FIM1, block-aligned
spans, middle-only loss with middle_weight 2.0 (FIM loss
share ~40% vs cycle6 ~18% dilution). Batch code
`make_batch7(fmt="mixed", fim_frac=0.75, spm_share_of_fim=0.8,
middle_weight=2.0)` implemented + unit-tested; defaults keep
prior behaviour (test_cycle7_prep 6/6 still passes). Arms:
A 300 steps equal-positions (~6-9 min AIO est.), **B 600
steps double-positions (~12-18 min, recommended)**, optional
C PSM control same budget (B+C ~24-36 min + ~15 eval; basis
0.58 s/step batch8 seq128 measured on AIO, seq256 ~2x assumed,
20-step timing gate >2 s/step = stop/re-price). Success bars
reuse K/M/N: K1 real beats empty/shuffled/wrong >=0.02 +
K3 greedy wrong-drop >=0.01 (suffix use, both required),
completion within 0.01 sim / 0.02 NLL of cycle6 L2R, join
gap-closed >0 at cap16, N stop bar, L2R regression guard;
verdicts `suffix_use_taught` / `completion_only` / `no_gain`.
No training run, AIO untouched.

## Measured (demo receipt)

8 rows: cycle6 Tok pack + rust phase-1 pack x 2 cases x PSM/SPM,
greedy 32. **Q2 ids == Python ids exactly on all 8** (after the
RoPE ssn fix, Q2_LOADER.md). Every row stopped on max_new, never
stop-id — at 600 steps the packs do not emit doc-sep reliably, so
max_new is the effective stop and middles run on into new code
(e.g. cycle6 PSM fn-body middle starts ` { print(best); ...`).
Middle quality is **not** claimed from the demo; SPM vs PSM
at scale is round J above. Next quality lever is training
(cycle 7 / phase-2), not seam tuning.

## Next

1. Host embedding in Tok IDE (pack as asset, call seam per
   keystroke debounce, ghost-text render) — needs Erin's go.
2. ~~Tok port of cache-LM + no_repeat4 into the Q2 elf~~ —
   done round I, parity exact (Q2_LOADER.md).
3. ~~Run rounds K+L~~ — done 2026-12-22 (above): K1/K3/L1
   failed, K2 `mixed_inconclusive`, L2 passed, L contended.
   ~~Run rounds M+N~~ — done 2026-12-22 (above): M3
   `l2r_default_candidate_clears` (Rust join-TF inside margin
   by 0.005; absolute join still worse than no-middle for
   every format), N stop-id unreliable every format, quiet
   L re-measure still owed (loadavg ~3.5-4.9, not run).
   Erin's call, flagged not decided, sharpened by M: flip
   default to L2R (strongest measured on these packs,
   ignores suffix) vs flip to SPM (dominated by L2R except
   Rust join-TF) vs train SPM/FIM in cycle 7 (only route to
   suffix use). Default stays PSM until she says.
   Re-measure L quiet-sandbox before host embedding; AIO
   latency only on her go.
   ~~Rounds O+P~~ — done 2026-12-22 (above): O `cap16_stays`
   (shorter caps join better, sim cost too high; Rust FIM
   cap8 only positive gap-closed), P cycle7 pre-registered
   in CYCLE7_PREREG.md (arms A/B/C priced, K/M/N bars fixed,
   not run). Erin's pick now has prices: L2R flip (free) vs
   cycle7 B (~12-18 min AIO + eval) vs B+C (~24-36 + eval).
4. Stop-id re-check on longer-trained packs (AIO 12k /
   phase-2 / cycle 7; N baseline above: argmax-stop ~0,
   stop-by-32 <=9/48) — if doc-sep fires there, max_new can
   rise safely; re-tune cap/no_repeat/cache/format on those
   packs, don't carry 600-step numbers forward as settled.

## Rounds Q+R (2026-12-22, local only, no training/push)

- Q cache-λ retune under L2R (`cache_lam_l2r.py`, receipt
  `cache_lam_l2r_receipt.json`, tests 3/3): tune/confirm
  hash-split of author held blocks (41/46) fixes cycle6's
  pick-on-test. Tune chose λ=0.08 (tie 0.08/0.10 at 1.7310,
  first wins); confirm NLL 1.7687→1.6876 (gain 0.0811 ≥ bar
  0.03), top-1 0.6022→0.6038 (no drop). Verdict
  `cache_lam_ready`: host cache at λ=0.08 is evidence-backed
  whichever format Erin picks; shipping it is her call.
  Default stays PSM, cap16.
- R rust cycle7-equivalent pre-registered
  (rust-ai-mini/RUST_CYCLE7_PREREG.md + json, tests 2/2):
  rust baseline is AIO-12k (12.288M pos), so Tok-B-sized
  from-scratch doesn't transfer. Arms priced: R1 fold into
  phase-2 B (~1.3–1.9h, confounded) / R2 continue 12k
  600×8×256 (~12–18m, +PSM control for attribution) / R3
  from-scratch matched (~2–3h, clean) / R4 skip (L2R+cache).
  Step 0: K/M/N eval of 12k pack. Not run; sampler/loss/span
  code owed, listed in prereg.
- Latency re-measure skipped: sandbox load ~5.95, not quiet.

## Rounds AA+AB (2026-12-22, local only, no training/push, AIO untouched)

- AA native-wiring slice 1 done: elf `--greedy-fim <pack>
  <prefix_file> <suffix_file> <n> [fmt [no_repeat [cache_lam]]]`
  in `tok_ai_mini_q2.tok` (elf rebuilt sandbox-only), defaults
  host defaults (psm/cap16-as-passed/no_repeat4/cache0, stop
  ids always on), prints ONLY ghost text, no added newline.
  `"-"` = empty side (tryreadfile cannot tell empty file from
  missing; empty file refuses `fim-file`). Prompt build mirrors
  `build_prompt` exactly (budget, 40% suffix head, prefix tail,
  slack back to suffix), suffix-echo trim inside the elf, cache
  segments = kept window (whole-file override stays ids-mode).
  Encode cap 8192 bytes/side nearest cursor; parity scoped to
  ASCII sides at/below cap (non-ASCII per-byte vs per-char).
  Python seam `ide_fim.q2_greedy_fim`. Parity tests
  `tests/test_greedy_fim.py` **5/5**: 14 cases both packs
  (psm/spm/l2r, nr0, cache0.1, truncation cap32, tab, literal
  `<fim_pre>`, empty sides) ghost text ==
  `finish_middle(q2_greedy_ids(build_prompt))` exactly, cap
  liveness, 10 refusals exit 9. Regression: `test_ide_fim.py`
  ALL PASS, `test_q2_loader.py` ALL PASS (greedy loop now
  shared `greedy_run`, ids mode bit-identical on those tests).
  Two finds: (1) `bpe.sanitize` tab->two-spaces replace is dead
  code (tab already mapped to one space) -- elf mirrors actual
  behaviour, not the intent; fixing sanitize would change
  every tab-containing prompt's ids, Erin's call, not done.
  (2) `bpe_encode` chunk buffer was fixed 4096 -- a longer
  chunk would overrun; now sized from input. Known limit: a
  single huge non-whitespace chunk (minified line) is
  O(chunk^2 * merges) in elf and Python alike; slice-4 host
  timeout is the guard, host-side windowing the fix if needed.
  No IDE wiring, flag default-off unchanged, slices 2-5 of
  IDE_NATIVE_WIRING.md not started.
- AB latency profiler code: `elf_latency.py` (dry-run default,
  writes/times nothing; `--run` quiet-gated loadavg1<=1.0,
  `--force-load` stamps receipt not-quiet with no bar verdict;
  load re-checked at end). Matrix/pack: dump floor, fim16 vs
  ids16 at prompt 54/132/240 tok (Tok; Rust 59/143/240), fim1/
  ids1 full for decode ms/token, interleaved rotated rounds,
  warmup discarded, reps 15 default. Round-L bars unchanged
  (L1 fim16-full median<=150/p90<=250ms, L2 load<=100ms),
  verdicts only on quiet receipts. Tests
  `tests/test_elf_latency.py` **6/6** (fake runner, gate,
  dry-run writes nothing, refusal under load). **No latency
  measurement this round**: load 3.78 at start, 1.78 at
  dry-run -- not quiet, L re-measure still owed; run
  `python3 elf_latency.py --run` when load1<=1 (306 elf runs,
  ~1-3 min quiet estimate), AIO only on Erin's go.

## Rounds AC+AD (2026-12-22, local only, no training/push, AIO untouched)

Picked slice 2 + sanitize analysis; quiet latency skipped
again (load1 3.92 at start, spiked 15.6, 2.35 at write-up --
never <=1 when checked; `elf_latency.py --run` still owed).

- AC native-wiring slice 2 done: loop wakeup in
  tok-native-ide/ide.tok with the ghost feature absent.
  `clock_gettime`(MONOTONIC)+`usleep` externs, deadline
  default disarmed and nothing arms it, 5 ms sleep cap when
  armed, queued X events win, clock failure disarms instead
  of spinning. Selftest 146->158 PASS, --demo ok (Xvfb),
  disarmed strace has no sleep/clock syscalls. Pre-existing
  find: shipped binary already wakes ~1.7k poll/s idle under
  Xvfb (redraw loop, both binaries) -- not a slice-2
  regression, on-box idle/typing feel unclaimed. Detail in
  IDE_NATIVE_WIRING.md slice 2; slices 3-5 not started, flag
  default-off, shipped tok-ide binary untouched (sandbox
  build in /tmp only).
- AD sanitize tab decision analysis, **no change**:
  SANITIZE_TAB.md + tests/test_sanitize_tab.py pinning
  tab->one-space in both bpe copies. Measured: zero tabs in
  Tok author corpora (0/45,702 lines) and Rust training
  source (0/~28.0M chars), so no pack/receipt ever saw a tab
  either way; choice only affects inference on tabbed user
  files (1 tab = half a Tok indent today, exactly 1 level
  under the dead-code intent). Options priced: A keep+delete
  dead replace (zero change), B fix to tab->2 spaces before
  cycle 7/phase-2 (recommended judgment), C host-side
  per-language expansion (Tok 2 / Rust 4), D real tab token
  (only with tokenizer retrain). Erin's pick; behaviour
  unchanged until then.

## Rounds AG+AH (2026-12-22, local only, no training/push, AIO untouched)

Picked slice 4 + sanitize-B prep; quiet latency skipped
again (load1 1.28-2.74 when checked, never <=1;
`elf_latency.py --run` still owed).

- AG native-wiring slice 4 done: real Q2 elf subprocess
  behind the slice-3 ghost state machine in
  tok-native-ide/ide.tok, flag still default-off. Detail in
  IDE_NATIVE_WIRING.md slice 4. Selftest 186->196 PASS,
  tests/test_native_ghost_slice4.py ALL PASS (flag-off
  never calls backend, fake ok/timeout/fail, explicit-bad
  no fallback, unsafe path rejected, real discovery ghost
  non-empty), screenshot tok-native-ide/ghost-slice4.png
  eyeballed, idle strace flag on/off 0 nanosleep. Shipped
  tok-ide binary untouched (sandbox builds in /tmp).
- AH sanitize option-B prep, tests only, decision Erin's:
  tests/test_sanitize_b_prep.py 6/6 (reference sanitize_b,
  exact-on-tabs divergence, canonical 2-space ids, flip-
  site guards). sanitize/elf/packs unchanged; see
  SANITIZE_TAB.md round AH note.
