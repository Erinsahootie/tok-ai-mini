# Cycle 7 pre-registration — teach suffix use (SPM/FIM), round P

Local only, 2026-12-22. **Not run.** AIO untouched, nothing
pushed. Machine-readable twin: `cycle7_prereg.json` (arithmetic
checked by `tests/test_cycle7_prereg.py`). This doc prices the
training option in Erin's open decision — flip default to L2R
(strongest measured, round M) vs flip to SPM (dominated by L2R
except Rust join-TF) vs train SPM/FIM in cycle 7 (only route to
actual suffix fit). Default stays **PSM** until Erin picks;
nothing here decides it.

## Why training is the only suffix-fit route (K/M/N/O recap)

- K: neither trained PSM nor untrained SPM demonstrably uses
  the suffix. SPM real-vs-empty/shuffled TF gain ~0
  (+0.0077/+0.0008 Tok); PSM's real suffix is a penalty
  (−0.1993 Tok). Greedy sim barely drops real→wrong suffix.
- M: L2R clears completion + join non-inferiority both packs
  (Rust join-TF inside the +0.05 margin by 0.005), but
  gap-closed is **negative for every format** — inserting any
  cap16 middle makes the suffix head less predictable than
  inserting nothing.
- N: stop-id unreliable every format (argmax-stop ~0,
  stop-by-32 ≤9/48); max_new is the effective stop.
- O: cap 8/12/16/24 — no cap replaces 16 (O1). Shorter caps
  join better (cap8 mean join-TF −0.057 both packs; Rust FIM
  cap8 gap-closed turns positive, +0.0567 PSM / +0.0083 SPM)
  but sim cost is −0.052/−0.033 mean — too much ghost text
  given up. Cap tuning cannot fix join at usable length;
  only a pack that uses the suffix can.

Diagnosis (cycle7_prep): cycle 6 trained PSM with loss on all
positions (~78% of FIM-row loss taught predicting given
prefix/suffix), random token spans (mid-line fragments), and
seq128 (real file context overflows trained length).

## Recipe (fixed before any run)

From scratch, seed 20261219 (cycle6 seed/init), vocab771 FIM
tokenizer, cfg unchanged (d224, L2, ctx256, 1,024,000 params),
Muon lr0.02 + AdamW lr2e-3 β2=0.95 wd0.1 + WSD (cycle6 recipe;
batch8, so no lr-scale change). Data = cycle6 pool unchanged
(same mix weights, header-strip, held-outs untouched; pool
718,936 tok, unique 228,851) — no new data, so format/bundle
is the only change vs cycle 6.

- seq256, batch8. Row mix per batch: **L2R 2 / SPM-FIM 5 /
  PSM-FIM 1** (`fim_frac=0.75`, `spm_share_of_fim=0.8`,
  deterministic split). SPM is the trained target format;
  the PSM row keeps the old seam alive; L2R rows guard
  plain completion.
- Block-aligned spans (middle = whole statement/block: line
  start/end, equal brace depth; middle 12–43, min_ctx 20).
  Measured tiers at seq128: block 388/400, line 7, any 5.
- Middle-only loss on FIM rows (middle + doc-sep targets),
  `middle_weight=2.0`; L2R rows weight 1 everywhere.
  Loss-mass arithmetic: FIM weighted positions/batch ≈
  6 × 28.5 × 2 = 342 vs L2R 2 × 256 = 512 → FIM share
  ≈ 40%. (At weight 1.0 / fim_frac 0.5 / seq128 it was
  ~18% — the dilution that starved cycle 6.) The 2.0 is a
  judgment from this arithmetic, not tuned on held data.
- Batch code: `cycle7_prep.make_batch7(fmt="mixed",
  fim_frac=0.75, spm_share_of_fim=0.8, middle_weight=2.0)` —
  implemented + unit-tested in round P (mixed split, weight
  scaling, prior behaviour unchanged at defaults). No
  training code was run.
- Checkpoints every 150 steps; **primary endpoint is the
  final checkpoint**, intermediates descriptive only.

## Arms + AIO time (Erin picks; estimates, not promises)

Basis: measured 0.58 s/step batch8 seq128 on the AIO (rust
3,000 steps in 29 min, OPTIMIZATION.md). seq256 step assumed
~2× (positions; attention quadratic but small at d224/L2),
range allows ~1.5× the naive number. fasttrain batch32 AIO
speedup is unmeasured — not claimed. Gate: time the first
20 steps; if >2 s/step, stop and re-price before continuing.
Eval budget ~15 min (K+M+N+O protocols on the new pack).

| arm | steps × batch × seq | positions | vs cycle6 | AIO train est. |
|---|---|---|---|---|
| A equal-positions | 300×8×256 | 614,400 | 1.0× | ~6–9 min |
| **B double (recommended)** | 600×8×256 | 1,228,800 | 2.0× | ~12–18 min |
| C PSM control (optional) | 600×8×256 | 1,228,800 | 2.0× | ~12–18 min |

C = identical bundle with `fmt="psm"` FIM rows only; it
isolates SPM order from middle-only/block/seq256. B+C total
~24–36 min train + eval. Without A or C, B-vs-cycle6 gains
confound bundle with doubled budget — stated, not hidden.

## Success bars (fixed before training; K/M/N bars reused)

Eval reuses `ide_fim_eval3.py` (K) + `ide_fim_eval4.py`
(M join, N stop) + `ide_fim_eval5.py` (O caps) on the cycle7
int8 pack, same held cases, after Q2-elf parity (ids ==
Python) as in rounds G–M. Tok only; rust phase-2 is a
separate call. Compile rate reported, not a bar (0/16 base).

1. **Suffix use (primary, both required).** K1: SPM
   real-suffix TF middle NLL beats empty **and** shuffled
   **and** wrong-file by ≥0.02 each (cycle6 SPM:
   +0.0077/+0.0008/+0.0362). K3: SPM greedy sim (cap16+nr4,
   n=48) drops ≥0.01 real→wrong suffix (cycle6: +0.0003).
2. **Completion vs L2R.** SPM sim ≥ cycle6 L2R 0.4585 − 0.01
   and SPM TF NLL ≤ cycle6 L2R 1.6049 + 0.02. Stretch: SPM
   beats L2R on both — suffix finally pays for itself.
3. **Join.** SPM cap16 gap-closed **> 0** (M: negative every
   format/pack at cap16; O: only Rust FIM cap8 positive, at
   large sim cost). Join TF NLL / window / overlap vs M.
4. **Stop.** N bar: argmax-stop ≥0.5 and stop-by-32 ≥0.5.
   If it fails, cap16 stays whatever else wins.
5. **L2R regression guard.** L2R TF NLL ≤ 1.6049 + 0.02 and
   held bpc within +0.02 of cycle6 — the pack must not stop
   being a completer while FIM takes 75% of rows.

Verdicts: `suffix_use_taught` (1+2+3 clear → SPM default
candidate, Erin's flip call with evidence) /
`completion_only` (2 clears, 1 or 3 fails → better prefix
completer, still not suffix fit, L2R question stays open) /
`no_gain` (2 fails → keep cycle6 pack; decision returns to
L2R vs PSM on M evidence).

## Risks / falsifiers

- 600 steps at 1M params may be too few to teach suffix use:
  K failing at B proves untaught-at-this-budget, not
  unteachable. A-vs-B gap is the dose signal if both run.
- Block spans train statement middles; mid-line cursor
  completion rides on L2R rows + tier fallbacks. M-protocol
  sim may misstate IDE feel in either direction.
- `middle_weight=2.0` / `fim_frac=0.75` are judgments from
  loss-mass arithmetic, not measurements.

## Erin's options

B only (cheapest decisive test) · B+C (also isolates SPM
order) · A only (weakest dose) · skip training, flip L2R on
M evidence (no AIO time, suffix edits unserved) · skip
training, flip SPM (dominated in M; not recommended on
current numbers).
