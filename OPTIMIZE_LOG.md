# Medium optimization rounds (1,024,000 exact, Tok-only)

Primary = mean(Tok synthetic, Dr Useful) held-out bpc. Seed 20261219 all rounds; receipts in optimize_rounds.json.

| round | change | steps | primary | tok | dr | exp | compile | decision |
|---|---|---|---|---|---|---|---|---|
| r0_base | baseline d168 L4 lr2e-3 mix3/3/3/1 | 160 | 2.5856 | 2.4432 | 2.728 | 2.3357 | 0.0 | keep |
| r1_lr3 | lr 3e-3 | 160 | 2.6319 | 2.4899 | 2.774 | 2.4018 | 0.0 | revert |
| r2_mix | mix syn5/dr5/exp1/gem0 | 160 | 2.5392 | 2.4073 | 2.671 | 2.6424 | 0.0 | keep |
| r3_wide | arch d204 L2 mlp520 | 160 | 2.5356 | 2.3097 | 2.7615 | 2.1778 | 0.0 | keep |
| r4_deep | arch d80 L16 mlp198 | 160 | 2.8632 | 2.7074 | 3.0189 | 2.782 | 0.0 | revert |

Inference round: temp 0.2/0.5/0.8 x rep-penalty 1.0/1.15/1.3 on
medium 300-step + r3_wide weights: compile rate 0/16 every setting
(`inference_opt.json`). REVERT inference tuning as compile lever;
data/optimizer are the levers. Muon cycle (opt_cycle.py, parallel
research in OPTIMIZATION.md): micro 150 steps mean Tok bpc
2.588 -> 2.350 KEEP, EMA revert; medium 160 steps baseline 2.341 ->
optimized 2.098 KEEP (delta -0.243), EMA 2.271 revert. Next cycle:
winner recipe (Muon+AdamW+WSD, no EMA) + r2 mix + r3 wide arch
combined, longer retrain; then tied+RoPE reallocation A/B.

Cycle 2 (2026-12-19, `cycle2.py`, receipt `cycle2_receipt.json`):
winner recipe (Muon+AdamW beta2 .95 WD .1+WSD, no EMA) + r2 mix +
r3 wide arch (d204 L2 heads6 ctx256 mlp520, exactly 1,024,000
asserted) combined, 300 steps x batch 8 x seq 128, seed 20261219
both arms. A = r2 mix only (pool 295,652 tok). B = A + expanded
corpus train split x2 (583/647 blocks, 107,051 unique tok, 42% of
pool B 509,754; syn+dr still 51% majority, ~1.2 expanded epochs vs
~3 syn/dr at 307k positions).

| arm | primary | tok | dr | exp | gemini | expanded | mean incl exp | compile | decision |
|---|---|---|---|---|---|---|---|---|---|
| c2_A r2 only | 2.0758 | 2.0618 | 2.0897 | 2.191 | 2.6831 | 2.822 | 2.3245 | 0.0 | — |
| c2_B r2+expanded x2 | 2.0418 | 1.8907 | 2.1929 | 2.2726 | 2.5829 | 1.7756 | 1.9531 | 0.0 | keep expanded |

Verdict: KEEP expanded corpus (primary delta -0.0340 bpc, -1.6%).
Honest split: synthetic -0.171 and Gemini -0.100 improved, Dr
Useful +0.103 and old expansion +0.082 regressed; expanded
held-out 2.822 -> 1.776 is in-distribution (template siblings of
held blocks are in train, 192 normalized templates / 537 programs),
so it proves absorption, not generalization. Compile still 0/16
both arms. Single seed, small delta — next cycle candidates:
expanded x1 vs x2, Dr upweight to recover dr, tied+RoPE A/B.
Winner weights `weights_medium_cycle2.bin` (gitignored, sha256 in
receipt); train 671.6s A / 669.1s B.

Cycle 3 (2026-12-20, `cycle3.py`, receipt `cycle3_receipt.json`):
constrained decoding on cycle-2 B (mask v2 identifier whitelist +
KV stepper parity 2.9e-6): A 0/16, B mask 0/16, C mask+stop+
scaffold repair 0/16; rejection harvest 2/64 unique compiles,
both degenerate (constant ret / unused var) in
`corpus-tok-selfdistill/`, not trained on. Dr-upweight fine-tune
probe 40 steps: base primary 2.0418, control 2.0663, dr10 2.0533
(dr held-out 2.1910 vs control 2.2362, base 2.1929). Dr upweight
helps relative to control but fine-tune-after-decay hurts vs
base -- put dr10 in next from-scratch mix, do not ship cycle-3
weights. Tied+RoPE A/B still queued.
