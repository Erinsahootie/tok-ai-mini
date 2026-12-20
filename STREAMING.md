# Streaming training (v6+) — 1.5 GB slices

Erin, 2026-12-19: "keep streaming programming data from Hugging
Face to tok-ai-mini" in "~1.5GB slices. Stream in ~1.5GB slices,
train/checkpoint/eval per slice, resumable, prune raw slice after
training to save disk."

`stream_train.py` is that trainer. It continues from `weights5.bin`
and writes `weights6.bin`; shipped weights are never overwritten.

## Run it

```sh
# bounded session (resumable; stop any time, rerun to continue)
python3 stream_train.py --max-examples 8000 --steps-per-chunk 30

# one full ~1.5 GB slice, then stop
python3 stream_train.py

# slice after slice until the datasets run out
python3 stream_train.py --forever

# fetch/filter/dedup one chunk without training or advancing state
python3 stream_train.py --dry-run --max-examples 500

# score any weights on the held-out sets
python3 stream_train.py --eval weights6.bin

./tok_ai_mini_v2.elf weights6.bin "<python>
def " 60 0.8 7
```

On Joel's box: clone beside tok-lang, `bash build.sh`, then the
same commands. No HF token is used or needed — every source below
is ungated, and the trainer re-verifies that at startup and skips
anything that becomes gated/private.

## How a slice works

1. **Stream.** Rows are fetched sequentially (per-dataset offsets,
   round-robin across datasets, 100 rows/page) from the HF
   datasets-server rows API. Nothing is downloaded wholesale.
2. **Chunk transactions.** Every 1,000 fetched rows: spool raw rows
   to `stream_state/raw_slice.jsonl`, filter, dedup, encode with
   the existing BPE-512, train, checkpoint (params + Adam moments
   + RNG + offsets + counters in `stream_state/checkpoint.npz`,
   usable `weights6.bin` exported atomically), **then prune the
   raw spool**. Disk holds at most one chunk of raw data, ever.
3. **Resume.** Offsets only advance after a chunk checkpoints.
   Kill it mid-chunk: next run prunes the stale spool and refetches
   that chunk. Kill it between chunks: it resumes at the next row.
   Dedup hashes persist in `stream_state/seen_hashes.txt`, seeded
   with the 400 Magicoder/CodeFeedback pairs already trained in
   the v1/v2 era so they are not re-fed.
4. **Slice end** (fetched source bytes ≥ 1.5 GB): evaluate
   held-out sets, export `checkpoints/weights6_sliceNNNN.bin`,
   record history in `stream_state/state.json` + `stream_report.json`,
   reset slice counters, prune raw, start the next slice if asked.

## Compute honesty

A 1.5 GB slice is roughly 500M BPE tokens. This is a 158k-param
model trained in numpy on CPU: an epoch over a slice is ~120k
steps (batch 32×128), days in the sandbox. So the slice is the
**ingestion / dedup / checkpoint / eval unit**, and training
samples a fixed compute budget per slice (`--steps-per-slice`,
default 4000, spread across chunks in proportion to bytes fetched;
raise it on Joel's box). Every fetched example is still filtered,
deduped and counted, and offsets advance past it — the stream
genuinely moves through the datasets, and `stream_report.json`
says exactly how far it got. Bounded sessions
(`--max-examples`/`--max-steps`) train a slice increment and leave
the rest resumable; they do not claim a finished slice.

35% of training batches are replay (original corpus + Tok
synthetic/Dr Useful train blocks) so general code streaming does
not wash out Tok. Fine-tune LR 1e-3 cosine within the slice
budget, global grad-clip 1.0, Adam state persisted across resumes.

## Filters and dedup

Rejected, with per-reason counts in the report: non-programming
language tag, too short/long, >8% non-printable, secret-looking
strings (private keys, `ghp_`/`sk-`/`AKIA` tokens, password/api-key
assignments), answers with no code hint, >55% repeated lines,
minified-looking lines. Dedup is exact-normalized hash of
instruction+response **and** instruction-only hash (near-dup
variants of the same prompt are dropped). Instruction truncated
to 1,200 chars, response to 4,800, formatted as the existing
`<instruction>/<response>` tags.

Held-out: every 100th row per dataset (index % 100 == 99) that
passes filters is reserved, never trained on, persisted as tokens
in `stream_state/heldout_tokens.npy`, and scored every eval
alongside the original last-4% held-out and Tok synthetic held-out
from v3–v5. Slice baseline is scored before the slice's first
training step, on the same held-out set.

## Datasets and licenses

Verified ungated against the HF API on 2026-12-19; re-verified at
every startup.

| stream name | dataset | license | rows |
|---|---|---|---|
| magicoder | ise-uiuc/Magicoder-OSS-Instruct-75K | MIT | 75,197 |
| codefeedback | m-a-p/CodeFeedback-Filtered-Instruction | Apache-2.0 | 156,526 |
| codealpaca | sahil2801/CodeAlpaca-20k | CC-BY-4.0 (attribution: sahil2801) | 20,022 |
| tokenbender | TokenBender/code_instructions_122k_alpaca_style | Apache-2.0 | 121,959 |
| python500k | jtatman/python-code-dataset-500k | MIT | 559,515 |

Total pool ≈ 933k rows. At ~1.9 KB/row average that is roughly
one 1.5 GB slice plus change; exact bytes are counted as fetched
and reported, not estimated.

**Refused, honestly:** `bigcode/the-stack-smol` is gated-auto and
`bigcode/the-stack-v2` is gated + IDs-only + S3 (see STACK.md).
The trainer rejects both by name. They join the stream only after
Erin accepts the terms and a token is provided via the Secure
Vault — never pasted in chat, never worked around.

## State files (gitignored, local)

- `stream_state/state.json` — offsets, counters, slice progress, history
- `stream_state/checkpoint.npz` — params + Adam + RNG (resume point)
- `stream_state/seen_hashes.txt` — dedup hashes
- `stream_state/heldout_tokens.npy` — reserved HF held-out tokens
- `stream_state/replay_tokens.npz` — cached replay tokenisation
- `stream_state/raw_slice.jsonl` — raw spool, pruned after every chunk
- `checkpoints/weights6_sliceNNNN.bin` — per-slice weights
- `stream_report.json` — committed progress report (counts, eval, licenses)
