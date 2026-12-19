# Training on The Stack v2 — status and guide

Investigated 2026-12-18 from the dataset page
(https://huggingface.co/datasets/bigcode/the-stack-v2):

- **Gated**: publicly listed, but files need a Hugging Face account
  and accepting the Terms of Use ("Access repository" shares your
  email/username with the maintainers).
- **IDs only**: the HF dataset contains Software Heritage IDs, not
  file contents. Contents live in the Software Heritage S3 bucket;
  downloading needs AWS credentials, and **bulk** download needs an
  agreement with Software Heritage/INRIA
  (datasets@softwareheritage.org).
- **Size**: 67.5 TB full, 32.1 TB dedup, ~900B tokens train-full,
  600+ languages, 3B+ files. We will never download that; a capped
  permissive sample per language is the right scale for tok-ai-mini.
- **Licenses**: per-file provenance + `license_type`
  (`permissive`/`no_license`) + detected SPDX licenses. Use must
  abide by original licenses incl. attribution; opt-out removals
  are enacted in updates (v2.2.0 current) and users agree to keep
  their copy current.
- Language subsets + streaming exist:
  `load_dataset("bigcode/the-stack-v2", "Python", streaming=True)`.

So: **not trained on it yet** — blocked on Erin's one-time steps,
not on code. `fetch_stack.py` is ready and caps the sample,
filters `license_type == permissive`, skips vendor/generated,
keeps `provenance.tsv` for attribution.

## Erin one-time steps (on Joel's box)

1. Create/log into Hugging Face, open the dataset page, accept
   terms ("Access repository").
2. Create an HF access token; store via Secure Vault / env on the
   box (`HF_TOKEN=...`). Never paste it in chat.
3. AWS credentials for the Software Heritage bucket in env
   (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) per dataset page.
4. `pip install datasets boto3 smart_open[s3]`
5. `python3 fetch_stack.py 2`  (2 MB per language sample)
6. Fine-tune: `python3 train.py 1000 --init weights.bin --extra stack_corpus.txt --tag code --out weights_stack.bin`
   (mixing with our corpus limits catastrophic forgetting; keep
   provenance.tsv with any model you share).

Bigger later: raise the cap, use `the-stack-v2-dedup`, and scale
`CFG` in model.py — but bulk use needs the Software Heritage
agreement first.

## Size reality (Erin's 427 GB figure)

Erin notes 427 GB total — that matches a compressed/subset view;
the dataset page lists 67.5 TB uncompressed full / 32.1 TB dedup.
Either way: do not download it whole. On Joel's 1TB box 427 GB
would fit only with care and leave the workspace starved, and
storage is not the bottleneck anyway — training compute is.
Our numpy trainer does ~2k tokens/sec of training throughput at
this size; 427 GB (~100B+ tokens) would take millennia. Even a
GPU rewrite trains a tiny model on a curated slice, not the pile.

Curated plan instead (streaming, store almost nothing):
- Stream per-language subsets, filter permissive + non-vendor +
  non-generated + 200B..20KB files, cap by bytes.
- 1-5 GB total across her languages (~250M-1.2B chars) is already
  2,000-10,000x our current 600k corpus; tok-ai-mini at 113k params
  saturates long before that. Sensible ladder: 25 MB sample ->
  fine-tune (minutes), 250 MB -> bigger CFG d=128/L=4 (hours,
  needs trainer speedup), 1-5 GB only with a GPU trainer (torch)
  and a much larger model.
- Streaming via fetch_stack.py writes only the capped sample +
  provenance; the rest never touches disk.
