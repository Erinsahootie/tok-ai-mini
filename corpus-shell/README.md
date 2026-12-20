# Shell corpus (micro specialist)

- Our repo scripts: 23 files, `bash -n` verified.
- Synthetic templates: 240/240 `bash -n` verified
  (12 families x 20 variants; shellcheck not available in sandbox).
- HF shell slice: 233 programs streamed from
  Magicoder (MIT) / CodeFeedback (Apache-2.0) lang=shell/bash,
  filtered/deduped, `bash -n` verified, raw rows not kept.
- Total 496 blocks, 297306 chars. Every 10th held out.
