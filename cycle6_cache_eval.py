"""Cycle-6 prep (inference-only): current-file cache-LM evaluation.

Autocomplete in the IDE conditions on the current file, whose
identifiers/idioms repeat. A cache LM interpolates the model with
n-gram counts from the file prefix: P = (1-lam) P_model + lam P_cache.
No retraining, no architecture change; the Tok inference runtime
would need a small count table + interpolation at sampling time.

Eval: held-out author programs (never trained), first half = current
file prefix, second half scored token-by-token. Cache built only
from the prefix (bigram + unigram backoff). Compares mean NLL/token
model-only vs interpolated at several lambda. This is a lower bound
for retrieval: kNN-LM over hidden states / identifier copy would
use the prefix more precisely.

Usage: python3 cycle6_cache_eval.py [checkpoint.npz]
"""
import collections, json, sys

import numpy as np

from bpe import BPE
from cycle2 import CFG
from cycle5 import load_authors, load_ckpt
from model2 import forward


def cache_probs(prefix_ids, prev_id, vocab):
    uni = collections.Counter(prefix_ids)
    bi = collections.Counter(b for a, b in zip(prefix_ids, prefix_ids[1:])
                             if a == prev_id)
    p = np.full(vocab, 0.01)  # smoothing floor
    for tok, c in uni.items():
        p[tok] += 0.3 * c
    for tok, c in bi.items():
        p[tok] += 3.0 * c
    return p / p.sum()


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else \
        "checkpoints/cycle5_all_corpora.npz"
    p = {k: x.astype(np.float64) for k, x in load_ckpt(ckpt).items()}
    bpe = BPE.load("bpe512.json")
    authors, _ = load_authors()
    blocks = []
    for label in ("kimi", "claude", "chatgpt", "deepseek"):
        blocks += [b for b in authors[label][1].split("\x00") if b.strip()]
    lams = [0.0, 0.05, 0.1, 0.2, 0.3]
    tot = {lam: [0.0, 0] for lam in lams}
    for b in blocks:
        ids = bpe.encode(b)[-CFG["ctx"]:]
        if len(ids) < 40:
            continue
        split = len(ids) // 2
        prefix, suffix = ids[:split], ids[split:]
        logits = forward(p, CFG, np.array([ids]))[0][0]
        # logits[i] predicts ids[i+1]; score suffix positions
        for j, tok in enumerate(suffix):
            pos = split + j - 1
            lg = logits[pos] - logits[pos].max()
            pm = np.exp(lg)
            pm /= pm.sum()
            pc = cache_probs(prefix + suffix[:j], ids[pos], CFG["vocab"])
            for lam in lams:
                prob = (1 - lam) * pm[tok] + lam * pc[tok]
                tot[lam][0] += -np.log(max(prob, 1e-12))
                tot[lam][1] += 1
    out = {str(lam): dict(nll_per_token=round(v[0] / v[1], 4), n=v[1])
           for lam, v in tot.items()}
    print(json.dumps(out, indent=1))
    json.dump(dict(checkpoint=ckpt, blocks=len(blocks), results=out),
              open("cycle6_cache_receipt.json", "w"), indent=1)


if __name__ == "__main__":
    main()
