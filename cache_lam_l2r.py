"""Round Q: cache-LM lambda retune under L2R (inference-only, local).

Pre-registered 2026-12-22 BEFORE running (bars below; receipt
cache_lam_l2r_receipt.json). No training, AIO untouched, default
format stays PSM -- this prices the cache knob for whichever
format Erin picks; L2R is the strongest measured completer (M).

Why retune: cycle6 cache_lm swept coarse lams [0,.05,.1,.2,.3]
on ALL 100 author held blocks and picked .1 on the same data it
reported (selection on test). Q splits blocks deterministically
(sha256 parity of stripped text) into tune/confirm halves, picks
lam on tune only, and reports confirm untouched by selection.
Also adds top-1 (argmax) accuracy: ghost text is argmax-driven,
so an NLL win that flips argmax wrong is not a host win.

Protocol identical to cycle6.cache_eval otherwise: author held
blocks, header-stripped, last ctx256 ids, first half = current
file, second half scored TF, cache = prefix+suffix[:j] counts
(0.01 floor + 0.3 uni + 3.0 bi, normalised), cycle6 checkpoint.

Bars (fixed before run):
 Q1 confirm NLL gain at tune-chosen lam vs lam0 >= 0.03/token
    (cycle6 full-set gain at .1 was 1.7892->1.7079 = 0.0813).
 Q2 confirm top-1 at chosen lam >= top-1 at lam0 - 0.005.
 Q3 chosen lam interior: 0.02 <= lam <= 0.15 (grid edge = retune
    failed to bracket, not a recommendation).
Verdict cache_lam_ready iff Q1+Q2+Q3; else cache_lam_not_ready.
Either way Erin's call whether host ships cache at all.
"""
import collections, hashlib, json

import numpy as np

from cycle5 import AUTHORS, load_ckpt
from cycle6 import CFG, FimBPE, load_texts, strip_headers
from model2 import forward

LAMS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
BARS = dict(q1_confirm_nll_gain_min=0.03, q2_top1_drop_max=0.005,
            q3_lam_range=[0.02, 0.15])


def split_of(text):
    return "tune" if hashlib.sha256(text.encode()).digest()[0] % 2 == 0 \
        else "confirm"


def pick_lam(rows):
    """rows: {lam_str: {nll_per_token,...}} -> argmin lam (float)."""
    return min((float(k) for k in rows), key=lambda l: rows[str(l)]["nll_per_token"])


def verdict(chosen, confirm):
    gain = confirm["0.0"]["nll_per_token"] - confirm[str(chosen)]["nll_per_token"]
    drop = confirm["0.0"]["top1"] - confirm[str(chosen)]["top1"]
    q1 = gain >= BARS["q1_confirm_nll_gain_min"]
    q2 = drop <= BARS["q2_top1_drop_max"]
    q3 = BARS["q3_lam_range"][0] <= chosen <= BARS["q3_lam_range"][1]
    return dict(q1=bool(q1), q2=bool(q2), q3=bool(q3),
                confirm_nll_gain=round(gain, 4),
                confirm_top1_drop=round(drop, 4),
                verdict="cache_lam_ready" if (q1 and q2 and q3)
                else "cache_lam_not_ready")


def main():
    _, held_texts, _, _ = load_texts()
    bpe = FimBPE(json.load(open("bpe_tok771_fim.json"))["merges"])
    p = {k: x.astype(np.float32) for k, x in
         load_ckpt("checkpoints/cycle6_tok_bpe_fim.npz").items()}
    blocks = []  # (label, text)
    for label, _, _ in AUTHORS:
        blocks += [(label, strip_headers(b)) for b in
                   held_texts[label].split("\x00") if b.strip()]
    # acc[split][lam] = [nll_sum, top1_hits, n]; per-author confirm too
    acc = {s: {l: [0.0, 0, 0] for l in LAMS} for s in ("tune", "confirm")}
    used = collections.Counter()
    for label, text in blocks:
        ids = bpe.encode(text)[-CFG["ctx"]:]
        if len(ids) < 40:
            continue
        split_name = split_of(text)
        used[split_name] += 1
        sp = len(ids) // 2
        prefix, suffix = ids[:sp], ids[sp:]
        logits = forward(p, CFG, np.array([ids]))[0][0]
        uni = collections.Counter(prefix)
        bi = collections.defaultdict(collections.Counter)
        for a, b in zip(prefix, prefix[1:]):
            bi[a][b] += 1
        uni_total = len(prefix)
        for j, tok in enumerate(suffix):
            pos = sp + j - 1
            lg = logits[pos].astype(np.float64)
            lg -= lg.max()
            pm = np.exp(lg); pm /= pm.sum()
            prev = ids[pos]
            pc = np.full(CFG["vocab"], 0.01)
            for t, c in uni.items():
                pc[t] += 0.3 * c
            for t, c in bi[prev].items():
                pc[t] += 3.0 * c
            pc /= pc.sum()
            for lam in LAMS:
                mix = (1 - lam) * pm + lam * pc
                a = acc[split_name][lam]
                a[0] += -np.log(max(mix[tok], 1e-12))
                a[1] += int(np.argmax(mix) == tok)
                a[2] += 1
            bi[prev][tok] += 1; uni[tok] += 1; uni_total += 1
    rows = {s: {str(l): dict(nll_per_token=round(v[0] / v[2], 4),
                             top1=round(v[1] / v[2], 4), n=v[2])
                for l, v in acc[s].items()} for s in acc}
    chosen = pick_lam(rows["tune"])
    out = dict(round="Q", local_only=True, training=False,
               checkpoint="checkpoints/cycle6_tok_bpe_fim.npz",
               format_context="L2R completion (cache is host-side)",
               default_format_unchanged="psm",
               blocks_used=dict(used), lams=LAMS, bars=BARS,
               tune=rows["tune"], confirm=rows["confirm"],
               chosen_lam_from_tune=chosen,
               **verdict(chosen, rows["confirm"]))
    json.dump(out, open("cache_lam_l2r_receipt.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
