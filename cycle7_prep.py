"""Cycle 7 prep: FIM fixes after cycle 6's FIM metric failure.

Cycle 6 (PSM, loss on all positions, random token spans, seq128):
teacher-forced middle NLL 2.0100 vs L2R 1.6045 (75 held author
blocks, prefix<=50/suffix<=40). Diagnosis, three compounding causes
this module prototypes fixes for (no long training here):

1. Loss dilution. A cycle-6 FIM row has 128 target positions but the
   middle is only 12-43 (+doc-sep): ~78% of the FIM-row loss teaches
   predicting the already-given prefix/suffix, ~22% teaches the
   actual infill. Fix: middle-only loss mask (weights 1 on middle
   + doc-sep targets, 0 elsewhere; L2R rows keep weight 1
   everywhere). Implemented as per-position `loss_weights` in
   model2.forward/backward (None = old plain mean, unchanged),
   normalised by weight sum so a batch's gradient scale does not
   depend on how many middle tokens it happened to draw.
   Consequence to pre-register for cycle 7: with half FIM rows, the
   FIM share of total loss mass drops from 50% of positions to
   ~ (0.5*28)/(0.5*128+0.5*28) ~= 18% of weighted positions at
   seq128. If that under-weights FIM, raise the FIM row fraction
   (e.g. 0.75) or upweight middle positions -- decide before the
   run, not after seeing results. `make_batch7(..., fim_frac=)`.

2. Format order. PSM = PRE prefix SUF suffix MID middle: the prefix
   tail (cursor context, most predictive of the middle's first
   tokens) is separated from the middle by the whole suffix, i.e.
   maximal RoPE distance. SPM = SUF suffix PRE prefix MID middle
   puts prefix tail adjacent to MID+middle and suffix first (it is
   conditioning context, read once). Same 3 specials, same vocab,
   inference prompt changes only in block order.
   `spm_sequence` / `psm_sequence` (the latter = cycle6 format,
   kept as control).

3. Span shape. Cycle 6 cut middle at random token offsets, so the
   model mostly practised completing mid-line fragments whose
   boundaries never occur at an IDE cursor-in-a-block. Fix:
   block-aligned spans -- middle starts at a line start, ends at a
   line end, and (preferred) brace depth at its start equals depth
   at its end, i.e. a whole statement/block. Sampling falls back
   line-aligned -> any-boundary, and reports which tier it used so
   the fallback rate on the real pool is measurable, not assumed.
   `sample_block_span`.

Plus seq256: CFG ctx is already 256; cycle 6 trained seq128 so an
IDE prefix50+suffix40+middle24+specials ~= 118 barely fit and any
real file context overflowed the trained length. `make_batch7`
takes seq=256 (span 253). Equal-positions vs cycle 6 (614,400) at
batch8/seq256 is 300 steps, not 600 -- or batch4/seq256/600 steps.
Pre-register which; do not silently double the budget.

Grammar-mask-v3 prototype (queue item 3, port of cycle-3 mask v2
from vocab512 to vocab771): `grammar_mask_v3` reuses cycle3.piece_ok
over FimBPE pieces and additionally bans the 3 FIM specials and
doc-sep explicitly: piece_ok's identifier rule happens to ban
"<fim_pre>" in code context, but its in-string/in-comment early
return allows all specials there, and doc-sep (\\x00, decoded as
newline) is allowed almost everywhere -- a naive port would let
the model emit FIM specials inside strings/comments and stop
tokens mid-program. Design notes in OPTIMIZATION.md.

Cheap evaluation (`--eval`, `--smoke N`): teacher-forced middle NLL
on the same 75-block held protocol for PSM (trained format) vs SPM
(untrained format -- zero-shot transfer only, NOT evidence about
SPM after training) vs L2R, on cycle-6 weights; and an optional
<=60-step fine-tune smoke from cycle-6 weights, old bundle
(PSM/all-loss/random spans) vs new bundle (SPM/middle-only/
block-aligned), same steps/seed/LR, then the same eval. Smoke is a
plumbing + direction check, not a cycle-7 verdict. Nothing here
writes weights or receipts for a real run; smoke params are
discarded. LOCAL ONLY, nothing pushed.
"""
import argparse, json, time

import numpy as np

from cycle6 import (BPE_VOCAB, CFG, DOC_SEP, FimBPE, MID, PRE, SUF,
                    fim_sequence, load_texts, pools_and_held,
                    strip_headers)
from cycle5 import AUTHORS, load_ckpt
from model2 import backward, forward
from opt_cycle import is_hidden, newton_schulz

CKPT6 = "checkpoints/cycle6_tok_bpe_fim.npz"


# --- span sampling ---------------------------------------------------

def _depths(span, tokens):
    """Brace depth before each position 0..len(span) (strings/comments
    ignored -- pieces rarely split them; heuristic, documented)."""
    d = np.zeros(len(span) + 1, dtype=np.int64)
    for i, t in enumerate(span):
        piece = tokens[t]
        d[i + 1] = d[i] + piece.count("{") - piece.count("}")
    return d


def sample_block_span(span, tokens, rng, min_ctx=20, min_mid=12,
                      max_mid=43):
    """Pick (pre_len, mid_len, tier) for a span.

    Tier 'block': middle starts at a line's first code token and
    ends at a line's last code token, brace depth equal at both
    cuts. NOTE the vocab771 BPE merges newline+indent into one
    whitespace piece ("\\n  "), so a line start is the code token
    after an all-whitespace piece containing a newline -- pieces
    ending in "\\n" are rare (4/125 in the unit-test text) and a
    naive endswith check silently degenerates to tier 'any'.
    Tier 'line': line-aligned only. Tier 'any': cycle-6 random cut.
    """
    n = len(span)
    ws_nl = [tokens[t].strip() == "" and "\n" in tokens[t]
             for t in span]
    starts = [i for i in range(min_ctx, n - min_ctx - min_mid + 1)
              if ws_nl[i - 1] and not ws_nl[i]]
    depth = _depths(span, tokens)
    block, line = [], []
    for s in starts:
        for e in range(s + min_mid, min(s + max_mid, n - min_ctx) + 1):
            if not (e == n or ws_nl[e]):
                continue
            line.append((s, e - s))
            if depth[s] == depth[e]:
                block.append((s, e - s))
    for tier, cands in (("block", block), ("line", line)):
        if cands:
            s, m = cands[int(rng.integers(len(cands)))]
            return s, m, tier
    mid_len = int(rng.integers(min_mid, max_mid + 1))
    pre_len = int(rng.integers(min_ctx, n - mid_len - min_ctx + 1))
    return pre_len, mid_len, "any"


# --- FIM formats -----------------------------------------------------

def _assemble(span, pre_len, mid_len, fmt):
    prefix = span[:pre_len]
    middle = span[pre_len:pre_len + mid_len]
    suffix = span[pre_len + mid_len:]
    if fmt == "psm":
        parts = [[PRE], prefix, [SUF], suffix, [MID], middle]
    elif fmt == "spm":
        parts = [[SUF], suffix, [PRE], prefix, [MID], middle]
    else:
        raise ValueError(fmt)
    ids = np.concatenate(parts + [[DOC_SEP]]).astype(np.int64)
    # weight per target position (ids[1:]): 1 on middle + doc-sep
    w = np.zeros(len(ids) - 1, dtype=np.float64)
    w[len(ids) - 1 - (mid_len + 1):] = 1.0
    return ids, w


def spm_sequence(span, rng, tokens=None, block_aligned=True,
                 min_ctx=20, min_mid=12, max_mid=43):
    """SPM transform -> (ids len(span)+4, middle-only weights, tier)."""
    if block_aligned:
        assert tokens is not None
        pre_len, mid_len, tier = sample_block_span(
            span, tokens, rng, min_ctx, min_mid, max_mid)
    else:
        mid_len = int(rng.integers(min_mid, max_mid + 1))
        pre_len = int(rng.integers(
            min_ctx, len(span) - mid_len - min_ctx + 1))
        tier = "any"
    ids, w = _assemble(span, pre_len, mid_len, "spm")
    return ids, w, tier


def psm_sequence(span, rng, tokens=None, block_aligned=False,
                 min_ctx=20, min_mid=12, max_mid=43):
    """Cycle-6 PSM format with weights returned (control arm)."""
    if block_aligned:
        pre_len, mid_len, tier = sample_block_span(
            span, tokens, rng, min_ctx, min_mid, max_mid)
    else:
        mid_len = int(rng.integers(min_mid, max_mid + 1))
        pre_len = int(rng.integers(
            min_ctx, len(span) - mid_len - min_ctx + 1))
        tier = "any"
    ids, w = _assemble(span, pre_len, mid_len, "psm")
    return ids, w, tier


def make_batch7(pool, rng, batch, seq, tokens, fmt="spm",
                middle_only=True, block_aligned=True, fim_frac=0.5,
                min_ctx=20, min_mid=12, max_mid=43,
                spm_share_of_fim=0.8, middle_weight=1.0):
    """Rows: fim_frac FIM (new bundle), rest L2R. Returns
    idx, tgt, loss_weights (each batch x seq), tier counts.
    seq=128 -> span125 (cycle-6 geometry); seq=256 -> span253.
    fmt="mixed" (round P prereg, CYCLE7_PREREG.md): FIM rows
    split deterministically spm_share_of_fim SPM / rest PSM
    (batch8 fim_frac0.75 -> L2R2/SPM5/PSM1); row order L2R,
    SPM, PSM. middle_weight scales FIM middle+doc-sep weights
    (loss-mass lever; 1.0 = prior behaviour exactly)."""
    if fmt not in ("spm", "psm", "mixed"):
        raise ValueError(fmt)
    span_len = seq - 3
    n_fim = int(round(batch * fim_frac))
    n_spm = (n_fim if fmt == "spm" else 0 if fmt == "psm"
             else int(round(n_fim * spm_share_of_fim)))
    rows, weights, tiers = [], [], {}
    for i in range(batch):
        if i < batch - n_fim:
            s = int(rng.random() * (len(pool) - seq - 1))
            rows.append(pool[s:s + seq + 1])
            weights.append(np.ones(seq))
        else:
            for _try in range(20):
                s = int(rng.random() * (len(pool) - span_len - 1))
                span = pool[s:s + span_len]
                if not (span == DOC_SEP).any():
                    break
            fn = (spm_sequence if i - (batch - n_fim) < n_spm
                  else psm_sequence)
            ids, w, tier = fn(span, rng, tokens, block_aligned,
                              min_ctx, min_mid, max_mid)
            tiers[tier] = tiers.get(tier, 0) + 1
            rows.append(ids)
            weights.append(w * middle_weight if middle_only
                           else np.ones(seq))
    rows = np.stack(rows)
    return rows[:, :-1], rows[:, 1:], np.stack(weights), tiers


# --- grammar mask v3 (vocab771 port of cycle-3 mask v2) --------------

def grammar_mask_v3(prefix, bpe):
    """bool[771]: pieces allowed as next token after `prefix` text.

    Reuses cycle3.piece_ok (bracket stack, string/comment, operator
    and identifier-whitelist rules) over FimBPE pieces; additionally
    bans FIM specials (768-770) and doc-sep, which piece_ok alone
    allows inside strings/comments (early return) / generally.
    """
    from cycle3 import _init_pieces, piece_ok, prefix_state
    _init_pieces(bpe, bpe.vocab)
    state = prefix_state(prefix)
    ok = np.array([piece_ok(prefix, bpe.tokens[i], state)
                   for i in range(bpe.vocab)])
    ok[[PRE, SUF, MID, DOC_SEP]] = False
    return ok


# --- cheap eval on cycle-6 weights -----------------------------------

def held_blocks(held_texts):
    blocks = []
    for label, _, _ in AUTHORS:
        blocks += [strip_headers(b) for b in
                   held_texts[label].split("\x00") if b.strip()]
    return blocks


def middle_nll(p, bpe, blocks, fmt):
    """Teacher-forced middle NLL/argmax, cycle-6 protocol:
    prefix<=50, suffix<=40, mid 8-24, eligible len>=60."""
    stats = [0.0, 0, 0]
    for text in blocks:
        ids = bpe.encode(text)
        if len(ids) < 60:
            continue
        pre_len = min(50, int(len(ids) * 0.45))
        mid_len = min(24, max(8, int(len(ids) * 0.2)))
        prefix = ids[:pre_len]
        middle = ids[pre_len:pre_len + mid_len]
        suffix = ids[pre_len + mid_len:pre_len + mid_len + 40]
        if fmt == "psm":
            seq = [PRE] + prefix + [SUF] + suffix + [MID] + middle
            start = len(seq) - mid_len
        elif fmt == "spm":
            seq = [SUF] + suffix + [PRE] + prefix + [MID] + middle
            start = len(seq) - mid_len
        elif fmt == "l2r":
            seq = prefix + middle
            start = len(prefix)
        else:
            raise ValueError(fmt)
        logits = forward(p, CFG, np.array([seq]))[0][0]
        for j, tok in enumerate(middle):
            lg = logits[start + j - 1].astype(np.float64)
            lg = lg - lg.max()
            prob = np.exp(lg) / np.exp(lg).sum()
            stats[0] += -np.log(max(prob[tok], 1e-12))
            stats[1] += 1
            stats[2] += int(np.argmax(lg) == tok)
    nll, n, correct = stats
    return dict(middle_nll_per_token=round(nll / n, 4), n_tokens=n,
                argmax_accuracy=round(correct / n, 4))


def load_bpe6():
    merges = [tuple(m) for m in
              json.load(open("bpe_tok771_fim.json"))["merges"]]
    return FimBPE(merges)


def smoke(pool, bpe, blocks, steps, bundle, lr_base=1e-3):
    """Fine-tune a COPY of cycle-6 weights, `steps`<=60, discard.
    bundle 'old': PSM + all-position loss + random spans (cycle 6).
    bundle 'new': SPM + middle-only + block-aligned. Same seed,
    batch8 seq128, Muon+AdamW at half cycle-6 LR, constant-ish WSD
    over the smoke horizon. Direction/plumbing check only."""
    assert steps <= 60
    p = {k: x.astype(np.float32) for k, x in load_ckpt(CKPT6).items()}
    rng = np.random.default_rng(20261222)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    tiers, losses = {}, []
    t0 = time.time()
    for step in range(1, steps + 1):
        if bundle == "old":
            idx, tgt, w, t = make_batch7(
                pool, rng, 8, 128, bpe.tokens, fmt="psm",
                middle_only=False, block_aligned=False)
        else:
            idx, tgt, w, t = make_batch7(
                pool, rng, 8, 128, bpe.tokens, fmt="spm",
                middle_only=True, block_aligned=True)
        for k, c in t.items():
            tiers[k] = tiers.get(k, 0) + c
        loss, cache = forward(p, CFG, idx, tgt, loss_weights=w)
        g = backward(p, CFG, idx, tgt, cache, loss_weights=w)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = lr_base * (1.0 - 0.5 * step / steps)
        mlr = 10 * lr  # cycle-6 Muon/Adam ratio (0.02 / 2e-3)
        for k in p:
            if is_hidden(k):
                m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                upd = newton_schulz(g[k] + 0.95 * m[k])
                scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                p[k] -= mlr * scale * upd
                p[k] -= (mlr * 0.1 * p[k]).astype(np.float32)
            else:
                gg = g[k].astype(np.float32)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.95 * v[k] + 0.05 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.95 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(
                    np.float32)
                if p[k].ndim == 2:
                    p[k] -= (lr * 0.1 * p[k]).astype(np.float32)
        losses.append(float(loss))
    out = dict(bundle=bundle, steps=steps, lr_base=lr_base,
               tiers=tiers,
               loss_first5=round(float(np.mean(losses[:5])), 4),
               loss_last5=round(float(np.mean(losses[-5:])), 4),
               seconds=round(time.time() - t0, 1),
               eval={fmt: middle_nll(p, bpe, blocks, fmt)
                     for fmt in ("psm", "spm", "l2r")})
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true",
                    help="TF middle NLL psm/spm/l2r on cycle6 weights")
    ap.add_argument("--smoke-lr", type=float, default=1e-3)
    ap.add_argument("--smoke", type=int, default=0,
                    help="fine-tune smoke steps per bundle (<=60)")
    ap.add_argument("--tiers", type=int, default=0,
                    help="sample N spans from real pool, report tiers")
    args = ap.parse_args()
    bpe = load_bpe6()
    train_texts, held_texts, _, _ = load_texts()
    blocks = held_blocks(held_texts)
    result = {}
    if args.eval:
        p = {k: x.astype(np.float32)
             for k, x in load_ckpt(CKPT6).items()}
        result["cycle6_weights_eval"] = {
            fmt: middle_nll(p, bpe, blocks, fmt)
            for fmt in ("psm", "spm", "l2r")}
        print(json.dumps(result["cycle6_weights_eval"]), flush=True)
    if args.tiers or args.smoke:
        pool, _, _, _ = pools_and_held(bpe, train_texts, held_texts,
                                       1, 8, 128)
    if args.tiers:
        rng = np.random.default_rng(1)
        tiers = {}
        for _ in range(args.tiers):
            for _try in range(20):
                s = int(rng.random() * (len(pool) - 126))
                span = pool[s:s + 125]
                if not (span == DOC_SEP).any():
                    break
            _, _, tier = spm_sequence(span, rng, bpe.tokens, True)
            tiers[tier] = tiers.get(tier, 0) + 1
        result["span_tiers_seq128"] = tiers
        print(json.dumps(tiers), flush=True)
    if args.smoke:
        result["smoke"] = [smoke(pool, bpe, blocks, args.smoke, b,
                                 args.smoke_lr)
                           for b in ("old", "new")]
    json.dump(result, open("cycle7_prep_receipt.json", "w"), indent=1)
    print("wrote cycle7_prep_receipt.json")


if __name__ == "__main__":
    main()
