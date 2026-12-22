import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle6 import CFG, DOC_SEP, MID, PRE, SUF
from cycle7_prep import (grammar_mask_v3, load_bpe6, make_batch7,
                         psm_sequence, sample_block_span, spm_sequence)
from model2 import backward, forward, init_params

TOKENS = None  # filled lazily (real vocab771 pieces)


def tokens():
    global TOKENS
    if TOKENS is None:
        TOKENS = load_bpe6().tokens
    return TOKENS


def _split(ids, first, second):
    a = int(np.where(ids == first)[0][0])
    b = int(np.where(ids == second)[0][0])
    c = int(np.where(ids == MID)[0][0])
    return ids[a + 1:b], ids[b + 1:c], ids[c + 1:-1]


def test_spm_order_reconstruction_and_mask():
    rng = np.random.default_rng(7)
    span = np.arange(100, 225, dtype=np.int64)  # 125, no specials
    ids, w, tier = spm_sequence(span, rng, tokens(),
                                block_aligned=False)
    assert len(ids) == 129 and ids[0] == SUF and ids[-1] == DOC_SEP
    suffix, prefix, middle = _split(ids, SUF, PRE)
    assert np.array_equal(
        np.concatenate([prefix, middle, suffix]), span)
    assert len(prefix) >= 20 and len(suffix) >= 20
    assert 12 <= len(middle) <= 43
    # middle-only weights: exactly middle+doc-sep targets are 1
    assert w.shape == (128,) and w.sum() == len(middle) + 1
    assert (w[:-(len(middle) + 1)] == 0).all()
    assert (w[-(len(middle) + 1):] == 1).all()
    # targets under weight 1 are middle then doc-sep
    assert np.array_equal(ids[1:][w == 1],
                          np.concatenate([middle, [DOC_SEP]]))


def test_psm_control_matches_cycle6_layout():
    rng = np.random.default_rng(7)
    span = np.arange(100, 225, dtype=np.int64)
    ids, w, _ = psm_sequence(span, rng, tokens(), block_aligned=False)
    assert ids[0] == PRE and ids[-1] == DOC_SEP
    prefix, suffix, middle = _split(ids, PRE, SUF)
    assert np.array_equal(
        np.concatenate([prefix, middle, suffix]), span)


def test_block_aligned_span_is_line_and_brace_aligned():
    bpe = load_bpe6()
    text = ("fn f(x:i64) -> i64 {\n"
            "  a := x + 1;\n"
            "  if a > 2 {\n"
            "    a = a * 3;\n"
            "    a = a + 1\n"
            "  }\n"
            "  ret a\n"
            "}\n") * 6
    span = np.array(bpe.encode(text)[:125], dtype=np.int64)
    assert len(span) == 125
    rng = np.random.default_rng(3)
    tiers = set()
    for _ in range(50):
        pre, mid, tier = sample_block_span(span, bpe.tokens, rng)
        tiers.add(tier)
        if tier in ("block", "line"):
            # BPE merges newline+indent: prev piece is whitespace
            # with a newline, middle starts/ends on code tokens
            prev = bpe.tokens[span[pre - 1]]
            assert prev.strip() == "" and "\n" in prev
            assert bpe.tokens[span[pre]].strip() != ""
            assert bpe.tokens[span[pre + mid - 1]].strip() != ""
        if tier == "block":
            from cycle7_prep import _depths
            d = _depths(span, bpe.tokens)
            assert d[pre] == d[pre + mid]
    assert "block" in tiers  # whole-block middles are reachable


def test_make_batch7_seq128_and_seq256():
    pool = np.tile(np.arange(100, 700, dtype=np.int64), 40)
    for seq in (128, 256):
        idx, tgt, w, tiers = make_batch7(
            pool, np.random.default_rng(5), 8, seq, tokens())
        assert idx.shape == tgt.shape == w.shape == (8, seq)
        # L2R half: all weights 1, no specials
        assert (w[:4] == 1).all() and (idx[:4] < 768).all()
        # FIM half: SPM start, doc-sep target, middle-only weights
        assert (idx[4:, 0] == SUF).all()
        assert (tgt[4:, -1] == DOC_SEP).all()
        assert ((w[4:].sum(axis=1) >= 13)
                & (w[4:].sum(axis=1) <= 44)).all()
        assert sum(tiers.values()) == 4
    # deterministic
    a = make_batch7(pool, np.random.default_rng(5), 8, 128, tokens())
    b = make_batch7(pool, np.random.default_rng(5), 8, 128, tokens())
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2])


def test_weighted_loss_matches_unweighted_and_masks_grad():
    cfg = dict(vocab=64, d=32, layers=1, heads=2, ctx=32, mlp=64,
               rope=1, tied=1, act="relu", rms=0)
    p = {k: x.astype(np.float64)
         for k, x in init_params(cfg, np.random.default_rng(0)).items()}
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 64, (2, 16))
    tgt = rng.integers(0, 64, (2, 16))
    loss0, cache0 = forward(p, cfg, idx, tgt)
    g0 = backward(p, cfg, idx, tgt, cache0)
    ones = np.ones((2, 16))
    loss1, cache1 = forward(p, cfg, idx, tgt, loss_weights=ones)
    g1 = backward(p, cfg, idx, tgt, cache1, loss_weights=ones)
    assert abs(loss0 - loss1) < 1e-12
    for k in g0:
        assert np.allclose(g0[k], g1[k], atol=1e-12), k
    # half mask: loss = mean over kept positions only (numeric check
    # via finite difference on one embedding entry)
    w = np.zeros((2, 16)); w[:, :8] = 1.0
    loss2, cache2 = forward(p, cfg, idx, tgt, loss_weights=w)
    g2 = backward(p, cfg, idx, tgt, cache2, loss_weights=w)
    k, i, j, eps = "tok_emb", 3, 5, 1e-6
    orig = p[k][i, j]
    p[k][i, j] = orig + eps
    lp, _ = forward(p, cfg, idx, tgt, loss_weights=w)
    p[k][i, j] = orig - eps
    lm, _ = forward(p, cfg, idx, tgt, loss_weights=w)
    p[k][i, j] = orig
    assert abs((lp - lm) / (2 * eps) - g2[k][i, j]) < 1e-6


def test_grammar_mask_v3_vocab771():
    bpe = load_bpe6()
    ok = grammar_mask_v3("fn main() !io {\n  print(", bpe)
    assert ok.shape == (771,)
    # FIM specials + doc-sep always banned (the v3 port fix)
    assert not ok[[PRE, SUF, MID, DOC_SEP]].any()
    # a plain digit piece is allowed inside print(
    digit = bpe.encode("42")[0]
    assert ok[digit]
    # closing brace mismatched against '(' is banned
    close = bpe.encode("}")[0]
    assert not ok[close]
    # fn keyword inside a body (stack non-empty) is banned
    fn_piece = [i for i, t in enumerate(bpe.tokens)
                if t.strip() == "fn"][0]
    assert not ok[fn_piece]
    # mask is selective but not empty at a normal prefix
    assert 50 < ok.sum() < 771
