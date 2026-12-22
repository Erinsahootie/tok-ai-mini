import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle6 import (BPE_VOCAB, CFG, DOC_SEP, FIM_SPAN, MID, PRE, SUF,
                    FimBPE, fim_sequence, make_batch, strip_headers)
from cycle2 import TARGET
from model2 import init_params


def test_exact_1m_config():
    p = init_params(CFG, np.random.default_rng(0))
    assert sum(x.size for x in p.values()) == TARGET == 1024000
    assert CFG["vocab"] == 771 and CFG["tied"] == 1 and CFG["rope"] == 1
    assert "pos_emb" not in p and "head" not in p


def test_fim_tokenizer_vocab_and_roundtrip():
    import json
    merges = [tuple(m) for m in
              json.load(open("bpe_tok768_stripped.json"))["merges"]]
    bpe = FimBPE(merges)
    assert bpe.vocab == BPE_VOCAB + 3 == CFG["vocab"]
    text = "fn main() !io {\n  print(42); print(\"\\n\")\n}\n"
    assert bpe.decode(bpe.encode(text)) == text
    # specials decode visibly, never produced by plain encode
    assert bpe.decode([PRE, SUF, MID]) == "<fim_pre><fim_suf><fim_mid>"
    assert max(bpe.encode(text)) < BPE_VOCAB


def test_strip_headers():
    text = "// claude/001_gcd.tok\n<tok>\nfn main() !io {}\n</tok>\n"
    assert strip_headers(text) == "<tok>\nfn main() !io {}\n"
    # ordinary comments survive
    assert strip_headers("// hello\nfn f() {}\n") == "// hello\nfn f() {}\n"


def test_fim_sequence_invariants():
    rng = np.random.default_rng(7)
    span = np.arange(1000, 1000 + FIM_SPAN, dtype=np.int64)
    seq = fim_sequence(span, rng)
    assert len(seq) == FIM_SPAN + 4 == 129
    assert seq[0] == PRE and seq[-1] == DOC_SEP
    suf_at = int(np.where(seq == SUF)[0][0])
    mid_at = int(np.where(seq == MID)[0][0])
    prefix, suffix, middle = seq[1:suf_at], seq[suf_at + 1:mid_at], \
        seq[mid_at + 1:-1]
    assert len(prefix) >= 20 and len(suffix) >= 20
    assert 12 <= len(middle) <= 43
    # reconstruction: prefix + middle + suffix is the original span
    assert np.array_equal(
        np.concatenate([prefix, middle, suffix]), span)


def test_make_batch_half_fim_deterministic():
    pool = np.tile(np.arange(200, 400, dtype=np.int64), 50)
    idx1, tgt1 = make_batch(pool, np.random.default_rng(3), 8, 128)
    idx2, tgt2 = make_batch(pool, np.random.default_rng(3), 8, 128)
    assert idx1.shape == tgt1.shape == (8, 128)
    assert np.array_equal(idx1, idx2) and np.array_equal(tgt1, tgt2)
    # FIM rows (second half) start with PRE, end target DOC_SEP
    assert (idx1[4:, 0] == PRE).all()
    assert (tgt1[4:, -1] == DOC_SEP).all()
    # L2R rows contain no FIM specials
    assert (idx1[:4] < BPE_VOCAB).all()
