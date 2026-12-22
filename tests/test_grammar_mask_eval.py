import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle6 import CFG, DOC_SEP, MID, PRE, SUF
from cycle7_prep import load_bpe6
from grammar_mask_eval import classify_failure, generate_arm
from model2 import init_params

PROMPT = "<tok>\nfn add(a:i64, b:i64) -> i64 {\n  "


def _tiny_params():
    rng = np.random.default_rng(3)
    return {k: x.astype(np.float32)
            for k, x in init_params(CFG, rng).items()}


def test_masked_generation_never_emits_specials_and_is_deterministic():
    bpe, p = load_bpe6(), _tiny_params()
    jobs = [(PROMPT, 100), (PROMPT, 101)]
    a = generate_arm(p, bpe, jobs, "B", n_tokens=12)
    b = generate_arm(p, bpe, jobs, "B", n_tokens=12)
    assert [r["program"] for r in a] == [r["program"] for r in b]
    for r in a:
        assert r["specials_emitted"] == 0
        assert r["tokens_generated"] == 12
        assert len(r["mask_ms"]) == 12
        assert all(0 < n < 771 for n in r["mask_allowed"])
        for special in ("<fim_pre>", "<fim_suf>", "<fim_mid>"):
            assert special not in r["program"]


def test_empty_mask_falls_back_instead_of_freezing():
    bpe, p = load_bpe6(), _tiny_params()
    never = lambda prefix, b: np.zeros(b.vocab, dtype=bool)
    r = generate_arm(p, bpe, [(PROMPT, 100)], "B", n_tokens=5,
                     mask_fn=never)[0]
    assert r["masked_fallbacks"] == 5
    assert r["tokens_generated"] == 5


def test_unconstrained_arm_does_no_mask_work():
    bpe, p = load_bpe6(), _tiny_params()
    r = generate_arm(p, bpe, [(PROMPT, 100)], "A", n_tokens=5)[0]
    assert r["mask_ms"] == [] and r["masked_fallbacks"] == 0


def test_classify_failure_buckets():
    assert classify_failure("error: undeclared identifier x") == \
        "undeclared/unknown name"
    # tokc parse errors say "expected X, got Y" -- not type errors
    assert classify_failure(
        "tokc: cand.tok: line 2: expected ')', got 24") == \
        "parse/syntax"
    assert classify_failure(
        "ret: expected i64, got []u8 (no implicit conversion)") == \
        "type mismatch"
    assert classify_failure("tokc timeout") == "timeout"
    assert classify_failure("something odd") .startswith("other:")
