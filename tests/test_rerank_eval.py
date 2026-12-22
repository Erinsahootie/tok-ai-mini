import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from rerank_eval import select


def _cand(kind, score, raw=False, repair=False):
    return dict(kind=kind, mean_logprob=score,
                raw=dict(compiled=raw), repair=dict(compiled=repair))


CANDS = [_cand("paired", -2.0), _cand("paired", -1.0, repair=True),
         _cand("extra", -0.5), _cand("greedy", -1.5, raw=True,
                                     repair=True)]


def test_select_modes():
    assert select(CANDS, "first") == 0
    assert select(CANDS, "greedy") == 3
    assert select(CANDS, "model_score") == 2
    # oracle prefers a compiling candidate over higher score
    assert select(CANDS, "oracle_raw") == 3
    assert select(CANDS, "oracle_repair") == 1  # best score compiling


def test_oracle_falls_back_to_model_score():
    none_compile = [_cand("paired", -2.0), _cand("greedy", -1.0)]
    assert select(none_compile, "oracle_raw") == 1
    assert select(none_compile, "oracle_repair") == 1
