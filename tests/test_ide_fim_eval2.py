"""Round J: whole-file cache segments + verdict bars
(ide_fim_eval2.py). Segment construction is checked against
the round-G cases (kept window must be identical, whole-file
must extend it without crossing doc-sep file boundaries or
swallowing the middle); bars are checked on stub receipts.
No model forwards here -- the eval itself is the receipt.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim import DOC_SEP
from ide_fim_eval import rust_cases, tok_cases
from ide_fim_eval2 import (WHOLE_CAP, rust_cases_whole,
                           tok_cases_whole, verdicts)


def test_tok_whole_segments_extend_kept():
    _, kept = tok_cases()
    _, whole = tok_cases_whole()
    assert len(whole) == len(kept) == 75
    extended = 0
    for k, w in zip(kept, whole):
        assert w["prefix"] == k["prefix"]
        assert w["middle"] == k["middle"]
        assert w["suffix"] == k["suffix"]
        # whole prefix = kept (protocol cursor <=50); whole
        # suffix starts with kept suffix and may run longer;
        # middle never leaks into either cache segment beyond
        # what the kept window already contained
        assert w["whole_prefix"] == k["prefix"]
        assert w["whole_suffix"][:len(k["suffix"])] == k["suffix"]
        assert len(w["whole_suffix"]) >= len(k["suffix"])
        extended += len(w["whole_suffix"]) > len(k["suffix"])
    assert extended > 0     # whole-file actually differs


def test_rust_whole_segments_bounded():
    _, kept = rust_cases()
    _, whole = rust_cases_whole()
    assert len(whole) == len(kept) == 80
    for k, w in zip(kept, whole):
        assert w["prefix"] == k["prefix"]
        assert w["middle"] == k["middle"]
        assert w["suffix"] == k["suffix"]
        # kept window is the cursor-adjacent end/head of whole
        assert w["whole_prefix"][-len(k["prefix"]):] == k["prefix"]
        assert w["whole_suffix"][:len(k["suffix"])] == k["suffix"]
        assert len(w["whole_prefix"]) <= WHOLE_CAP
        assert len(w["whole_suffix"]) <= WHOLE_CAP
        # doc-sep = file boundary: never crossed
        assert DOC_SEP not in w["whole_prefix"]
        assert DOC_SEP not in w["whole_suffix"]
    assert max(len(w["whole_prefix"]) for w in whole) > 50
    assert max(len(w["whole_suffix"]) for w in whole) > 40


def _tf_stub(kept_nll, whole_nll, spm_gain_extra=0.0):
    def row(nll, acc=0.5):
        # np.float64 like the real TF rows: verdicts must stay
        # JSON-serializable (np.bool_ crashed the first receipt)
        return {"middle_nll": np.float64(nll),
                "argmax_acc": np.float64(acc), "n_tokens": 100}
    return {
        "psm": {"kept": {"0.0": row(2.0), "0.1": row(kept_nll)},
                "whole": {"0.0": row(2.0), "0.1": row(whole_nll)}},
        "spm": {"kept": {"0.0": row(2.5), "0.1": row(2.4)},
                "whole": {"0.0": row(2.5),
                          "0.1": row(2.5 - (2.0 - whole_nll)
                                     - spm_gain_extra)}},
    }


def test_verdict_bars():
    # whole beats kept by >=0.01 on both packs -> clears
    tf = {"a": _tf_stub(1.90, 1.88), "b": _tf_stub(3.10, 3.05)}
    v = verdicts(tf, {})
    assert v["tf_whole_vs_kept_lam0.1"]["clears_bar"] is True
    assert v["tf_spm_interaction"]["a"][
        "interaction_spm_minus_psm"] == 0.0
    # one pack short of the bar -> does not clear
    tf = {"a": _tf_stub(1.90, 1.895), "b": _tf_stub(3.10, 3.05)}
    v = verdicts(tf, {})
    assert v["tf_whole_vs_kept_lam0.1"]["clears_bar"] is False
    # greedy: sim gain on both + repeats not up
    def grow(sim, rep):
        return {"mean_edit_sim": sim, "repeat6_rate": rep}
    greedy = {p: {"psm_none": grow(0.30, 0.1),
                  "psm_whole_lam0.1": grow(0.32, 0.1)}
              for p in ("a", "b")}
    v = verdicts({}, greedy)
    assert v["greedy_whole_lam0.1_vs_none"]["clears_bar"] is True
    greedy["b"]["psm_whole_lam0.1"] = grow(0.32, 0.2)
    v = verdicts({}, greedy)
    assert v["greedy_whole_lam0.1_vs_none"]["clears_bar"] is False
    json.dumps(verdicts(tf, greedy))   # receipt must serialize


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
