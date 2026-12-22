"""Rounds M+N: join metrics + verdict bars (ide_fim_eval4.py).
Pure functions on stub receipts -- no model forwards, no elf;
the eval itself is the receipt. Written 2026-12-22 with bars
pre-registered in ide_fim_eval4.py before any M/N numbers.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim_eval4 import (join_metrics_row, raw_overlap_chars,
                           verdicts_m, verdicts_n)


def test_raw_overlap():
    assert raw_overlap_chars("abc", "\n  print(x);") == 0
    assert raw_overlap_chars("x = 1;\n  print", "\n  print(x);") == 8
    # longest wins, short overlaps counted (seam keeps <4)
    assert raw_overlap_chars("ret x;", ";") == 1
    assert raw_overlap_chars("", "abc") == 0
    assert raw_overlap_chars("abc", "") == 0
    assert raw_overlap_chars("aaaa", "aaab") == 3


def test_join_metrics_row():
    # gen duplicates the suffix head verbatim: exact continuation
    r = join_metrics_row("let n = 0;\n    n\n}",
                         "let n = 0;", "let n = 0;",
                         "\n    n\n}\n")
    assert r["raw_overlap_chars"] == 8
    assert r["overlap_ge4"] == 1
    assert r["exact_continuation_8"] == 1
    assert r["exact_continuation_16"] == 0
    # trimmed gen == true middle: window + joined sim perfect
    assert r["join_window_sim"] == 1.0
    assert r["joined_sim"] == 1.0
    # unrelated gen joins worse than the true middle
    bad = join_metrics_row("zzzz qqqq", "zzzz qqqq",
                           "let n = 0;", "\n    n\n}\n")
    assert bad["raw_overlap_chars"] == 0
    assert bad["join_window_sim"] < 1.0
    assert bad["joined_sim"] < r["joined_sim"]


def _stub(sim, nll, join_nll, window, ov4):
    tf = {f: {"middle_nll": nll[f]} for f in sim}
    greedy = {f: {"mean_edit_sim": sim[f]} for f in sim}
    join = {f: {"join_tf_nll": join_nll[f],
                "mean_join_window_sim": window[f],
                "overlap_ge4_rate": ov4[f]} for f in sim}
    return tf, greedy, join


def _packs(tf, greedy, join):
    return ({p: tf for p in ("a", "b")},
            {p: greedy for p in ("a", "b")},
            {p: join for p in ("a", "b")})


def test_verdicts_m_clears():
    tf, greedy, join = _stub(
        sim={"psm": 0.30, "spm": 0.37, "l2r": 0.45},
        nll={"psm": 2.0, "spm": 1.77, "l2r": 1.60},
        join_nll={"psm": 2.5, "spm": 2.4, "l2r": 2.42},
        window={"psm": 0.60, "spm": 0.65, "l2r": 0.66},
        ov4={"psm": 0.02, "spm": 0.04, "l2r": 0.06})
    v = verdicts_m(*_packs(tf, greedy, join))
    assert v["m3_verdict"] == "l2r_default_candidate_clears"
    assert v["m1_completion_both_packs"] is True
    assert v["m2_join_noninferior_both_packs"] is True
    json.dumps(v)


def test_verdicts_m_join_cost():
    # completion wins, but join TF NLL is 0.20 worse than best
    # FIM (margin 0.05) -> completion-only verdict
    tf, greedy, join = _stub(
        sim={"psm": 0.30, "spm": 0.37, "l2r": 0.45},
        nll={"psm": 2.0, "spm": 1.77, "l2r": 1.60},
        join_nll={"psm": 2.5, "spm": 2.4, "l2r": 2.60},
        window={"psm": 0.60, "spm": 0.65, "l2r": 0.66},
        ov4={"psm": 0.02, "spm": 0.04, "l2r": 0.06})
    v = verdicts_m(*_packs(tf, greedy, join))
    assert v["m3_verdict"] == "l2r_completion_only_join_cost"
    assert v["per_pack"]["a"]["m2_sub_bars"][
        "join_tf_nll_ok"] is False
    # overlap duplication alone can also sink M2
    join["l2r"]["join_tf_nll"] = 2.42
    join["l2r"]["overlap_ge4_rate"] = 0.20
    v = verdicts_m(*_packs(tf, greedy, join))
    assert v["m3_verdict"] == "l2r_completion_only_join_cost"
    assert v["per_pack"]["a"]["m2_sub_bars"][
        "overlap_ge4_ok"] is False


def test_verdicts_m_not_candidate():
    # sim win but TF NLL only ties SPM -> M1 fails
    tf, greedy, join = _stub(
        sim={"psm": 0.30, "spm": 0.37, "l2r": 0.45},
        nll={"psm": 2.0, "spm": 1.77, "l2r": 1.76},
        join_nll={"psm": 2.5, "spm": 2.4, "l2r": 2.42},
        window={"psm": 0.60, "spm": 0.65, "l2r": 0.66},
        ov4={"psm": 0.02, "spm": 0.04, "l2r": 0.06})
    v = verdicts_m(*_packs(tf, greedy, join))
    assert v["m3_verdict"] == "l2r_not_candidate"
    # one pack clearing M1 is not both packs
    tf2 = dict(tf)
    tf2["l2r"] = {"middle_nll": 1.60}
    v = verdicts_m({"a": tf2, "b": tf},
                   {"a": greedy, "b": greedy},
                   {"a": join, "b": join})
    assert v["m3_verdict"] == "l2r_not_candidate"


def test_verdicts_n():
    def stop_tf(rate):
        return {f: {"after_mid_argmax_stop_rate": rate}
                for f in ("psm", "spm", "l2r")}

    def stop_greedy(rate):
        return {f: {"stop_by_32_rate": rate}
                for f in ("psm", "spm", "l2r")}

    v = verdicts_n({"a": stop_tf(0.8), "b": stop_tf(0.6)},
                   {"a": stop_greedy(0.9), "b": stop_greedy(0.7)})
    assert v["any_format_reliable"] is True
    assert v["per_format"]["psm"][
        "stop_id_reliable_both_packs"] is True
    json.dumps(v)
    # TF wants to stop but greedy never does by 32 -> unreliable
    v = verdicts_n({"a": stop_tf(0.8), "b": stop_tf(0.6)},
                   {"a": stop_greedy(0.0), "b": stop_greedy(0.0)})
    assert v["any_format_reliable"] is False
    # one pack below bar -> unreliable
    v = verdicts_n({"a": stop_tf(0.8), "b": stop_tf(0.4)},
                   {"a": stop_greedy(0.9), "b": stop_greedy(0.9)})
    assert v["any_format_reliable"] is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
