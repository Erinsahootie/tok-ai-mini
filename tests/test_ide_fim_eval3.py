"""Rounds K+L: suffix-ablation variants + verdict bars
(ide_fim_eval3.py). Pure functions on stub cases/receipts --
no model forwards, no elf; the eval itself is the receipt.
Written 2026-12-22; first run that day on Erin's go-ahead:
6/6 after fixing one stub that contradicted the pre-registered
K2 bar (see test_verdicts_k_prefix_continuation).
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim import MID, PRE, SUF
from ide_fim_eval3 import (prompt_ids, suffix_variant, verdicts_k,
                           verdicts_l)


def _cases(n=50):
    return [dict(prefix=[1, 2, i], middle=[3, 4],
                 suffix=list(range(10 + i, 50 + i)))
            for i in range(n)]


def test_suffix_variants():
    cases = _cases()
    real = suffix_variant(cases, 0, "real")
    assert real == cases[0]["suffix"]
    assert suffix_variant(cases, 0, "empty") == []
    shuf = suffix_variant(cases, 0, "shuffled")
    assert sorted(shuf) == sorted(real) and shuf != real
    # deterministic: same case, same shuffle, every call
    assert suffix_variant(cases, 0, "shuffled") == shuf
    wrong = suffix_variant(cases, 0, "wrong")
    assert wrong == cases[37]["suffix"][:len(real)]
    assert wrong != real
    # donor shorter than real: stays shorter, never padded
    short = _cases()
    short[37]["suffix"] = [99, 98]
    assert suffix_variant(short, 0, "wrong") == [99, 98]


def test_prompt_ids():
    assert prompt_ids("psm", [1], [2]) == [PRE, 1, SUF, 2, MID]
    assert prompt_ids("spm", [1], [2]) == [SUF, 2, PRE, 1, MID]
    assert prompt_ids("psm", [1], []) == [PRE, 1, SUF, MID]
    assert prompt_ids("spm", [1], []) == [SUF, PRE, 1, MID]
    assert prompt_ids("l2r", [1], [2]) == [1]


def _tf_stub(psm, spm):
    def rows(d):
        return {k: {"middle_nll": v, "argmax_acc": 0.5,
                    "n_tokens": 100} for k, v in d.items()}
    return {"psm": rows(psm), "spm": rows(spm),
            "l2r": rows({"empty": 9.9})}


def test_verdicts_k_suffix_use_real():
    # SPM real beats empty/shuffled/wrong by >=0.02 and its
    # suffix gain matches PSM's, both packs -> real suffix use
    pack = _tf_stub(
        {"real": 2.0, "empty": 2.2, "shuffled": 2.15,
         "wrong": 2.18},
        {"real": 1.8, "empty": 2.0, "shuffled": 1.95,
         "wrong": 1.98})
    v = verdicts_k({"a": pack, "b": pack}, {})
    assert v["k2_verdict"] == "spm_suffix_use_real"
    assert v["k1_spm_suffix_using_both_packs"] is True
    json.dumps(v)


def test_verdicts_k_prefix_continuation():
    # SPM advantage fully retained with empty suffix and SPM
    # barely uses the suffix (gain 0.01 vs PSM 0.20)
    pack = _tf_stub(
        {"real": 2.0, "empty": 2.2, "shuffled": 2.15,
         "wrong": 2.18},
        {"real": 1.8, "empty": 1.81, "shuffled": 1.805,
         "wrong": 1.808})
    v = verdicts_k({"a": pack, "b": pack}, {})
    assert v["k2_verdict"] == "spm_prefix_continuation"
    assert v["per_pack"]["a"]["retention_empty"] > 0.5
    # Per the pre-registered K2 bar, prefix-continuation only
    # needs retention >=0.5 on both packs AND (K1 fail OR gain
    # short) on >=1 pack -- so prefix pack + real pack is still
    # prefix_continuation (retention 1.95/1.0), not mixed.
    # (Original stub expected mixed; fixed 2026-12-22 on first
    # run, bar unchanged.)
    real_pack = _tf_stub(
        {"real": 2.0, "empty": 2.2, "shuffled": 2.15,
         "wrong": 2.18},
        {"real": 1.8, "empty": 2.0, "shuffled": 1.95,
         "wrong": 1.98})
    v = verdicts_k({"a": pack, "b": real_pack}, {})
    assert v["k2_verdict"] == "spm_prefix_continuation"
    # Genuine mixed: SPM fails K1 (shuffled/wrong gain 0.01)
    # but retention is only 0.25, so neither headline fires.
    mixed_pack = _tf_stub(
        {"real": 2.0, "empty": 2.2, "shuffled": 2.15,
         "wrong": 2.18},
        {"real": 1.8, "empty": 2.15, "shuffled": 1.81,
         "wrong": 1.81})
    v = verdicts_k({"a": mixed_pack, "b": real_pack}, {})
    assert v["k2_verdict"] == "mixed_inconclusive"


def test_verdicts_k_greedy_bar():
    pack = _tf_stub(
        {"real": 2.0, "empty": 2.2, "shuffled": 2.15,
         "wrong": 2.18},
        {"real": 1.8, "empty": 2.0, "shuffled": 1.95,
         "wrong": 1.98})
    greedy = {p: {"psm": {"real": {"mean_edit_sim": 0.30}},
                  "spm": {"real": {"mean_edit_sim": 0.37},
                          "wrong": {"mean_edit_sim": 0.34}}}
              for p in ("a", "b")}
    v = verdicts_k({"a": pack, "b": pack}, greedy)
    assert v["k3_greedy"]["clears_bar"] is True
    greedy["b"]["spm"]["wrong"]["mean_edit_sim"] = 0.365
    v = verdicts_k({"a": pack, "b": pack}, greedy)
    assert v["k3_greedy"]["clears_bar"] is False


def _lat_stub(median, p90, load):
    row = lambda m, p: {"n": 48, "median_ms": m, "p90_ms": p,
                        "mean_ms": m, "min_ms": m, "max_ms": p}
    return {"elf_cap16_psm": row(median, p90),
            "elf_cap16_spm": row(median, p90),
            "python_load_int8": row(load, load)}


def test_verdicts_l():
    v = verdicts_l({"a": _lat_stub(40, 60, 20),
                    "b": _lat_stub(45, 70, 30)})
    assert v["l1_debounce_viable"] is True
    assert v["l1_per_keystroke"] is True
    assert v["l2_load_negligible"] is True
    v = verdicts_l({"a": _lat_stub(120, 300, 20),
                    "b": _lat_stub(45, 70, 500)})
    assert v["l1_debounce_viable"] is False   # p90 over 250
    assert v["l1_per_keystroke"] is False
    assert v["l2_load_negligible"] is False
    json.dumps(v)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
