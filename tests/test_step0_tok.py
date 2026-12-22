"""Round Z: step0_tok plan refusals + prereg-bar extract/compare.
No eval run here (that is Erin's --run on cycle6 / a cycle-7 arm)."""
import binascii, json, os, struct, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from step0_tok import ROOT, build_plan, compare, \
    extract_baselines, main

CYCLE6_PACK = os.path.join(ROOT, "weights_medium_cycle6.int8.bin")
RUST_PACK = os.path.normpath(os.path.join(
    ROOT, "..", "rust-ai-mini", "weights_rust_phase1.int8.bin"))


def _parts(spm_gain=0.05, spm_sim=0.47, spm_tf=1.60,
           join_gap=0.10, stop=0.6, stripped=1.22):
    def tf_row(nll):
        return dict(middle_nll=nll, argmax_acc=0.6, n_tokens=1443)
    k_tf = {}
    for fmt in ("psm", "spm"):
        real = 1.77 if fmt == "spm" else 2.01
        gain = spm_gain if fmt == "spm" else -0.19
        k_tf[fmt] = dict(real=tf_row(real),
                         empty=tf_row(real + gain),
                         shuffled=tf_row(real + gain),
                         wrong=tf_row(real + gain))
    k_tf["l2r"] = dict(empty=tf_row(1.6049))
    sim = lambda s: dict(mean_edit_sim=s)
    return dict(
        k_tf=k_tf,
        k_greedy=dict(spm=dict(real=sim(spm_sim),
                               wrong=sim(spm_sim - 0.02))),
        m_tf=dict(psm=tf_row(2.0097), spm=tf_row(spm_tf),
                  l2r=tf_row(1.6049)),
        m_greedy=dict(psm=sim(0.3062), spm=sim(spm_sim),
                      l2r=sim(0.4585)),
        join={f: dict(join_gap_closed_vs_oracle=join_gap)
              for f in ("psm", "spm", "l2r")},
        stop_tf={f: dict(after_mid_argmax_stop_rate=stop)
                 for f in ("psm", "spm", "l2r")},
        stop_greedy={f: dict(stop_by_32_rate=stop)
                     for f in ("psm", "spm", "l2r")},
        bpc=dict(
            stripped=dict(mean_all10=stripped, author_mean=1.35,
                          primary=1.14),
            original=dict(mean_all10=stripped + 0.36,
                          author_mean=1.77, primary=1.34)))


def _receipt(parts, sha="a" * 64):
    return dict(baselines=extract_baselines(parts),
                pack=dict(sha256=sha))


def test_extract_baselines_shape_and_bar5_pin():
    b = extract_baselines(_parts())
    assert b["spm_suffix_gain_vs_empty"] == 0.05
    assert b["k3_spm_sim_drop_real_to_wrong"] == 0.02
    assert b["l2r_tf_nll"] == 1.6049
    assert b["l2r_sim_cap16"] == 0.4585
    # bar-5 pin is stripped, original kept descriptive
    assert b["held_stripped_mean_all10_bpc"] == 1.22
    assert b["held_original_mean_all10_bpc"] == 1.58


def test_compare_bars_and_verdicts():
    base = _receipt(_parts(spm_gain=0.0, spm_sim=0.3692,
                           spm_tf=1.771, join_gap=-0.109,
                           stop=0.0, stripped=1.2237))
    good = _receipt(_parts(), sha="b" * 64)
    out = compare(base, good)
    assert out["verdict"] == "suffix_use_taught", out
    assert all(out["bars"].values()) and not out["same_pack_sha256"]
    assert "held_original_mean_all10_bpc" in \
        out["descriptive_deltas"]
    mid = _receipt(_parts(spm_gain=0.0, join_gap=-0.01,
                          stop=0.0), sha="c" * 64)
    out = compare(base, mid)
    assert out["verdict"] == "completion_only", out
    assert out["bars"]["2_completion"]
    assert not out["bars"]["1_suffix_use"]
    assert not out["bars"]["4_stop"]  # cap16 stays
    bad = _receipt(_parts(spm_sim=0.40, spm_tf=1.70), sha="d" * 64)
    assert compare(base, bad)["verdict"] == "no_gain"
    # stripped-bpc guard breach fails bar 5, verdict formula same;
    # original-only breach does NOT (descriptive, pinned choice)
    hot = _receipt(_parts(stripped=1.30), sha="e" * 64)
    assert not compare(base, hot)["bars"]["5_guards"]
    orig_hot = _parts()
    orig_hot["bpc"]["original"]["mean_all10"] = 9.99
    out = compare(base, _receipt(orig_hot, sha="f" * 64))
    assert out["bars"]["5_guards"], out
    assert out["descriptive_deltas"][
        "held_original_mean_all10_bpc"] > 8
    assert compare(base, base)["same_pack_sha256"]


def test_plan_ok_on_cycle6_pack_writes_nothing():
    if not os.path.isfile(CYCLE6_PACK):
        return
    with tempfile.TemporaryDirectory() as td:
        receipt = os.path.join(td, "step0_cycle6_receipt.json")
        plan = build_plan(CYCLE6_PACK, receipt, "cycle6")
        assert plan["ok"], plan["errors"]
        assert plan["cases"]["n"] == 75
        assert plan["merges_match_tokenizer"]
        assert plan["pack_inspect"]["params"] == 1024000
        assert plan["pack_inspect"]["merges"] == 671
        assert not os.path.exists(receipt)
        assert main(["--pack", CYCLE6_PACK, "--label", "cycle6",
                     "--receipt", receipt]) == 0
        assert not os.path.exists(receipt)  # dry-run default


def test_plan_refusals():
    with tempfile.TemporaryDirectory() as td:
        receipt = os.path.join(td, "r.json")
        assert not build_plan(os.path.join(td, "nope.bin"),
                              receipt, "cycle7b")["ok"]
        if os.path.isfile(CYCLE6_PACK):
            assert not build_plan(CYCLE6_PACK, receipt,
                                  "Bad Label!")["ok"]
            open(receipt, "w").write("{}")
            assert not build_plan(CYCLE6_PACK, receipt,
                                  "cycle7b")["ok"]
            assert not build_plan(CYCLE6_PACK, CYCLE6_PACK,
                                  "cycle7b")["ok"]
            raw = bytearray(open(CYCLE6_PACK, "rb").read())
            raw[-10] ^= 0xFF
            bad = os.path.join(td, "bad.int8.bin")
            open(bad, "wb").write(bytes(raw))
            plan = build_plan(bad, os.path.join(td, "r2.json"),
                              "cycle7b")
            assert not plan["ok"]
            assert any("CRC32" in e for e in plan["errors"])
            # merges mismatch with CRC repaired
            raw = bytearray(open(CYCLE6_PACK, "rb").read())
            m0, m1 = bytes(raw[40:48]), bytes(raw[48:56])
            raw[40:48], raw[48:56] = m1, m0
            raw[-4:] = struct.pack(
                "<I", binascii.crc32(bytes(raw[:-4])) & 0xFFFFFFFF)
            alien = os.path.join(td, "alien.int8.bin")
            open(alien, "wb").write(bytes(raw))
            plan = build_plan(alien, os.path.join(td, "r3.json"),
                              "cycle7b")
            assert not plan["ok"], plan
            assert any("merges !=" in e for e in plan["errors"])
            # fp32 pack refused with packing instruction
            fp = os.path.join(ROOT, "weights_medium_cycle6.bin")
            if os.path.isfile(fp):
                plan = build_plan(fp, os.path.join(td, "r4.json"),
                                  "cycle7b")
                assert not plan["ok"]
                assert any("TOKGPTQ2" in e for e in plan["errors"])
        # the rust pack must never pass as a Tok pack (same cfg/
        # params, different tokenizer) -- merges guard catches it
        if os.path.isfile(RUST_PACK):
            plan = build_plan(RUST_PACK,
                              os.path.join(td, "r5.json"), "cycle7b")
            assert not plan["ok"], plan
            assert any("merges !=" in e for e in plan["errors"])


def test_compare_cli():
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "base.json")
        cand = os.path.join(td, "cand.json")
        json.dump(_receipt(_parts(spm_gain=0.0, join_gap=-0.109)),
                  open(base, "w"))
        json.dump(_receipt(_parts(), sha="b" * 64), open(cand, "w"))
        assert main(["--compare", base, cand]) == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
