"""Round W: step0_rust plan refusals + prereg-bar extract/compare.
No eval run here (that is Erin's --run on the 12k pack)."""
import binascii, json, os, struct, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from step0_rust import (RUST, build_plan, compare,
                        extract_baselines, main)

SANDBOX_PACK = os.path.join(RUST, "weights_rust_phase1.int8.bin")


def _parts(spm_gain=0.05, spm_sim=0.30, spm_tf=3.10,
           join_gap=0.10, stop=0.6, held=1.60):
    def tf_row(nll):
        return dict(middle_nll=nll, argmax_acc=0.3, n_tokens=1920)
    k_tf = {}
    for fmt in ("psm", "spm"):
        real = 3.20 if fmt == "spm" else 3.25
        gain = spm_gain if fmt == "spm" else 0.01
        k_tf[fmt] = dict(real=tf_row(real),
                         empty=tf_row(real + gain),
                         shuffled=tf_row(real + gain),
                         wrong=tf_row(real + gain))
    k_tf["l2r"] = dict(empty=tf_row(3.10))
    sim = lambda s: dict(mean_edit_sim=s)
    return dict(
        k_tf=k_tf,
        k_greedy=dict(spm=dict(real=sim(spm_sim),
                               wrong=sim(spm_sim - 0.02))),
        m_tf=dict(psm=tf_row(3.25), spm=tf_row(spm_tf),
                  l2r=tf_row(3.10)),
        m_greedy=dict(psm=sim(0.25), spm=sim(spm_sim),
                      l2r=sim(0.30)),
        join={f: dict(join_gap_closed_vs_oracle=join_gap)
              for f in ("psm", "spm", "l2r")},
        stop_tf={f: dict(after_mid_argmax_stop_rate=stop)
                 for f in ("psm", "spm", "l2r")},
        stop_greedy={f: dict(stop_by_32_rate=stop)
                     for f in ("psm", "spm", "l2r")},
        bpc=dict(held_mean_bpc=held,
                 rustv_probe=dict(bits_per_char=1.65)))


def _receipt(parts, sha="a" * 64):
    return dict(baselines=extract_baselines(parts),
                pack=dict(sha256=sha))


def test_extract_baselines_shape():
    b = extract_baselines(_parts())
    assert b["spm_suffix_gain_vs_empty"] == 0.05
    assert b["k3_spm_sim_drop_real_to_wrong"] == 0.02
    assert b["l2r_tf_nll"] == 3.10 and b["held_mean_bpc"] == 1.60
    assert b["rustv_probe_bpc"] == 1.65


def test_compare_bars_and_verdicts():
    base = _receipt(_parts(spm_gain=0.0, spm_sim=0.25,
                           spm_tf=3.23, join_gap=-0.09, stop=0.0,
                           held=1.6257))
    good = _receipt(_parts(), sha="b" * 64)
    out = compare(base, good)
    assert out["verdict"] == "suffix_use_taught", out
    assert all(out["bars"].values()) and not out["same_pack_sha256"]
    # completion holds, suffix/join do not -> completion_only
    mid = _receipt(_parts(spm_gain=0.0, join_gap=-0.01,
                          stop=0.0), sha="c" * 64)
    out = compare(base, mid)
    assert out["verdict"] == "completion_only", out
    assert out["bars"]["2_completion"]
    assert not out["bars"]["1_suffix_use"]
    assert not out["bars"]["4_stop"]  # cap16 stays
    # completion fails -> no_gain even if suffix taught
    bad = _receipt(_parts(spm_sim=0.20, spm_tf=3.30), sha="d" * 64)
    assert compare(base, bad)["verdict"] == "no_gain"
    # guard breach is reported, verdict formula unchanged
    hot = _receipt(_parts(held=1.70), sha="e" * 64)
    out = compare(base, hot)
    assert not out["bars"]["5_guards"]
    # same pack flagged
    assert compare(base, base)["same_pack_sha256"]


def test_plan_ok_on_sandbox_pack_writes_nothing():
    if not os.path.isfile(SANDBOX_PACK):
        return
    with tempfile.TemporaryDirectory() as td:
        receipt = os.path.join(td, "step0_sandbox600_receipt.json")
        plan = build_plan(SANDBOX_PACK, receipt, "sandbox600")
        assert plan["ok"], plan["errors"]
        assert plan["cases"]["n"] == 80
        assert plan["merges_match_tokenizer"]
        assert plan["pack_inspect"]["params"] == 1024000
        assert not os.path.exists(receipt)
        assert main(["--pack", SANDBOX_PACK, "--label",
                     "sandbox600", "--receipt", receipt]) == 0
        assert not os.path.exists(receipt)  # dry-run default


def test_plan_refusals():
    with tempfile.TemporaryDirectory() as td:
        receipt = os.path.join(td, "r.json")
        # missing pack / bad label
        plan = build_plan(os.path.join(td, "nope.bin"), receipt,
                          "aio12k")
        assert not plan["ok"]
        if os.path.isfile(SANDBOX_PACK):
            assert not build_plan(SANDBOX_PACK, receipt,
                                  "Bad Label!")["ok"]
            # receipt exists / receipt == pack
            open(receipt, "w").write("{}")
            assert not build_plan(SANDBOX_PACK, receipt,
                                  "aio12k")["ok"]
            assert not build_plan(SANDBOX_PACK, SANDBOX_PACK,
                                  "aio12k")["ok"]
            # corrupt copy: CRC flip
            raw = bytearray(open(SANDBOX_PACK, "rb").read())
            raw[-10] ^= 0xFF
            bad = os.path.join(td, "bad.int8.bin")
            open(bad, "wb").write(bytes(raw))
            plan = build_plan(bad, os.path.join(td, "r2.json"),
                              "aio12k")
            assert not plan["ok"]
            assert any("CRC32" in e for e in plan["errors"])
            # merges mismatch with CRC repaired: swap two merges
            raw = bytearray(open(SANDBOX_PACK, "rb").read())
            m0, m1 = bytes(raw[40:48]), bytes(raw[48:56])
            raw[40:48], raw[48:56] = m1, m0
            raw[-4:] = struct.pack(
                "<I", binascii.crc32(bytes(raw[:-4])) & 0xFFFFFFFF)
            alien = os.path.join(td, "alien.int8.bin")
            open(alien, "wb").write(bytes(raw))
            plan = build_plan(alien, os.path.join(td, "r3.json"),
                              "aio12k")
            assert not plan["ok"], plan
            assert any("merges !=" in e for e in plan["errors"])
            # fp32 pack refused with packing instruction
            fp = os.path.join(RUST, "weights_rust_phase1.bin")
            if os.path.isfile(fp):
                plan = build_plan(fp, os.path.join(td, "r4.json"),
                                  "aio12k")
                assert not plan["ok"]
                assert any("TOKGPTQ2" in e for e in plan["errors"])


def test_compare_cli(tmp=None):
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "base.json")
        cand = os.path.join(td, "cand.json")
        json.dump(_receipt(_parts(spm_gain=0.0, join_gap=-0.09)),
                  open(base, "w"))
        json.dump(_receipt(_parts(), sha="b" * 64), open(cand, "w"))
        assert main(["--compare", base, cand]) == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
