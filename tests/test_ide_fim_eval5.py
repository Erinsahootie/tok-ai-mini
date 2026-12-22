"""Round O: cap-cut + verdict bars (ide_fim_eval5.py).
Pure functions on stub rows -- no model forwards, no elf;
the eval itself is the receipt. Bars pre-registered in
ide_fim_eval5.py before any O numbers."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim_eval5 import CAPS, FMTS, cut, verdicts_o


def test_cut():
    assert cut([1, 2, 3, 4], 2) == [1, 2]
    assert cut([1, 2], 24) == [1, 2]      # early stop: full gen
    assert cut([], 8) == []
    g = list(range(24))
    assert cut(g, 16) == g[:16] and len(g) == 24  # no mutation


def _rows(sim16=0.30, sim_by_cap=None, join16=3.0,
          join_by_cap=None, gap_by_cap=None):
    sim_by_cap = sim_by_cap or {}
    join_by_cap = join_by_cap or {}
    gap_by_cap = gap_by_cap or {}
    packs = {}
    for pack in ("a", "b"):
        packs[pack] = {}
        for fmt in FMTS:
            packs[pack][fmt] = {}
            for cap in CAPS:
                packs[pack][fmt][str(cap)] = dict(
                    mean_edit_sim=sim_by_cap.get(cap, sim16),
                    join_tf_nll=join_by_cap.get(cap, join16),
                    mean_tokens=float(cap),
                    join_gap_closed_vs_oracle=gap_by_cap.get(
                        cap, -0.1))
    return packs


def test_cap16_stays_on_ties():
    v = verdicts_o(_rows())
    assert v["o3_verdict"] == "cap16_stays"
    assert v["o2_gap_closed_positive"] == []
    json.dumps(v)


def test_cap24_replaces_when_all_bars_clear():
    v = verdicts_o(_rows(sim_by_cap={24: 0.32},
                         join_by_cap={24: 3.01}))
    assert v["o3_verdict"] == "cap24_replaces_16"
    assert v["per_cap"]["24"]["clears_both_packs"] is True


def test_sim_win_with_join_cost_stays():
    # sim +0.02 but join NLL +0.05 > 0.02 allowance -> stays
    v = verdicts_o(_rows(sim_by_cap={24: 0.32},
                         join_by_cap={24: 3.05}))
    assert v["o3_verdict"] == "cap16_stays"


def test_one_fmt_drop_sinks_cap():
    rows = _rows(sim_by_cap={12: 0.32})
    rows["a"]["l2r"]["12"]["mean_edit_sim"] = 0.28  # -0.02 drop
    v = verdicts_o(rows)
    assert v["per_cap"]["12"]["per_pack"]["a"][
        "worst_fmt_sim_delta_vs_16"] == -0.02
    assert v["o3_verdict"] == "cap16_stays"


def test_smallest_winner_and_join_first_flag():
    # cap12 and cap24 both clear O1 -> smallest wins
    v = verdicts_o(_rows(sim_by_cap={12: 0.32, 24: 0.33}))
    assert v["o3_verdict"] == "cap12_replaces_16"
    # O2: cap8 gap-positive with sim cost 0.005 -> join-first
    # candidate flagged, but O1 not cleared so cap16 stays
    v = verdicts_o(_rows(sim_by_cap={8: 0.295},
                         gap_by_cap={8: 0.05}))
    assert v["o3_verdict"] == "cap16_stays"
    assert v["o2_join_first_candidates"] == [8]
    assert len(v["o2_gap_closed_positive"]) == 6  # 2 packs x 3 fmt
    # gap-positive but sim cost 0.02 -> not join-first
    v = verdicts_o(_rows(sim_by_cap={8: 0.28},
                         gap_by_cap={8: 0.05}))
    assert v["o2_join_first_candidates"] == []


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
