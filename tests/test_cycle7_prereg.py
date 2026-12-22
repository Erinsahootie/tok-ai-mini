"""Round P: cycle7 pre-registration arithmetic + mixed batch.
No training run. Prereg numbers must be internally consistent
(positions, loss mass, row mix, time basis) and the batch code
the prereg names must produce exactly that mix."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle6 import DOC_SEP, PRE, SUF
from cycle7_prep import load_bpe6, make_batch7

PR = json.load(open("cycle7_prereg.json"))


def test_prereg_status_and_arms_arithmetic():
    assert PR["status"] == "pre_registered_not_run"
    assert PR["aio_time_basis"]["aio_untouched_round_p"] is True
    for arm in PR["arms"]:
        assert arm["positions"] == (arm["steps"] * arm["batch"]
                                    * arm["seq"])
        assert abs(arm["vs_cycle6_positions"]
                   - arm["positions"] / 614400) < 1e-9
        # naive AIO minutes: 0.58 s/step at seq128, seq256 ~2x
        naive = arm["steps"] * 0.58 * (arm["seq"] / 128) / 60
        assert abs(arm["aio_minutes_naive"] - naive) < 0.05
        lo, hi = arm["aio_minutes_range"]
        assert lo <= naive * 1.05 and hi >= naive * 1.4


def test_prereg_mix_and_loss_mass():
    r = PR["recipe"]
    mix = r["row_mix_batch8"]
    assert sum(mix.values()) == r["batch"] == 8
    n_fim = mix["spm_fim"] + mix["psm_fim"]
    assert abs(n_fim / 8 - r["fim_frac"]) < 1e-9
    assert abs(mix["spm_fim"] / n_fim
               - r["spm_share_of_fim"]) < 0.04  # 5/6 vs 0.8 target
    lm = r["loss_mass"]
    assert lm["fim_weighted_positions_per_batch"] == int(
        n_fim * lm["assumed_middle_plus_docsep"] * 2.0)
    assert lm["l2r_weighted_positions_per_batch"] == (
        mix["l2r"] * r["seq"])
    share = (lm["fim_weighted_positions_per_batch"]
             / (lm["fim_weighted_positions_per_batch"]
                + lm["l2r_weighted_positions_per_batch"]))
    assert abs(share - lm["fim_share"]) < 0.001
    assert 0.35 < share < 0.45


def test_prereg_bars_match_k_m_n_baselines():
    base = PR["baseline_packs"]["tok_cycle6"]
    # completion bar anchors are cycle6 L2R numbers from M/K
    assert base["greedy_sim_cap16"]["l2r"] == 0.4585
    assert base["tf_middle_nll"]["l2r"] == 1.6049
    assert all(v < 0 for v in
               base["join_gap_closed_cap16"].values())
    bars = PR["success_bars"]
    assert bars["primary_suffix_use_K"]["both_required"] is True
    assert ">=0.02" in bars["primary_suffix_use_K"]["k1_tf"]
    assert ">=0.01" in bars["primary_suffix_use_K"]["k3_greedy"]
    assert set(bars["verdict_labels"]) == {
        "suffix_use_taught", "completion_only", "no_gain"}


def test_mixed_batch_exact_mix_and_weights():
    tokens = load_bpe6().tokens
    pool = np.tile(np.arange(100, 700, dtype=np.int64), 40)
    idx, tgt, w, tiers = make_batch7(
        pool, np.random.default_rng(5), 8, 256, tokens,
        fmt="mixed", fim_frac=0.75, spm_share_of_fim=0.8,
        middle_weight=2.0)
    assert idx.shape == tgt.shape == w.shape == (8, 256)
    # L2R2 / SPM5 / PSM1 by first special
    assert (idx[:2] < 768).all() and (w[:2] == 1).all()
    assert (idx[2:7, 0] == SUF).all()
    assert (idx[7, 0] == PRE)
    assert (tgt[2:, -1] == DOC_SEP).all()
    # FIM weights: 0 or exactly middle_weight, middle 12-43 + docsep
    fim_w = w[2:]
    assert set(np.unique(fim_w)) <= {0.0, 2.0}
    assert ((fim_w.sum(axis=1) >= 26)
            & (fim_w.sum(axis=1) <= 88)).all()
    assert sum(tiers.values()) == 6
    # defaults unchanged: prior spm batch weights are 0/1
    _, _, w0, _ = make_batch7(pool, np.random.default_rng(5),
                              8, 128, tokens)
    assert set(np.unique(w0)) <= {0.0, 1.0}
    try:
        make_batch7(pool, np.random.default_rng(5), 8, 128,
                    tokens, fmt="bogus")
        raise AssertionError("bogus fmt accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
