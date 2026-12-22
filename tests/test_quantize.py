import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from quantize_eval import quantize_matrix, quantize_params


def test_int8_roundtrip_close():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 32)) * 0.05
    for mode in ("tensor", "channel"):
        dq, _ = quantize_matrix(w, 8, mode, axis=1)
        assert np.abs(dq - w).max() < np.abs(w).max() / 100


def test_channel_beats_tensor_with_outlier_column():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((64, 32)) * 0.01
    w[:, 0] *= 100  # one hot output channel
    dt, _ = quantize_matrix(w, 4, "tensor", axis=1)
    dc, _ = quantize_matrix(w, 4, "channel", axis=1)
    # non-outlier columns: channel scales protect them, tensor doesn't
    assert ((dc[:, 1:] - w[:, 1:]) ** 2).mean() < \
        ((dt[:, 1:] - w[:, 1:]) ** 2).mean() / 10


def test_1bit_is_sign_times_meanabs():
    w = np.array([[1.0, -2.0], [3.0, -4.0]])
    dq, ns = quantize_matrix(w, 1, "channel", axis=1)
    assert np.allclose(np.abs(dq), [[2.0, 3.0], [2.0, 3.0]])
    assert (np.sign(dq) == np.sign(w)).all() and ns == 2


def test_payload_size_and_1d_kept():
    p = {"tok_emb": np.zeros((771, 224)), "lnf_g": np.ones(224),
         "l0.wqkv": np.zeros((224, 672)), "l0.bqkv": np.zeros(672)}
    out, payload = quantize_params(p, 4, "channel")
    assert np.allclose(out["lnf_g"], 1.0)
    n2d = 771 * 224 + 224 * 672
    assert payload < n2d // 2 + 4 * (224 + 672) + 4 * (771 + 672) + 1
