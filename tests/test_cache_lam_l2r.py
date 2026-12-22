import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cache_lam_l2r import LAMS, pick_lam, split_of, verdict

def rows(nll, top1):
    return {str(l): dict(nll_per_token=n, top1=t, n=100)
            for l, n, t in zip(LAMS, nll, top1)}

def test_split_deterministic_and_mixed():
    assert split_of("fn main() {}") == split_of("fn main() {}")
    assert {split_of(f"prog {i}") for i in range(50)} == {"tune", "confirm"}

def test_pick_lam_argmin():
    r = rows([2, 1.9, 1.8, 1.7, 1.75, 1.8, 1.9, 2, 2.1], [0.4]*9)
    assert pick_lam(r) == 0.06

def test_verdict_ready_and_failures():
    ok = rows([1.79, 1.74, 1.72, 1.71, 1.71, 1.71, 1.72, 1.74, 1.78],
              [0.40, 0.41, 0.41, 0.41, 0.41, 0.41, 0.41, 0.40, 0.40])
    v = verdict(0.08, ok)
    assert v["verdict"] == "cache_lam_ready" and v["q1"] and v["q2"] and v["q3"]
    weak = rows([1.79] + [1.78]*8, [0.40]*9)
    assert verdict(0.08, weak)["verdict"] == "cache_lam_not_ready"
    edge = rows([1.79] + [1.70]*8, [0.40]*9)
    assert verdict(0.20, edge)["q3"] is False
    drop = rows([1.79] + [1.70]*8, [0.40] + [0.38]*8)
    assert verdict(0.08, drop)["q2"] is False

if __name__ == "__main__":
    test_split_deterministic_and_mixed(); test_pick_lam_argmin()
    test_verdict_ready_and_failures(); print("3/3")
