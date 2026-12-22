"""Round AB: elf_latency profiler code (no timing claimed here).

Stats/quiet-gate/verdict logic unit-tested with a fake runner;
dry-run must write nothing and time nothing; --run under load
must refuse without --force-load. A real quiet measurement is
a separate, load-gated run -- this test never produces one.
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
import elf_latency as el


def test_stats_and_p90():
    s = el.stats_ms([0.1] * 9 + [1.0])
    assert s["n"] == 10 and s["median_ms"] == 100.0
    assert s["p90_ms"] == 100.0 and s["min_ms"] == 100.0
    s = el.stats_ms([i / 1000 for i in range(1, 21)])
    assert s["median_ms"] == 10.5 and s["p90_ms"] == 18.0


def test_quiet_gate():
    assert el.is_quiet([0.5, 1.0, 1.0])
    assert el.is_quiet([1.0, 3.0, 3.0])
    assert not el.is_quiet([1.01, 0.5, 0.5])
    assert not el.is_quiet([None, None, None])


def test_cases_sizes():
    errors, rows = el.plan(el.PACKS[:1])
    assert not errors, errors
    toks = [c["prompt_tokens"] for c in rows[0]["cases"]]
    assert toks[0] < toks[1] < toks[2] == 240, toks


def test_measure_fake_runner_and_verdicts():
    configs = [("dump", ["x"]), ("fim16-full", ["y"]),
               ("fim1-full", ["z"]), ("ids16-full", ["a"]),
               ("ids1-full", ["b"])]
    times = {"x": 0.03, "y": 0.12, "z": 0.06, "a": 0.11, "b": 0.055}
    res = el.measure(configs, reps=5, warmup=2,
                     runner=lambda cmd: times[cmd[0]])
    assert all(s["n"] == 5 for s in res.values())
    assert res["fim16-full"]["median_ms"] == 120.0
    assert el.decode_ms_per_token(res, "fim") == 4.0
    v = el.verdicts({"tok": res}, quiet=True)
    assert v["tok"] == dict(L1="pass", L2="pass"), v
    v = el.verdicts({"tok": res}, quiet=False)
    assert v["tok"]["L1"] == "not_quiet_no_verdict"
    slow = dict(res, **{"fim16-full": el.stats_ms([0.4] * 5)})
    assert el.verdicts({"tok": slow}, quiet=True)["tok"]["L1"] == "fail"


def test_dry_run_writes_nothing():
    with tempfile.TemporaryDirectory() as td:
        receipt = os.path.join(td, "r.json")
        assert el.main(["--receipt", receipt]) == 0
        assert not os.path.exists(receipt)


def test_run_refuses_under_load():
    orig = el.loadavg
    el.loadavg = lambda: [3.5, 3.0, 3.0]
    try:
        with tempfile.TemporaryDirectory() as td:
            receipt = os.path.join(td, "r.json")
            assert el.main(["--run", "--receipt", receipt]) == 2
            assert not os.path.exists(receipt)
    finally:
        el.loadavg = orig


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name, flush=True)
    print("ALL PASS")
