"""Optimization rounds for medium (1,024,000 exact), Tok-only.

Cycle: train -> eval -> optimize arch/hyperparams/data/inference ->
retrain, log keep/revert per round with seed-replay receipts
(seed, config, data-pool hash, command, metrics, decision).
All arch variants keep params exactly 1,024,000 (mlp-tuned).
Primary metric: mean(Tok synthetic bpc, Dr Useful bpc); expansion
bpc + compile rate secondary.  Rounds are shorter than the 300-step
baseline run; comparisons are round-vs-round at equal steps, and
the winner gets a full retrain.
"""
import argparse, hashlib, json, os, time

import numpy as np

from bpe import BPE, sanitize
from ladder_train import evaluate, load_expansion, train_phase
from model2 import export2, init_params
from stream_train import atomic_json
from train3 import load_synthetic
from train4 import load_gemini
from train5 import load_dr

TARGET = 1024000
ROUNDS = {
    # name: dict(cfg overrides, lr, mix syn/dr/exp/gem, batch, seq)
    "r0_base": dict(d=168, layers=4, heads=4, ctx=256, mlp=260,
                    lr=2e-3, mix=(3, 3, 3, 1), batch=4, seq=128),
    "r1_lr3": dict(d=168, layers=4, heads=4, ctx=256, mlp=260,
                   lr=3e-3, mix=(3, 3, 3, 1), batch=4, seq=128),
    "r2_mix": dict(d=168, layers=4, heads=4, ctx=256, mlp=260,
                   lr=2e-3, mix=(5, 5, 1, 0), batch=4, seq=128),
    "r3_wide": dict(d=204, layers=2, heads=6, ctx=256, mlp=520,
                    lr=2e-3, mix=(3, 3, 3, 1), batch=4, seq=128),
    "r4_deep": dict(d=80, layers=16, heads=4, ctx=128, mlp=198,
                    lr=2e-3, mix=(3, 3, 3, 1), batch=4, seq=128),
}


def cfg_of(spec):
    return dict(vocab=512, d=spec["d"], layers=spec["layers"],
                heads=spec["heads"], ctx=spec["ctx"], mlp=spec["mlp"],
                rope=0, tied=0, act="relu", rms=0)


def pool_and_held(bpe, mix):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = [enc(syn_tok + syn_inst), enc(dr_tok + dr_inst),
             enc(exp_train), enc(gem_train)]
    pool = np.concatenate([p for p, w in zip(parts, mix)
                           for _ in range(w)] or parts[:1])
    held = {}
    for label, text in (("tok_synthetic", syn_held), ("dr_useful", dr_held),
                        ("gemini", gem_held), ("expansion", exp_held)):
        held[label] = (enc(text), len(sanitize(text)))
    pool_hash = hashlib.sha256(pool.tobytes()).hexdigest()[:16]
    return pool, held, pool_hash


def run_round(name, steps):
    spec = ROUNDS[name]
    cfg = cfg_of(spec)
    bpe = BPE.load("bpe512.json")
    rng = np.random.default_rng(20261219)
    p = {k: x.astype(np.float32) for k, x in init_params(cfg, rng).items()}
    params = sum(x.size for x in p.values())
    assert params == TARGET, (name, params)
    pool, held, pool_hash = pool_and_held(bpe, spec["mix"])
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    t0 = time.time()
    losses, secs = train_phase(p, m, v, cfg, pool, steps, 0, steps,
                               spec["lr"], spec["batch"], spec["seq"],
                               rng, f"medium/{name}")
    ev = evaluate(p, cfg, bpe, held, f"medium/{name}")
    primary = round((ev["tok_synthetic_bpc"] + ev["dr_useful_bpc"]) / 2, 4)
    weights = f"weights_medium_{name}.bin"
    export2({k: x.astype(np.float64) for k, x in p.items()}, cfg, bpe, weights)
    receipt = dict(round=name, seed=20261219, params=params, cfg=cfg,
                   lr=spec["lr"], mix=spec["mix"], batch=spec["batch"],
                   seq=spec["seq"], steps=steps, pool_tokens=len(pool),
                   pool_hash=pool_hash,
                   command=f"python3 optimize_medium.py --round {name} --steps {steps}",
                   loss_first10=round(float(np.mean(losses[:10])), 4),
                   loss_last10=round(float(np.mean(losses[-10:])), 4),
                   train_seconds=round(secs, 1), primary_bpc=primary,
                   eval=ev, weights=weights,
                   at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log = []
    if os.path.exists("optimize_rounds.json"):
        log = json.load(open("optimize_rounds.json"))
    log = [r for r in log if r["round"] != name] + [receipt]
    # keep/revert vs r0 at equal steps (or best previous)
    base = next((r for r in log if r["round"] == "r0_base"), None)
    for r in log:
        if base and r["steps"] == base["steps"]:
            r["decision"] = ("keep" if r["primary_bpc"] <= base["primary_bpc"]
                             else "revert")
        else:
            r["decision"] = "pending-equal-steps"
    atomic_json("optimize_rounds.json", log)
    lines = ["# Medium optimization rounds (1,024,000 exact, Tok-only)",
             "",
             "Primary = mean(Tok synthetic, Dr Useful) held-out bpc. "
             "Seed 20261219 all rounds; receipts in optimize_rounds.json.",
             "",
             "| round | change | steps | primary | tok | dr | exp | compile | decision |",
             "|---|---|---|---|---|---|---|---|---|"]
    desc = {"r0_base": "baseline d168 L4 lr2e-3 mix3/3/3/1",
            "r1_lr3": "lr 3e-3", "r2_mix": "mix syn5/dr5/exp1/gem0",
            "r3_wide": "arch d204 L2 mlp520", "r4_deep": "arch d80 L16 mlp198"}
    for r in log:
        ev = r["eval"]
        lines.append(f"| {r['round']} | {desc.get(r['round'],'')} | {r['steps']} "
                     f"| {r['primary_bpc']} | {ev['tok_synthetic_bpc']} "
                     f"| {ev['dr_useful_bpc']} | {ev['expansion_bpc']} "
                     f"| {ev.get('compile_rate')} | {r['decision']} |")
    open("OPTIMIZE_LOG.md", "w").write("\n".join(lines) + "\n")
    print(json.dumps(receipt, indent=1)[:1200])
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=list(ROUNDS), required=True)
    ap.add_argument("--steps", type=int, default=160)
    args = ap.parse_args()
    run_round(args.round, args.steps)


if __name__ == "__main__":
    main()
