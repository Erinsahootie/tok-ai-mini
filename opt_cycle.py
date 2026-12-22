"""Optimization cycle for tok-ai-mini: train -> eval -> keep/revert.

Round 1 tricks (see OPTIMIZATION.md for research + ranking):
  * Muon (orthogonalized momentum, Newton-Schulz) on hidden 2D matrices
  * AdamW (beta2=0.95, decoupled weight decay on matrices) elsewhere
  * WSD schedule: warmup -> stable -> decay last 20% (fork-friendly,
    unlike cosine which is welded to total steps)
  * EMA shadow weights (decay 0.999/step-scaled), evaluated alongside
Baseline arm = current ladder recipe (Adam beta2=0.999, no WD, cosine).
Same seed, same data order, same steps: only the optimizer differs.

Usage:
  python3 opt_cycle.py --preset micro --steps 150
  python3 opt_cycle.py --preset medium --steps 300   # after ladder run
Writes opt_cycle_<preset>.json with keep/revert verdict.
"""
import argparse, json, math, os, re, time

import numpy as np

from bpe import BPE
from ladder_train import BATCH, LR, SEQ, cfg_of, tok_data
from model2 import backward, forward, init_params
from stream_train import atomic_json
from train3 import eval_bpc_tokens

HIDDEN = ("wqkv", "wo", "w1", "w2", "wgate", "wup")


def is_hidden(k):
    return bool(re.match(r"l\d+\.", k)) and k.split(".", 1)[1] in HIDDEN


def newton_schulz(g, steps=5):
    """Orthogonalize g (Muon). Coefficients from Keller Jordan's Muon.

    float32 (was float64): NS was ~39% of step time in fp64;
    fp32 max-abs diff vs fp64 measured 3.7e-05 on real grads,
    far below update noise. Muon reference runs bf16/fp32.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(np.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (np.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        xx = x @ x.T
        x = a * x + (b * xx + c * (xx @ xx)) @ x
    return (x.T if transposed else x).astype(np.float32)


def wsd_lr(step, total, base, warm=10, decay_frac=0.2):
    if step <= warm:
        return base * step / warm
    decay_start = total * (1 - decay_frac)
    if step <= decay_start:
        return base
    frac = (step - decay_start) / max(1.0, total - decay_start)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def cosine_lr(step, total, base, warm=10):
    if step <= warm:
        return base * step / warm
    frac = min(1.0, step / total)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def train_arm(arm, preset, steps, pool, seed=20261219):
    cfg = cfg_of(preset)
    rng = np.random.default_rng(seed)
    p = {k: x.astype(np.float32) for k, x in init_params(cfg, rng).items()}
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    ema = {k: x.copy() for k, x in p.items()}
    ema_decay = 0.999 if steps >= 500 else 0.99
    B, T, lr_base = BATCH[preset], SEQ[preset], LR[preset]
    muon_lr = 0.02
    wd = 0.1
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        starts = rng.integers(0, len(pool) - T - 1, B)
        idx = np.stack([pool[s:s + T] for s in starts])
        tgt = np.stack([pool[s + 1:s + T + 1] for s in starts])
        loss, cache = forward(p, cfg, idx, tgt)
        g = backward(p, cfg, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        if arm == "baseline":
            lr = cosine_lr(step, steps, lr_base)
            for k in p:
                gg = np.clip(g[k], -1, 1)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.999 * v[k] + 0.001 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        else:  # optimized: Muon hidden + AdamW rest + WSD + EMA
            lr = wsd_lr(step, steps, lr_base)
            mlr = muon_lr * (lr / lr_base)
            for k in p:
                if is_hidden(k):
                    m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                    upd = newton_schulz(g[k] + 0.95 * m[k])
                    scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                    p[k] -= mlr * scale * upd
                    p[k] -= (mlr * wd * p[k]).astype(np.float32)
                else:
                    gg = g[k].astype(np.float32)
                    m[k] = 0.9 * m[k] + 0.1 * gg
                    v[k] = 0.95 * v[k] + 0.05 * gg * gg
                    mh = m[k] / (1 - 0.9 ** step)
                    vh = v[k] / (1 - 0.95 ** step)
                    p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                    if p[k].ndim == 2:  # decoupled WD, matrices only
                        p[k] -= (lr * wd * p[k]).astype(np.float32)
            for k in p:
                ema[k] = ema_decay * ema[k] + (1 - ema_decay) * p[k]
        losses.append(float(loss))
        if step % 25 == 0 or step == steps:
            print(f"{arm} {preset} step {step}/{steps} "
                  f"loss {np.mean(losses[-25:]):.3f} {time.time()-t0:.0f}s",
                  flush=True)
    return cfg, p, ema, losses, time.time() - t0


def held_bpc(p, cfg, held):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, cfg, toks, chars)
        out[name] = round(float(bpc), 4)
    out["mean_tok_bpc"] = round(float(np.mean(
        [out["tok_synthetic"], out["dr_useful"], out["expansion"]])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="micro")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--arms", default="baseline,optimized")
    args = ap.parse_args()
    bpe = BPE.load("bpe512.json")
    pool, held = tok_data(bpe)
    results = {}
    cache=f"opt_cycle_{args.preset}_baseline.json"
    if os.path.exists(cache):
        results["baseline"]=json.load(open(cache))
    for arm in args.arms.split(","):
        cfg, p, ema, losses, secs = train_arm(arm, args.preset,
                                              args.steps, pool)
        results[arm] = dict(
            loss_first10=round(float(np.mean(losses[:10])), 4),
            loss_last10=round(float(np.mean(losses[-10:])), 4),
            seconds=round(secs, 1), held=held_bpc(p, cfg, held))
        print(arm, json.dumps(results[arm]), flush=True)
        if arm=="baseline": atomic_json(cache, results[arm])
        if arm == "optimized":
            results["optimized_ema"] = dict(held=held_bpc(ema, cfg, held))
            print("optimized_ema", json.dumps(results["optimized_ema"]),
                  flush=True)
    base = results["baseline"]["held"]["mean_tok_bpc"]
    best_name = min(("optimized", "optimized_ema"),
                    key=lambda n: results[n]["held"]["mean_tok_bpc"])
    best = results[best_name]["held"]["mean_tok_bpc"]
    verdict = "KEEP" if best < base else "REVERT"
    rec = dict(preset=args.preset, steps=args.steps, seed=20261219,
               round=1, tricks=["muon-hidden", "adamw-beta2-0.95-wd0.1",
                                "wsd-schedule", "ema"],
               results=results, best_arm=best_name,
               delta_bpc=round(best - base, 4), verdict=verdict)
    atomic_json(f"opt_cycle_{args.preset}.json", rec)
    print(f"VERDICT {verdict}: {best_name} mean Tok bpc {best} "
          f"vs baseline {base} (delta {best-base:+.4f})")


if __name__ == "__main__":
    main()
