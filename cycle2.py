"""Cycle 2 A/B: does the expanded Tok corpus help medium?

Winner recipe from cycle 1 (opt_cycle.py: Muon hidden + AdamW
beta2=0.95 WD=0.1 + WSD, no EMA) + r2 mix (syn5/dr5/old-exp1/gem0)
+ r3 wide arch (d204 L2 heads6 ctx256 mlp520, exactly 1,024,000).
Only difference between arms is the training pool:

  A: r2 mix only
  B: A + expanded corpus train split x2 (corpus-tok-expanded,
     537 Tok + 110 .tui blocks; every-10th block held out)

Weight x2 justification (BPE tokens): syn 21,875 + dr 30,283 unique
vs expanded train 107,051 unique. x2 makes expanded 42% of pool B
(syn+dr still 51% majority); at 300x8x128=307k positions that is
~1.2 epochs over expanded vs ~3 over syn/dr, so the new unique data
is fed without letting its 192 normalized templates dominate.

Same seed 20261219 both arms: identical init, and the data RNG draws
the same uniform quantiles scaled to each pool length (paired draws;
pool lengths differ, so windows cannot be literally identical).
Primary metric = mean(tok_synthetic, dr_useful) held-out bpc, as in
OPTIMIZE_LOG.md; expanded held-out reported alongside.

Usage:
  python3 cycle2.py --steps 300 --batch 8 --seq 128
Writes cycle2_receipt.json + weights_medium_cycle2.bin (winning arm).
"""
import argparse, hashlib, json, os, re, time

import numpy as np

from bpe import BPE, sanitize
from ladder_train import compile_rate, load_expansion
from model2 import backward, export2, forward, init_params
from opt_cycle import is_hidden, newton_schulz, wsd_lr
from stream_train import atomic_json
from train3 import eval_bpc_tokens, load_synthetic
from train4 import load_gemini
from train5 import load_dr

SEED = 20261219
TARGET = 1024000
CFG = dict(vocab=512, d=204, layers=2, heads=6, ctx=256, mlp=520,
           rope=0, tied=0, act="relu", rms=0)  # r3_wide
LR_BASE, MUON_LR, WD = 2e-3, 0.02, 0.1
EXPANDED_WEIGHT = 2


def load_expanded():
    text = open("corpus-tok-expanded/corpus_tok_expanded.txt").read()
    blocks = [b for b in re.split(r"(?m)(?=^<(?:tok|tui)>)", text)
              if b.strip()]
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    train = [b for i, b in enumerate(blocks) if i % 10 != 9]
    counts = dict(blocks=len(blocks), train_blocks=len(train),
                  held_blocks=len(held),
                  train_tok=sum(b.startswith("<tok>") for b in train),
                  train_tui=sum(b.startswith("<tui>") for b in train),
                  held_tok=sum(b.startswith("<tok>") for b in held),
                  held_tui=sum(b.startswith("<tui>") for b in held))
    print(f"expanded blocks {counts['blocks']} held {len(held)} "
          f"train {len(train)}")
    return ("".join("\x00" + b for b in train),
            "".join("\x00" + b for b in held), counts)


def pools_and_held(bpe):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, expanded_counts = load_expanded()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = dict(syn=enc(syn_tok + syn_inst), dr=enc(dr_tok + dr_inst),
                 exp_old=enc(exp_train), gem=enc(gem_train),
                 expanded=enc(expanded_train))
    pool_a = np.concatenate([parts["syn"]] * 5 + [parts["dr"]] * 5 +
                            [parts["exp_old"]])  # r2 mix, gem x0
    pool_b = np.concatenate([pool_a] + [parts["expanded"]] * EXPANDED_WEIGHT)
    held = {}
    for label, text in (("tok_synthetic", syn_held), ("dr_useful", dr_held),
                        ("gemini", gem_held), ("expansion", exp_held),
                        ("expanded", expanded_held)):
        held[label] = (enc(text), len(sanitize(text)))
    counts = dict(unique_tokens={k: int(len(v)) for k, v in parts.items()},
                  pool_a_tokens=int(len(pool_a)),
                  pool_b_tokens=int(len(pool_b)),
                  pool_a_hash=hashlib.sha256(pool_a.tobytes()).hexdigest()[:16],
                  pool_b_hash=hashlib.sha256(pool_b.tobytes()).hexdigest()[:16],
                  expanded=expanded_counts,
                  expanded_weight=EXPANDED_WEIGHT,
                  expanded_share_b=round(
                      EXPANDED_WEIGHT * len(parts["expanded"]) / len(pool_b), 4))
    print(json.dumps(counts, indent=1), flush=True)
    return pool_a, pool_b, held, counts


def train_arm(label, pool, steps, batch, seq):
    """Winner recipe exactly as opt_cycle.py optimized arm, minus EMA."""
    rng_init = np.random.default_rng(SEED)
    p = {k: x.astype(np.float32)
         for k, x in init_params(CFG, rng_init).items()}
    params = sum(x.size for x in p.values())
    assert params == TARGET, (params, TARGET)
    rng_data = np.random.default_rng(SEED)  # same quantiles both arms
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        starts = (rng_data.random(batch) * (len(pool) - seq - 1)).astype(int)
        idx = np.stack([pool[s:s + seq] for s in starts])
        tgt = np.stack([pool[s + 1:s + seq + 1] for s in starts])
        loss, cache = forward(p, CFG, idx, tgt)
        g = backward(p, CFG, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = wsd_lr(step, steps, LR_BASE)
        mlr = MUON_LR * (lr / LR_BASE)
        for k in p:
            if is_hidden(k):
                m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                upd = newton_schulz(g[k] + 0.95 * m[k])
                scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                p[k] -= mlr * scale * upd
                p[k] -= (mlr * WD * p[k]).astype(np.float32)
            else:
                gg = g[k].astype(np.float32)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.95 * v[k] + 0.05 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.95 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                if p[k].ndim == 2:  # decoupled WD, matrices only
                    p[k] -= (lr * WD * p[k]).astype(np.float32)
        losses.append(float(loss))
        if step % 25 == 0 or step == steps:
            print(f"arm {label} step {step}/{steps} "
                  f"loss {np.mean(losses[-25:]):.3f} {time.time()-t0:.0f}s",
                  flush=True)
    return p, losses, time.time() - t0


def eval_arm(p, held):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, CFG, toks, chars)
        out[name] = round(float(bpc), 4)
    out["primary"] = round((out["tok_synthetic"] + out["dr_useful"]) / 2, 4)
    out["mean_incl_expanded"] = round(
        (out["tok_synthetic"] + out["dr_useful"] + out["expanded"]) / 3, 4)
    out["mean_all5"] = round(float(np.mean(
        [out[k] for k in ("tok_synthetic", "dr_useful", "gemini",
                          "expansion", "expanded")])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--receipt", default="cycle2_receipt.json")
    ap.add_argument("--weights", default="weights_medium_cycle2.bin")
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    bpe = BPE.load("bpe512.json")
    pool_a, pool_b, held, counts = pools_and_held(bpe)
    arms, params_by_arm = {}, {}
    for label, pool in (("A_r2_only", pool_a), ("B_r2_plus_expanded", pool_b)):
        p, losses, secs = train_arm(label, pool, args.steps,
                                    args.batch, args.seq)
        params_by_arm[label] = p
        ev = eval_arm(p, held)
        rec = dict(pool_tokens=int(len(pool)),
                   loss_first10=round(float(np.mean(losses[:10])), 4),
                   loss_last10=round(float(np.mean(losses[-10:])), 4),
                   train_seconds=round(secs, 1), held_bpc=ev)
        if not args.skip_compile:
            rate, results = compile_rate(p, CFG, bpe)
            rec["compile_rate"] = rate
            rec["compile_n"] = len(results)
            rec["compile_samples"] = results[:4]
        arms[label] = rec
        os.makedirs("checkpoints", exist_ok=True)
        np.savez(f"checkpoints/cycle2_{label}.npz",
                 **{("p:" + k): x for k, x in p.items()})
        print(label, json.dumps({k: v for k, v in rec.items()
                                 if k != "compile_samples"}), flush=True)
    a, b = arms["A_r2_only"]["held_bpc"], arms["B_r2_plus_expanded"]["held_bpc"]
    winner = "B_r2_plus_expanded" if b["primary"] < a["primary"] else "A_r2_only"
    verdict = "KEEP expanded corpus" if winner.startswith("B") \
        else "REVERT expanded corpus"
    export2({k: x.astype(np.float64)
             for k, x in params_by_arm[winner].items()}, CFG, bpe, args.weights)
    receipt = dict(
        cycle=2, question="expanded corpus (537 Tok + 110 .tui) in pool?",
        seed=SEED, params=TARGET, cfg=CFG,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd, no ema",
        mix_a="syn5/dr5/exp_old1/gem0",
        mix_b=f"syn5/dr5/exp_old1/gem0 + expanded x{EXPANDED_WEIGHT}",
        steps=args.steps, batch=args.batch, seq=args.seq,
        token_positions=args.steps * args.batch * args.seq,
        data=counts, arms=arms, winner=winner, verdict=verdict,
        delta_primary_bpc=round(b["primary"] - a["primary"], 4),
        delta_mean_incl_expanded_bpc=round(
            b["mean_incl_expanded"] - a["mean_incl_expanded"], 4),
        weights=args.weights, weights_bytes=os.path.getsize(args.weights),
        weights_sha256=hashlib.sha256(open(args.weights, "rb").read()).hexdigest(),
        command=(f"python3 cycle2.py --steps {args.steps} "
                 f"--batch {args.batch} --seq {args.seq}"),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(args.receipt, receipt)
    print(f"VERDICT {verdict}: primary A {a['primary']} vs B {b['primary']} "
          f"(delta {b['primary']-a['primary']:+.4f}); "
          f"mean incl expanded A {a['mean_incl_expanded']} vs "
          f"B {b['mean_incl_expanded']}; winner {winner} -> {args.weights}")


if __name__ == "__main__":
    main()
