"""Exact-count Tok-focused ladder: micro/mini/small/medium/large.

Erin 2026-12-19: micro 128,000 / mini 256,000 / small 512,000 /
medium 1,024,000 / large 10,240,000 params exactly, Tok-only
focused.  Two variants per feasible size, same total steps:
  tok   -- Tok-only corpora from scratch (synthetic + Dr Useful +
           Gemini low-weight + compile-verified expansion, all
           existing holdouts intact)
  hf    -- streamed HF programming buffer pretrain, then Tok
           finetune (half steps each)
Usefulness eval per variant: held-out bpc (Tok synthetic, Dr
Useful, expansion, HF) + compile rate of generated programs
(prompt skeleton + 80 generated tokens, truncated at next doc,
compiled with tokc.py) + repetition.

Usage:
  python3 ladder_train.py --verify
  python3 ladder_train.py --train micro --variant tok --steps 200
  python3 ladder_train.py --train mini --variant hf --steps 200
  python3 ladder_train.py --bench
  python3 ladder_train.py --report
"""
import argparse, json, os, re, resource, subprocess, sys, tempfile, time

import numpy as np

from bpe import BPE, sanitize
from model2 import (backward, export2, flags_of, forward, generate2,
                    init_params, load2, make_cfg)
from scale_train import load_replay_and_held
from stream_train import atomic_json
from train3 import eval_bpc_tokens, load_synthetic
from train4 import load_gemini
from train5 import load_dr

LADDER = {"micro": 128000, "mini": 256000, "small": 512000,
          "medium": 1024000, "large": 10240000}
BATCH = {"micro": 16, "mini": 16, "small": 8, "medium": 8, "large": 2}
LR = {"micro": 3e-3, "mini": 3e-3, "small": 2.5e-3,
      "medium": 2e-3, "large": 1.5e-3}
SEQ = {"micro": 128, "mini": 128, "small": 96, "medium": 128, "large": 128}

COMPILE_PROMPTS = [
    "<tok>\nfn add(a:i64, b:i64) -> i64 {\n  ",
    "<tok>\nfn square(x:i64) -> i64 {\n  ",
    "<tok>\nfn is_even(n:i64) -> bool {\n  ",
    "<tok>\nfn sum_to(n:i64) -> i64 {\n  ",
    "<tok>\nfn main() !io {\n  print(",
    "<tok>\nstruct Point { x:i64, y:i64 }\nfn main() !io {\n  ",
    "<tok>\nfn count(xs:[]i64) -> i64 {\n  ",
    "<tok>\nfn greet(name:[]u8) !io {\n  ",
]


def cfg_of(name):
    return make_cfg(name, vocab=512, rope=0, tied=0, act="relu", rms=0)


def params_of(name):
    return sum(v.size for v in
               init_params(cfg_of(name), np.random.default_rng(0)).values())


def verify():
    ok = True
    for name, target in LADDER.items():
        got = params_of(name)
        print(name, cfg_of(name), "params", got, "target", target,
              "EXACT" if got == target else "MISMATCH")
        ok &= got == target
    return ok


def load_expansion():
    text = open("corpus-tok-expansion/corpus_tok_expansion.txt").read()
    blocks = [b for b in re.split(r"(?m)(?=^<tok>)", text) if b.strip()]
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    train = [b for i, b in enumerate(blocks) if i % 10 != 9]
    print(f"expansion blocks {len(blocks)} held {len(held)} train {len(train)}")
    return ("".join("\x00" + b for b in train),
            "".join("\x00" + b for b in held))


def tok_data(bpe):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    # Tok-only pool: synthetic x3 + Dr x3 + expansion x3 + Gemini x1
    pool = np.concatenate([enc(syn_tok + syn_inst)] * 3 +
                          [enc(dr_tok + dr_inst)] * 3 +
                          [enc(exp_train)] * 3 + [enc(gem_train)])
    held = {}
    for label, text in (("tok_synthetic", syn_held), ("dr_useful", dr_held),
                        ("gemini", gem_held), ("expansion", exp_held)):
        held[label] = (enc(text), len(sanitize(text)))
    print(f"tok pool {len(pool)} tokens")
    return pool, held


def train_phase(p, m, v, cfg, src, steps, step0, total_steps, lr_base,
                batch, seq, rng, label):
    losses = []
    t0 = time.time()
    for i in range(1, steps + 1):
        step = step0 + i
        starts = rng.integers(0, len(src) - seq - 1, batch)
        idx = np.stack([src[s:s + seq] for s in starts])
        tgt = np.stack([src[s + 1:s + seq + 1] for s in starts])
        loss, cache = forward(p, cfg, idx, tgt)
        g = backward(p, cfg, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        warm = 10
        frac = min(1.0, i / max(1, steps))
        lr = lr_base * (i / warm if i < warm else
                        0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        for k in p:
            gg = np.clip(g[k], -1, 1)
            m[k] = 0.9 * m[k] + 0.1 * gg
            v[k] = 0.999 * v[k] + 0.001 * gg * gg
            mh = m[k] / (1 - 0.9 ** step)
            vh = v[k] / (1 - 0.999 ** step)
            p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        losses.append(float(loss))
        if i % 20 == 0 or i == steps:
            print(f"{label} step {i}/{steps} loss {np.mean(losses[-20:]):.3f} "
                  f"{time.time()-t0:.0f}s rss "
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024}MB",
                  flush=True)
    return losses, time.time() - t0


def compile_rate(p, cfg, bpe, tokc="../tok-lang/tokc.py", per_prompt=2):
    """Generate completions, compile each candidate program."""
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    results = []
    for pi, prompt in enumerate(COMPILE_PROMPTS):
        for s in range(per_prompt):
            out = generate2(p64, cfg, bpe, prompt, 80, 0.8, seed=100 + pi * 10 + s)
            prog = out[len("<tok>\n"):]
            prog = prog.split("\x00")[0].split("<tok>")[0].split("<instruction>")[0]
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "cand.tok")
                open(path, "w").write(prog)
                r = subprocess.run([sys.executable, tokc, path, "--target",
                                    "x86_64", "-o", os.path.join(td, "o.s")],
                                   capture_output=True, text=True, timeout=60)
            results.append(dict(prompt=prompt[:40], compiled=r.returncode == 0,
                                program=prog[:300]))
    rate = sum(r["compiled"] for r in results) / len(results)
    return rate, results


def evaluate(p, cfg, bpe, held, label, compile_check=True):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, cfg, toks, chars)
        out[name + "_bpc"] = round(float(bpc), 4)
    _, _, _, hf_held, hf_chars = load_replay_and_held()
    hbpc, _ = eval_bpc_tokens(p64, cfg, hf_held[:120000], hf_chars)
    out["hf_heldout_bpc"] = round(float(hbpc), 4)
    if compile_check:
        rate, results = compile_rate(p, cfg, bpe)
        out["compile_rate"] = rate
        out["compile_n"] = len(results)
        out["compile_samples"] = results[:4]
    print(label, json.dumps({k: v for k, v in out.items()
                             if k != "compile_samples"}), flush=True)
    return out


def train_variant(name, variant, steps):
    assert verify_one(name)
    cfg = cfg_of(name)
    bpe = BPE.load("bpe512.json")
    pool, held = tok_data(bpe)
    rng = np.random.default_rng(20261219)
    p = {k: x.astype(np.float32) for k, x in init_params(cfg, rng).items()}
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    B, T = BATCH[name], SEQ[name]
    t0 = time.time()
    if variant == "hf":
        hf = np.load("scale_buffer_tokens.npy")
        half = steps // 2
        l1, _ = train_phase(p, m, v, cfg, hf, half, 0, steps, LR[name],
                            B, T, rng, f"{name}/hf-pretrain")
        l2, _ = train_phase(p, m, v, cfg, pool, steps - half, half, steps,
                            LR[name] * 0.7, B, T, rng, f"{name}/tok-finetune")
        losses = l1 + l2
    else:
        losses, _ = train_phase(p, m, v, cfg, pool, steps, 0, steps,
                                LR[name], B, T, rng, f"{name}/tok-only")
    weights = f"weights_ladder_{name}_{variant}.bin"
    export2({k: x.astype(np.float64) for k, x in p.items()}, cfg, bpe, weights)
    os.makedirs("checkpoints", exist_ok=True)
    np.savez(f"checkpoints/ladder_{name}_{variant}.npz",
             **{("p:" + k): x for k, x in p.items()})
    ev = evaluate(p, cfg, bpe, held, f"{name}/{variant}")
    sample = generate2({k: x.astype(np.float64) for k, x in p.items()},
                       cfg, bpe, "<tok>\nfn main() !io {\n  ", 60, 0.8, seed=7)
    rec = dict(preset=name, variant=variant, params=params_of(name),
               target=LADDER[name], cfg=cfg, steps=steps, batch=B, seq=T,
               token_positions=steps * B * T,
               train_seconds=round(time.time() - t0, 1),
               loss_first10=round(float(np.mean(losses[:10])), 4),
               loss_last10=round(float(np.mean(losses[-10:])), 4),
               weights=weights, weights_bytes=os.path.getsize(weights),
               eval=ev, sample=sample)
    atomic_json(f"ladder_{name}_{variant}.json", rec)
    print(json.dumps({k: rec[k] for k in
                      ("preset", "variant", "params", "steps",
                       "loss_first10", "loss_last10")}))
    return rec


def verify_one(name):
    got = params_of(name)
    assert got == LADDER[name], (name, got, LADDER[name])
    return True


def bench():
    prompt = "<tok>\nfn main() !io {\n  "
    rows = {}
    for name in LADDER:
        for variant in ("tok", "hf"):
            w = f"weights_ladder_{name}_{variant}.bin"
            if not os.path.exists(w):
                continue
            ntok = 200 if name in ("micro", "mini", "small") else \
                100 if name == "medium" else 60
            t0 = time.time()
            r = subprocess.run(["/usr/bin/time", "-v", "./tok_ai_mini_v2.elf",
                                w, prompt, str(ntok), "0.8", "7"],
                               capture_output=True, text=True)
            wall = time.time() - t0
            rss = None
            for line in r.stderr.splitlines():
                if "Maximum resident" in line:
                    rss = int(line.rsplit(" ", 1)[-1]) // 1024
            rows[f"{name}_{variant}"] = dict(
                params=LADDER[name], weights_bytes=os.path.getsize(w),
                gen_tokens=ntok, wall_s=round(wall, 3),
                tok_per_s=round(ntok / wall, 1), max_rss_mb=rss)
            print(name, variant, json.dumps(rows[f"{name}_{variant}"]))
    atomic_json("ladder_bench.json", rows)
    return rows


def report():
    out = dict(ladder={}, bench=None)
    for name, target in LADDER.items():
        entry = dict(target=target, params=params_of(name),
                     exact=params_of(name) == target, cfg=cfg_of(name))
        for variant in ("tok", "hf"):
            fn = f"ladder_{name}_{variant}.json"
            if os.path.exists(fn):
                entry[variant] = json.load(open(fn))
        out["ladder"][name] = entry
    if os.path.exists("ladder_bench.json"):
        out["bench"] = json.load(open("ladder_bench.json"))
    if os.path.exists("scale_buffer.json"):
        out["hf_buffer"] = json.load(open("scale_buffer.json"))
    atomic_json("ladder_report.json", out)
    for name, e in out["ladder"].items():
        for variant in ("tok", "hf"):
            if variant in e:
                ev = e[variant]["eval"]
                print(name, variant, e["params"],
                      "tok_bpc", ev.get("tok_synthetic_bpc"),
                      "dr", ev.get("dr_useful_bpc"),
                      "exp", ev.get("expansion_bpc"),
                      "hf", ev.get("hf_heldout_bpc"),
                      "compile", ev.get("compile_rate"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--train", choices=list(LADDER))
    ap.add_argument("--variant", choices=["tok", "hf"], default="tok")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.verify:
        assert verify()
    if args.train:
        assert args.steps > 0
        train_variant(args.train, args.variant, args.steps)
    if args.bench:
        bench()
    if args.report:
        report()


if __name__ == "__main__":
    main()
