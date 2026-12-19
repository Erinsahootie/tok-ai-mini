"""tok-ai-mini v2 training: BPE + trick recipe (AdamW, warmup+cosine,
global grad-clip, EMA, dropout, label smoothing, curriculum phases,
dedup, doc separators, sequence packing via continuous windows).
Usage: train2.py [preset] [steps] [--out weights2.bin] [--ablate]
"""
import numpy as np, os, sys, time, json, re
from bpe import BPE, train_bpe, sanitize
from model2 import make_cfg, init_params, forward, backward, export2, generate2

def load_texts():
    code = open("corpus.txt", errors="ignore").read()
    inst = open("instruct_mix.txt", errors="ignore").read()
    return code, inst

def dedup_blocks(text, block=500):
    seen, out, removed = set(), [], 0
    for i in range(0, len(text), block):
        b = text[i:i+block]
        if len(b) == block and b in seen:
            removed += len(b); continue
        seen.add(b); out.append(b)
    return "".join(out), removed

def prep(vocab_size=512):
    code, inst = load_texts()
    # doc separators before language tags / instructions
    code = re.sub(r"\n(<(tok|python|js|rust|c|asm|html|css|sh|md|sql|json|yaml)>)",
                  lambda m: "\x00" + m.group(1), code)
    inst = inst.replace("<instruction>", "\x00<instruction>")
    code, r1 = dedup_blocks(code); inst, r2 = dedup_blocks(inst)
    print(f"dedup removed code {r1} instruct {r2} chars")
    # held-out: last 4% of each, never trained on
    hc, hi = code[int(len(code)*.96):], inst[int(len(inst)*.96):]
    code, inst = code[:int(len(code)*.96)], inst[:int(len(inst)*.96)]
    cache = f"bpe{vocab_size}.json"
    if os.path.exists(cache):
        bpe = BPE.load(cache)
    else:
        t0 = time.time(); bpe = train_bpe(code + inst, vocab_size); bpe.save(cache)
        print(f"bpe trained {bpe.vocab} vocab {len(bpe.merges)} merges {time.time()-t0:.0f}s")
    cache_npz = f"data_bpe{vocab_size}.npz"
    if os.path.exists(cache_npz):
        z = np.load(cache_npz)
        data = {k: z[k] for k in ("code", "inst", "held_code", "held_inst")}
        data["held_chars"] = int(z["held_chars"])
    else:
        enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
        data = dict(code=enc(code), inst=enc(inst), held_code=enc(hc), held_inst=enc(hi),
                    held_chars=len(sanitize(hc)) + len(sanitize(hi)))
        np.savez(cache_npz, held_chars=data["held_chars"],
                 **{k: data[k] for k in ("code", "inst", "held_code", "held_inst")})
    for k, v in data.items():
        if hasattr(v, "__len__"): print(k, len(v), "tokens")
    print("chars/token code", len(code)/len(data["code"]), "inst", len(inst)/len(data["inst"]))
    return bpe, data

def eval_bpc(p, cfg, data):
    """Held-out bits-per-char (fair char vs BPE comparison)."""
    tot_loss, tot_tok = 0.0, 0
    T = cfg["ctx"]
    for key in ("held_code", "held_inst"):
        d = data[key]
        for s in range(0, len(d) - T - 1, T):
            idx = d[s:s+T][None]; tgt = d[s+1:s+T+1][None]
            loss, _ = forward(p, cfg, idx, tgt)
            tot_loss += float(loss) * T; tot_tok += T
    return (tot_loss / tot_tok) / np.log(2) * (tot_tok / data["held_chars"]), tot_loss / tot_tok

def train(cfg, data, steps, recipe=True, curriculum=True, seed=42, log=True, dropout=0.1, label_smooth=0.05, ema_decay=0.995):
    rng = np.random.default_rng(seed)
    p = init_params(cfg, rng)
    ema = {k: v.copy() for k, v in p.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    B, T = 32, cfg["ctx"]
    base_lr = 3e-3 if cfg["d"] <= 64 else 2e-3
    warm = max(10, steps // 20)
    t0 = time.time()
    for step in range(1, steps + 1):
        # curriculum: first 60% code-heavy, then instruct-heavy mix
        frac_inst = 0.5
        if curriculum:
            frac_inst = 0.15 if step < steps * 0.6 else 0.55
        src = data["inst"] if rng.random() < frac_inst else data["code"]
        starts = rng.integers(0, len(src) - T - 1, B)
        idx = np.stack([src[s:s+T] for s in starts])
        tgt = np.stack([src[s+1:s+T+1] for s in starts])
        loss, cache = forward(p, cfg, idx, tgt,
                              dropout=dropout if recipe else 0.0, rng=rng,
                              label_smooth=label_smooth if recipe else 0.0)
        g = backward(p, cfg, idx, tgt, cache, label_smooth=label_smooth if recipe else 0.0)
        if recipe:  # global-norm grad clipping
            norm = np.sqrt(sum(float((x*x).sum()) for x in g.values()))
            if norm > 1.0:
                for k in g: g[k] *= 1.0 / norm
        if recipe:
            lr = base_lr * (step / warm if step < warm else
                            0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm))))
        else:
            lr = base_lr * (0.5 * (1 + np.cos(np.pi * step / steps))) + 1e-4
        for k in p:
            gg = g[k] if recipe else np.clip(g[k], -1, 1)
            m[k] = 0.9 * m[k] + 0.1 * gg; v[k] = 0.999 * v[k] + 0.001 * gg * gg
            mh = m[k] / (1 - 0.9**step); vh = v[k] / (1 - 0.999**step)
            if recipe and p[k].ndim == 2: p[k] -= lr * 0.01 * p[k]  # AdamW decay, matrices only
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            if recipe: ema[k] = ema_decay * ema[k] + (1-ema_decay) * p[k]
        if log and (step % 100 == 0 or step == 1):
            print(f"step {step} loss {float(loss):.3f} {time.time()-t0:.0f}s", flush=True)
    return (ema if recipe else p), p

def main():
    preset = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "base"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1200
    out = "weights2.bin"
    if "--out" in sys.argv: out = sys.argv[sys.argv.index("--out") + 1]
    bpe, data = prep()
    cfg = make_cfg(preset, vocab=bpe.vocab)
    print(cfg, "params", sum(x.size for x in init_params(cfg, np.random.default_rng(0)).values()))
    ema, raw = train(cfg, data, steps)
    for name, pp in (("raw", raw), ("ema", ema)):
        bpc, nll = eval_bpc(pp, cfg, data)
        print(f"{name}: heldout nll/token {nll:.3f} bits/char {bpc:.3f}")
    export2(ema, cfg, bpe, out)
    print(out, os.path.getsize(out), "bytes")
    for prompt in ["<python>\ndef add(a, b):\n    return ",
                   "<instruction>\nWrite a Python function to add two numbers.\n<response>\n",
                   "<tok>\nfn fib(n:i64) -> i64 {\n  ",
                   "<rust>\nfn main() {\n    "]:
        print("---", repr(prompt[:40]))
        print(generate2(ema, cfg, bpe, prompt, 60, 0.8, seed=7))

if __name__ == "__main__":
    main()
