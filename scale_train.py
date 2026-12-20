"""Scaled tok-ai-mini family: mini / plus1m / mid5m / big20m.

Erin 2026-12-19: "bump parameters a few times... train largest
feasible on streamed slices, benchmark Tok inference speed/memory,
held-out compare. Keep mini."

Exact params (vocab 512, flags=0 shipped arch):
  mini    d64  L2 H4 ctx128 mlp192   157,824  (weights5/6, kept)
  plus1m  d128 L5 H4 ctx256 mlp384   991,488
  mid5m   d256 L7 H8 ctx256 mlp768 4,937,728
  big20m  d448 L8 H7 ctx384 mlp1792 19,946,368

All scaled presets train from scratch on the *same* streamed buffer
(next rows after the mini v6 session offsets, fetched once, raw
pruned) mixed 65/35 with replay, so held-out numbers compare on
identical data.  Training is float32 numpy on CPU; measured
throughput in this sandbox: plus1m ~547, mid5m ~117, big20m ~32
token-positions/sec.  That makes plus1m the largest preset that
trains meaningfully here, mid5m a short run, and big20m a
trainability/inference proof -- on Joel's box all three go further
with --steps.  Checkpoints (params+Adam+step) resume per preset.

Usage:
  python3 scale_train.py --fetch-buffer 6000
  python3 scale_train.py --train plus1m --steps 120
  python3 scale_train.py --train mid5m --steps 60
  python3 scale_train.py --train big20m --steps 12
  python3 scale_train.py --bench   # Tok inference speed/memory, all
  python3 scale_train.py --report  # held-out compare -> scale_report.json
"""
import argparse, collections, json, os, re, resource, subprocess, sys, time

import numpy as np

from bpe import BPE, sanitize
from model2 import (PRESETS, backward, export2, flags_of, forward,
                    generate2, init_params, load2, make_cfg)
from stream_train import (DATASETS, DEFAULT_DATASETS, atomic_json,
                          fetch_page, filter_reason, format_row,
                          norm_hash, render, verify_ungated)
from train2 import eval_bpc
from train3 import eval_bpc_tokens

SCALED = ["plus1m", "mid5m", "big20m"]
BATCH = {"plus1m": 8, "mid5m": 4, "big20m": 2}
LR = {"plus1m": 3e-3, "mid5m": 2e-3, "big20m": 1.5e-3}
BUFFER = "scale_buffer_tokens.npy"
BUFFER_META = "scale_buffer.json"


def cfg_of(name):
    return make_cfg(name, vocab=512, rope=0, tied=0, act="relu", rms=0)


def params_of(name):
    p = init_params(cfg_of(name), np.random.default_rng(0))
    return sum(v.size for v in p.values())


def fetch_buffer(want):
    """Stream the next rows after mini's offsets into a token buffer.
    Raw rows spool to a temp file and are pruned; only tokens remain."""
    mini_state = json.load(open("stream_state/state.json"))
    offsets = dict(mini_state["offsets"])
    seen = set(open("stream_state/seen_hashes.txt").read().split())
    names = DEFAULT_DATASETS.split(",")
    for n in names:
        assert verify_ungated(DATASETS[n]), f"{n} gated now, refusing"
    bpe = BPE.load("bpe512.json")
    texts, hashes = [], []
    stats = collections.Counter(); reasons = collections.Counter()
    per = {n: collections.Counter() for n in names}
    raw_path = "scale_raw_spool.jsonl"
    fetched = 0
    with open(raw_path, "w") as spool:
        while fetched < want:
            for name in names:
                if fetched >= want:
                    break
                spec = DATASETS[name]
                length = min(100, want - fetched)
                rows = fetch_page(spec, offsets[name], length)
                for i, row in enumerate(rows):
                    row_idx = offsets[name] + i
                    raw = json.dumps(row, ensure_ascii=False)
                    spool.write(raw + "\n")
                    stats["fetched"] += 1
                    stats["bytes"] += len(raw.encode())
                    per[name]["fetched"] += 1
                    fmt = format_row(spec, row)
                    if fmt is None:
                        stats["filtered"] += 1; reasons["missing"] += 1; continue
                    q, a, lang = fmt
                    reason = filter_reason(q, a, lang)
                    if reason:
                        stats["filtered"] += 1; reasons[reason] += 1; continue
                    eh, ih = "e:" + norm_hash(q + "\n" + a), "i:" + norm_hash(q)
                    if eh in seen or ih in seen or eh in hashes or ih in hashes:
                        stats["dedup"] += 1; continue
                    hashes += [eh, ih]
                    if row_idx % 100 == 99:
                        stats["heldout_reserved"] += 1; continue
                    texts.append(render(q, a)); stats["accepted"] += 1
                    per[name]["accepted"] += 1
                offsets[name] += len(rows); fetched += len(rows)
    pruned = os.path.getsize(raw_path); os.remove(raw_path)
    tokens = np.array(bpe.encode("".join(texts)), dtype=np.int64)
    np.save(BUFFER, tokens)
    meta = dict(stats=dict(stats), reasons=dict(reasons),
                per_dataset={n: dict(per[n]) for n in names},
                start_offsets=mini_state["offsets"], end_offsets=offsets,
                tokens=len(tokens), chars=sum(len(t) for t in texts),
                raw_pruned_bytes=pruned,
                fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(BUFFER_META, meta)
    # advance a scale-only seen file so refetch does not re-feed
    with open("scale_seen_hashes.txt", "a") as f:
        f.write("\n".join(hashes) + "\n")
    print("buffer", json.dumps(meta))
    return meta


def load_replay_and_held():
    z = np.load("stream_state/replay_tokens.npz")
    orig = {k: z[k] for k in ("code", "inst", "held_code", "held_inst")}
    orig["held_chars"] = int(z["held_chars"])
    replay = dict(original=z["replay_original"], tok=z["replay_tok"])
    syn_held = (z["syn_held"], int(z["syn_held_chars"]))
    hf_held = np.load("stream_state/heldout_tokens.npy")
    mini_state = json.load(open("stream_state/state.json"))
    return replay, orig, syn_held, hf_held, mini_state["heldout_chars"]


def evaluate(p, cfg, label):
    replay, orig, syn_held, hf_held, hf_chars = load_replay_and_held()
    # eval in float64 for comparability with mini numbers
    p64 = {k: v.astype(np.float64) for k, v in p.items()}
    obpc, _ = eval_bpc(p64, cfg, orig)
    tbpc, _ = eval_bpc_tokens(p64, cfg, syn_held[0], syn_held[1])
    hbpc, hnll = eval_bpc_tokens(p64, cfg, hf_held[:120000], hf_chars)
    out = dict(original_bpc=round(float(obpc), 4),
               tok_synthetic_bpc=round(float(tbpc), 4),
               hf_heldout_bpc=round(float(hbpc), 4),
               hf_heldout_nll=round(float(hnll), 4))
    print(label, json.dumps(out), flush=True)
    return out


def ckpt_path(name):
    return f"checkpoints/scale_{name}.npz"


def train_preset(name, steps_target):
    cfg = cfg_of(name)
    bpe = BPE.load("bpe512.json")
    hf = np.load(BUFFER)
    replay, *_ = load_replay_and_held()
    os.makedirs("checkpoints", exist_ok=True)
    if os.path.exists(ckpt_path(name)):
        z = np.load(ckpt_path(name))
        meta = json.loads(str(z["meta"]))
        p = {k[2:]: z[k] for k in z.files if k.startswith("p:")}
        m = {k[2:]: z[k] for k in z.files if k.startswith("m:")}
        v = {k[2:]: z[k] for k in z.files if k.startswith("v:")}
        step = meta["step"]; rng = np.random.default_rng()
        rng.bit_generator.state = meta["rng_state"]
        print(f"{name}: resume checkpoint step {step}")
    else:
        rng = np.random.default_rng(20261219)
        p = {k: x.astype(np.float32)
             for k, x in init_params(cfg, rng).items()}
        m = {k: np.zeros_like(x) for k, x in p.items()}
        v = {k: np.zeros_like(x) for k, x in p.items()}
        step = 0
        print(f"{name}: fresh init params {sum(x.size for x in p.values())} "
              f"cfg {cfg} flags {flags_of(cfg)}")
    B, T = BATCH[name], min(256, cfg["ctx"])
    losses = []
    t0 = time.time()
    while step < steps_target:
        step += 1
        r = rng.random()
        src = hf if r < 0.65 else replay["original"] if r < 0.85 else replay["tok"]
        starts = rng.integers(0, len(src) - T - 1, B)
        idx = np.stack([src[s:s + T] for s in starts])
        tgt = np.stack([src[s + 1:s + T + 1] for s in starts])
        loss, cache = forward(p, cfg, idx, tgt)
        g = backward(p, cfg, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        warm = 10
        frac = min(1.0, step / steps_target)
        lr = LR[name] * (step / warm if step < warm else
                         0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        for k in p:
            gg = np.clip(g[k], -1, 1)
            m[k] = 0.9 * m[k] + 0.1 * gg
            v[k] = 0.999 * v[k] + 0.001 * gg * gg
            mh = m[k] / (1 - 0.9 ** step)
            vh = v[k] / (1 - 0.999 ** step)
            p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        losses.append(float(loss))
        if step % 10 == 0 or step == steps_target:
            print(f"{name} step {step}/{steps_target} loss "
                  f"{np.mean(losses[-10:]):.3f} {time.time()-t0:.0f}s "
                  f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024}MB",
                  flush=True)
            save_ckpt(name, p, m, v, step, rng, cfg, bpe)
    save_ckpt(name, p, m, v, step, rng, cfg, bpe)
    ev = evaluate(p, cfg, f"{name} step {step}")
    rec = dict(preset=name, params=int(sum(x.size for x in p.values())),
               cfg=cfg, steps=step, batch=B, seq=T,
               token_positions=step * B * T,
               train_seconds=round(time.time() - t0, 1),
               loss_first10=round(float(np.mean(losses[:10])), 4) if losses else None,
               loss_last10=round(float(np.mean(losses[-10:])), 4) if losses else None,
               weights=f"weights_{name}.bin",
               weights_bytes=os.path.getsize(f"weights_{name}.bin"),
               eval=ev)
    atomic_json(f"scale_{name}.json", rec)
    print(json.dumps(rec))
    return rec


def save_ckpt(name, p, m, v, step, rng, cfg, bpe):
    meta = dict(step=step, rng_state=rng.bit_generator.state, cfg=cfg)
    arrays = {"meta": np.array(json.dumps(meta))}
    for prefix, d in (("p:", p), ("m:", m), ("v:", v)):
        for k, x in d.items():
            arrays[prefix + k] = x.astype(np.float32)
    tmp = ckpt_path(name) + ".tmp.npz"
    np.savez(tmp, **arrays); os.replace(tmp, ckpt_path(name))
    tmpw = f"weights_{name}.bin.tmp"
    export2({k: x.astype(np.float64) for k, x in p.items()}, cfg, bpe, tmpw)
    os.replace(tmpw, f"weights_{name}.bin")


def bench_inference():
    """Tok engine speed/memory per preset, same prompt/seed."""
    prompt = "<python>\ndef add(a, b):\n    return "
    rows = {}
    plan = [("mini", "weights6.bin", 200), ("plus1m", "weights_plus1m.bin", 200),
            ("mid5m", "weights_mid5m.bin", 100), ("big20m", "weights_big20m.bin", 60)]
    for name, weights, ntok in plan:
        if not os.path.exists(weights):
            print(name, "no weights yet, skip"); continue
        # load-only proxy: --logits loads weights + processes prompt
        t0 = time.time()
        subprocess.run(["./tok_ai_mini_v2.elf", "--logits", weights, prompt],
                       capture_output=True, text=True, check=True)
        load_s = time.time() - t0
        cmd = ["/usr/bin/time", "-v", "./tok_ai_mini_v2.elf", weights,
               prompt, str(ntok), "0.8", "7"]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        rss = None
        for line in r.stderr.splitlines():
            if "Maximum resident" in line:
                rss = int(line.rsplit(" ", 1)[-1]) // 1024
        rows[name] = dict(
            params=params_of(name) if name != "mini" else 157824,
            weights=weights, weights_bytes=os.path.getsize(weights),
            gen_tokens=ntok, wall_s=round(wall, 3),
            tok_per_s=round(ntok / wall, 1),
            load_logits_s=round(load_s, 3), max_rss_mb=rss,
            sample=r.stdout[:200])
        print(name, json.dumps(rows[name]))
    atomic_json("scale_bench.json", rows)
    return rows


def report():
    out = dict(presets={}, buffer=None, bench=None)
    for name in ["mini"] + SCALED:
        cfg = cfg_of(name)
        out["presets"][name] = dict(cfg=cfg, params=params_of(name))
    if os.path.exists(BUFFER_META):
        out["buffer"] = json.load(open(BUFFER_META))
    if os.path.exists("scale_bench.json"):
        out["bench"] = json.load(open("scale_bench.json"))
    for name in SCALED:
        if os.path.exists(f"scale_{name}.json"):
            out["presets"][name].update(json.load(open(f"scale_{name}.json")))
    # mini reference evals on the same held-out sets
    for label, w in (("mini_weights5", "weights5.bin"),
                     ("mini_weights6", "weights6.bin")):
        p, cfg, _ = load2(w)
        out[label] = evaluate(p, cfg, label)
    atomic_json("scale_report.json", out)
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-buffer", type=int, default=0)
    ap.add_argument("--train", choices=SCALED)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--params", action="store_true")
    args = ap.parse_args()
    if args.params:
        for n in ["mini"] + SCALED:
            print(n, cfg_of(n), "params", params_of(n))
    if args.fetch_buffer:
        fetch_buffer(args.fetch_buffer)
    if args.train:
        assert args.steps > 0, "--steps required"
        train_preset(args.train, args.steps)
    if args.bench:
        bench_inference()
    if args.report:
        report()


if __name__ == "__main__":
    main()
