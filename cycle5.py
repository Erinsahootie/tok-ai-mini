"""Cycle 5: wire ALL Tok author corpora + scale positions to the pool.

Erin 2026-12-21: "why [not training]? should we do more round of it
first adding whatever it is to make them better and better" -- so this
round bundles the queued improvements instead of a single-change A/B
(attribution is therefore vs the cycle-2 and cycle-4 checkpoints on
identical held-outs, not a clean one-variable delta):

1. All compile-verified Tok author corpora in the pool:
   Claude (150 blocks), Gemini batches 3-7 (165), DeepSeek (267 ok
   programs; trap/reject/lib excluded by its training file), Kimi
   batch 1 (50), ChatGPT batches 1-8 (400). Plus the existing pool:
   synthetic, Dr Useful, expansion, expanded (537 Tok + 110 .tui).
   Deliberately excluded, with reasons recorded in the receipt:
   gemini_old (320 programs but only 4 normalized templates, x0 since
   cycle 2), selfdistill (2 degenerate cycle-3 harvest programs),
   shell/Gambas (not Tok; medium is Tok-only), HF/original multi-
   language corpus (same reason).
2. Positions scaled to the bigger pool: 600 steps x batch 8 x seq 128
   = 614,400 token positions (cycle 4 ran 300 steps and diluted
   syn/dr epochs ~3.0 -> ~2.2, primary +0.026 bpc; cycle 4's own
   next-step note was ~450 steps at its pool size, and this pool is
   bigger again). Same arch (r3-wide d204 L2 heads6 ctx256 mlp520 =
   exactly 1,024,000), same Muon+AdamW(beta2=0.95, WD=0.1)+WSD
   recipe, same seed 20261219, from scratch (continued training
   after WSD decay hurt in cycle 3).
3. Dr Useful upweighted x5 -> x8 (cycle-3 dr10 direction, moderated
   because the pool grew): Dr held-out regressed in both cycle 2
   (+0.103) and cycle 4 (+0.050) when new data diluted it.

Weights by author quality/size (unique train BPE tokens in receipt):
claude x4, gemini_new x4, kimi x4 (long multi-function programs,
~645 B/program), deepseek x2 (many tiny spec probes), chatgpt x2
(400 programs but tiny basics ~165 B/program; x4 would let the
smallest programs dominate). Expanded stays x2, syn x5, exp_old x1.

Held-out: every-10th block per author/batch, never trained.
Normalized-hash dedup (comment headers + whitespace stripped) of
every author train block against all existing corpora (train+held),
earlier authors, and its own held-outs; duplicates dropped.

Eval: cycle-2 B and cycle-4 checkpoints scored on all 10 held-outs
(they never saw deepseek/kimi/chatgpt), then cycle 5 on the same
sets. Metrics: primary = mean(synthetic, dr), author_mean =
mean(claude, gemini_new, deepseek, kimi, chatgpt), mean_all10.
Compile: same unconstrained protocol as cycle 2/4 (8 prompts x 2
seeds, temp 0.8, 80 tokens, tokc x86_64) plus cycle-3 constrained
arm C (grammar mask + repair) on the same jobs, reported separately
-- constrained numbers are not comparable to the unconstrained 0/16.

Usage:
  python3 cycle5.py --steps 600 --batch 8 --seq 128
Writes cycle5_receipt.json + weights_medium_cycle5.bin (gitignored)
+ checkpoints/cycle5_all_corpora.npz (gitignored). Nothing pushed;
weights are a candidate, ship decision is Erin's on the receipt.
"""
import argparse, hashlib, json, os, time

import numpy as np

from bpe import BPE, sanitize
from cycle2 import CFG, SEED, TARGET, load_expanded, train_arm
from cycle4 import CLAUDE, EXISTING, GEMINI_BATCHES, blocks_of, norm_hash, \
    split_held
from ladder_train import COMPILE_PROMPTS, compile_rate, load_expansion
from model2 import export2
from stream_train import atomic_json
from train3 import eval_bpc_tokens, load_synthetic
from train4 import load_gemini
from train5 import load_dr

AUTHORS = [
    ("claude", [CLAUDE], 4),
    ("gemini_new", GEMINI_BATCHES, 4),
    ("kimi", ["corpus-tok-kimi/batch1/corpus_tok_kimi_batch1.txt"], 4),
    ("deepseek", ["corpus-tok-deepseek/corpus_tok_deepseek.txt"], 2),
    ("chatgpt", [f"corpus-tok-chatgpt/batch{i}/"
                 f"corpus_tok_chatgpt_batch{i}.txt"
                 for i in range(1, 9)], 2),
]
WEIGHTS = dict(syn=5, dr=8, exp_old=1, expanded=2,
               **{label: w for label, _, w in AUTHORS})
EXCLUDED = dict(
    gemini_old="320 programs / 4 normalized templates, x0 since cycle 2",
    selfdistill="2 degenerate cycle-3 harvest programs, quality filter owed",
    shell_gambas="not Tok; medium is Tok-only",
    hf_original="multi-language; medium is Tok-only",
    deepseek_trap_reject_lib="excluded by deepseek training file (267 ok only)",
    claude_gemini_rejects="must-rejects already excluded from training files")
BASE_CKPTS = dict(cycle2_B="checkpoints/cycle2_B_r2_plus_expanded.npz",
                  cycle4="checkpoints/cycle4_author_mix.npz")


def load_authors():
    """All author train/held blocks, deduped vs existing + each other."""
    seen = set()
    for path in EXISTING:
        seen.update(norm_hash(b) for b in blocks_of(path))
    existing_hashes = len(seen)
    out, counts = {}, {}
    for label, paths, _w in AUTHORS:
        train_all, held_all, per_file = [], [], {}
        for path in paths:
            bs = blocks_of(path)
            tr, he = split_held(bs)
            per_file[os.path.basename(os.path.dirname(path)) or path] = \
                dict(blocks=len(bs), train=len(tr), held=len(he))
            train_all += tr
            held_all += he
        # own held-outs first: a train block duplicating one is leakage
        seen.update(norm_hash(b) for b in held_all)
        kept, dropped = [], 0
        for b in train_all:
            h = norm_hash(b)
            if h in seen:
                dropped += 1
            else:
                seen.add(h)
                kept.append(b)
        join = lambda bs: "".join("\x00" + b for b in bs)
        out[label] = (join(kept), join(held_all))
        counts[label] = dict(
            blocks=sum(v["blocks"] for v in per_file.values()),
            train=len(kept), held=len(held_all), dropped_dup=dropped,
            per_file=per_file)
    counts["_existing_norm_hashes"] = existing_hashes
    print("author corpora", json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk != "per_file"}
         if isinstance(v, dict) else v for k, v in counts.items()}),
        flush=True)
    return out, counts


def pools_and_held(bpe, steps, batch, seq):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, expanded_counts = load_expanded()
    authors, author_counts = load_authors()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = dict(syn=enc(syn_tok + syn_inst), dr=enc(dr_tok + dr_inst),
                 exp_old=enc(exp_train), gem_old=enc(gem_train),
                 expanded=enc(expanded_train),
                 **{label: enc(authors[label][0]) for label, _, _ in AUTHORS})
    pool = np.concatenate([parts[k] for k in WEIGHTS
                           for _ in range(WEIGHTS[k])])
    held_texts = dict(tok_synthetic=syn_held, dr_useful=dr_held,
                      gemini_old=gem_held, expansion=exp_held,
                      expanded=expanded_held,
                      **{label: authors[label][1] for label, _, _ in AUTHORS})
    held = {label: (enc(text), len(sanitize(text)))
            for label, text in held_texts.items()}
    positions = steps * batch * seq
    shares = {k: round(WEIGHTS[k] * len(parts[k]) / len(pool), 4)
              for k in WEIGHTS}
    epochs = {k: round(positions * shares[k] / len(parts[k]), 2)
              for k in WEIGHTS}
    counts = dict(
        unique_tokens={k: int(len(v)) for k, v in parts.items()},
        unique_train_tokens=int(sum(len(parts[k]) for k in WEIGHTS)),
        pool_tokens=int(len(pool)),
        pool_hash=hashlib.sha256(pool.tobytes()).hexdigest()[:16],
        weights=WEIGHTS, shares=shares, est_epochs_at_positions=epochs,
        expanded=expanded_counts, author=author_counts,
        excluded=EXCLUDED,
        held_blocks_note="every-10th block per author/batch, never trained")
    print(json.dumps({k: v for k, v in counts.items()
                      if k not in ("author", "excluded")}, indent=1),
          flush=True)
    return pool, held, counts


def eval_all(p, held):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, CFG, toks, chars)
        out[name] = round(float(bpc), 4)
    out["primary"] = round((out["tok_synthetic"] + out["dr_useful"]) / 2, 4)
    out["author_mean"] = round(float(np.mean(
        [out[label] for label, _, _ in AUTHORS])), 4)
    out["mean_all10"] = round(float(np.mean(
        [out[k] for k in held])), 4)
    return out


def load_ckpt(path):
    z = np.load(path)
    p = {k[2:]: z[k] for k in z.files if k.startswith("p:")}
    assert sum(x.size for x in p.values()) == TARGET
    return p


def constrained_compile(p, bpe):
    """Cycle-3 arm C (mask + repair) on the standard 16 jobs."""
    from cycle3 import generate_batch
    jobs = [(prompt, 100 + pi * 10 + s)
            for pi, prompt in enumerate(COMPILE_PROMPTS) for s in range(2)]
    p32 = {k: x.astype(np.float32) for k, x in p.items()}
    results = generate_batch(p32, CFG, bpe, jobs, "C")
    return dict(compiled=sum(r["compiled"] for r in results),
                n=len(results),
                samples=[dict(prompt=r["prompt"][:40],
                              compiled=r["compiled"],
                              program=r["program"][:300])
                         for r in results[:4]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--receipt", default="cycle5_receipt.json")
    ap.add_argument("--weights", default="weights_medium_cycle5.bin")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--data-only", action="store_true",
                    help="build pool/held-outs and print counts, no train")
    args = ap.parse_args()
    t_start = time.time()
    bpe = BPE.load("bpe512.json")
    pool, held, counts = pools_and_held(bpe, args.steps, args.batch,
                                        args.seq)
    if args.data_only:
        print("data-only: pool", len(pool), "held",
              {k: len(v[0]) for k, v in held.items()})
        return
    bases = {}
    for label, path in BASE_CKPTS.items():
        ev = eval_all(load_ckpt(path), held)
        bases[label] = dict(checkpoint=path, held_bpc=ev)
        print(f"base {label} held_bpc", json.dumps(ev), flush=True)
    p, losses, secs = train_arm("cycle5_all_corpora", pool, args.steps,
                                args.batch, args.seq)
    ev = eval_all(p, held)
    print("cycle5 held_bpc", json.dumps(ev), flush=True)
    rec = dict(pool_tokens=int(len(pool)),
               loss_first10=round(float(np.mean(losses[:10])), 4),
               loss_last10=round(float(np.mean(losses[-10:])), 4),
               train_seconds=round(secs, 1), held_bpc=ev)
    if not args.skip_compile:
        rate, results = compile_rate(p, CFG, bpe)
        rec["compile_rate"] = rate
        rec["compile_n"] = len(results)
        rec["compile_compiled"] = sum(r["compiled"] for r in results)
        rec["compile_samples"] = results[:4]
        print(f"compile unconstrained {rec['compile_compiled']}/"
              f"{len(results)}", flush=True)
        rec["compile_constrained_C"] = constrained_compile(p, bpe)
        print(f"compile constrained C "
              f"{rec['compile_constrained_C']['compiled']}/"
              f"{rec['compile_constrained_C']['n']}", flush=True)
    os.makedirs("checkpoints", exist_ok=True)
    np.savez("checkpoints/cycle5_all_corpora.npz",
             **{("p:" + k): x for k, x in p.items()})
    export2({k: x.astype(np.float64) for k, x in p.items()}, CFG, bpe,
            args.weights)
    deltas = {label: {k: round(ev[k] - bases[label]["held_bpc"][k], 4)
                      for k in ev} for label in bases}
    receipt = dict(
        cycle=5,
        question="all Tok author corpora (claude/gemini-new/kimi/"
                 "deepseek/chatgpt) + 600 steps + dr x8, bundled?",
        seed=SEED, params=TARGET, cfg=CFG,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd, no ema",
        mix="syn5/dr8/exp_old1/gem_old0 + expanded x2 + claude x4 + "
            "gemini_new x4 + kimi x4 + deepseek x2 + chatgpt x2",
        steps=args.steps, batch=args.batch, seq=args.seq,
        token_positions=args.steps * args.batch * args.seq,
        data=counts, bases=bases, arm=rec, delta_bpc_vs_base=deltas,
        weights=args.weights, weights_bytes=os.path.getsize(args.weights),
        weights_sha256=hashlib.sha256(
            open(args.weights, "rb").read()).hexdigest(),
        command=(f"python3 cycle5.py --steps {args.steps} "
                 f"--batch {args.batch} --seq {args.seq}"),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(args.receipt, receipt)
    for label in bases:
        b = bases[label]["held_bpc"]
        print(f"VERDICT vs {label}: primary {b['primary']} -> "
              f"{ev['primary']} ({deltas[label]['primary']:+.4f}); "
              f"author_mean {b['author_mean']} -> {ev['author_mean']} "
              f"({deltas[label]['author_mean']:+.4f}); "
              f"mean_all10 {b['mean_all10']} -> {ev['mean_all10']} "
              f"({deltas[label]['mean_all10']:+.4f})")


if __name__ == "__main__":
    main()
