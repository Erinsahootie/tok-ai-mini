"""Cycle 4: wire Claude + Gemini author corpora into the trainer mix.

Single-change A/B vs cycle-2 arm B (primary 2.0418 bpc, compile 0/16;
cycle 3 kept those weights). Everything else identical: r3-wide arch
(d204 L2 heads6 ctx256 mlp520 = exactly 1,024,000), Muon+AdamW
(beta2=0.95, WD=0.1)+WSD, no EMA, seed 20261219, 300 steps x batch 8
x seq 128 = 307,200 token positions, pool B = syn5/dr5/exp_old1/
gem_old0 + expanded x2. The only change is the added author corpora:

  Claude   corpus-tok-claude/corpus_tok_claude.txt
           150 <tok> blocks (159 programs; batch2 must-rejects
           139-147 already excluded from the training file)
  Gemini   corpus-tok-gemini/batch{3..7}/corpus_tok_gemini_batchN.txt
           165 <tok> blocks (200 programs ids 148-347; 35
           must-rejects already excluded from the training files)

Held-out: every-10th block, per author (Claude) / per batch (Gemini,
so every batch is represented) -- same convention as syn/dr/expanded.
Held-out blocks never enter the pool. Dedup: normalized-hash (comment
headers + whitespace stripped) within each author corpus, across the
two, and against every corpus already in pool B; duplicates dropped
from train (measured 0 at wiring time; asserted in the receipt).
Existing pool-B corpora are left byte-identical for comparability
(expanded still carries its 3 internal near-dup blocks, noted).

Weights x4 each: new unique train tokens ~46k BPE (Claude ~25k +
Gemini-new ~21k) vs pool B 509,754. x4 -> ~26% of the cycle-4 pool,
~1.9 epochs over the new unique data at 307k positions, while syn/dr
ease from ~3.0 to ~2.2 epochs and expanded x2 from 1.2 to ~0.9.
Rationale: diverse compile-verified author programs are the scarcest
input (data is binding); x4 makes them a quarter of training without
letting two authors dominate, and stays under the ~4-epoch
nearly-free repeat regime. Old Gemini template corpus stays x0
(4 templates); the new batches are diverse corner-case programs.
Cycle-3's dr-upweight direction is deliberately NOT folded in here:
one change at a time, so the delta vs 2.0418 is attributable.

Before/after: the cycle-2 B checkpoint is scored on all held-outs
(including the new Claude/Gemini-new ones it never trained on), then
the cycle-4 model on the same sets. Compile rate: same protocol as
cycle 2/3 (8 prompts x 2 seeds, temp 0.8, 80 tokens, unconstrained,
tokc x86_64). Base compile 0/16 is the recorded cycle-2/3 number.

Usage:
  python3 cycle4.py --steps 300 --batch 8 --seq 128
Writes cycle4_receipt.json + weights_medium_cycle4.bin (gitignored)
+ checkpoints/cycle4_author_mix.npz (gitignored).
"""
import argparse, hashlib, json, os, re, time

import numpy as np

from bpe import BPE, sanitize
from cycle2 import CFG, SEED, TARGET, load_expanded, train_arm
from ladder_train import compile_rate, load_expansion
from model2 import export2
from stream_train import atomic_json
from train3 import eval_bpc_tokens, load_synthetic
from train4 import load_gemini
from train5 import load_dr

CLAUDE = "corpus-tok-claude/corpus_tok_claude.txt"
GEMINI_BATCHES = [f"corpus-tok-gemini/batch{i}/corpus_tok_gemini_batch{i}.txt"
                  for i in range(3, 8)]
EXISTING = ["corpus-tok-synthetic/corpus_tok_synthetic.txt",
            "corpus-tok-dr-useful/corpus_tok_dr_useful.txt",
            "corpus-tok-expansion/corpus_tok_expansion.txt",
            "corpus-tok-gemini/corpus_tok_gemini.txt",
            "corpus-tok-expanded/corpus_tok_expanded.txt"]
AUTHOR_WEIGHT = 4
BASE_CKPT = "checkpoints/cycle2_B_r2_plus_expanded.npz"
BASE_PRIMARY_BPC = 2.0418   # cycle2_receipt.json arm B; cycle 3 kept it
BASE_COMPILE = "0/16"       # cycle 2 arm B and cycle 3 arm A


def blocks_of(path):
    text = open(path).read()
    return [b for b in re.split(r"(?m)(?=^<(?:tok|tui|instruction)>)", text)
            if b.strip()]


def norm_hash(block):
    lines = [l.strip() for l in block.splitlines()
             if l.strip() and not l.strip().startswith("//")
             and l.strip() not in ("<tok>", "<tui>", "<instruction>")]
    return hashlib.sha256(" ".join(lines).encode()).hexdigest()


def split_held(blocks):
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    train = [b for i, b in enumerate(blocks) if i % 10 != 9]
    return train, held


def load_author():
    """Claude + Gemini-new train/held blocks, deduped vs pool B."""
    existing = set()
    for path in EXISTING:
        existing.update(norm_hash(b) for b in blocks_of(path))
    claude_blocks = blocks_of(CLAUDE)
    claude_train, claude_held = split_held(claude_blocks)
    gem_train, gem_held, per_batch = [], [], {}
    for path in GEMINI_BATCHES:
        bs = blocks_of(path)
        tr, he = split_held(bs)
        per_batch[os.path.basename(os.path.dirname(path))] = dict(
            blocks=len(bs), train=len(tr), held=len(he))
        gem_train += tr
        gem_held += he
    seen, dropped = set(existing), dict(claude=0, gemini_new=0)
    kept = {}
    for label, train in (("claude", claude_train),
                         ("gemini_new", gem_train)):
        out = []
        for b in train:
            h = norm_hash(b)
            if h in seen:
                dropped[label] += 1
            else:
                seen.add(h)
                out.append(b)
        kept[label] = out
    counts = dict(
        claude=dict(blocks=len(claude_blocks), train=len(kept["claude"]),
                    held=len(claude_held), dropped_dup=dropped["claude"]),
        gemini_new=dict(blocks=sum(v["blocks"] for v in per_batch.values()),
                        train=len(kept["gemini_new"]),
                        held=len(gem_held),
                        dropped_dup=dropped["gemini_new"],
                        per_batch=per_batch),
        existing_norm_hashes=len(existing))
    print("author corpora", json.dumps(counts), flush=True)
    join = lambda bs: "".join("\x00" + b for b in bs)
    return (join(kept["claude"]), join(claude_held),
            join(kept["gemini_new"]), join(gem_held), counts)


def pools_and_held(bpe):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, expanded_counts = load_expanded()
    claude_train, claude_held, gemnew_train, gemnew_held, author = \
        load_author()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = dict(syn=enc(syn_tok + syn_inst), dr=enc(dr_tok + dr_inst),
                 exp_old=enc(exp_train), gem_old=enc(gem_train),
                 expanded=enc(expanded_train), claude=enc(claude_train),
                 gemini_new=enc(gemnew_train))
    pool_b = np.concatenate([parts["syn"]] * 5 + [parts["dr"]] * 5 +
                            [parts["exp_old"]] +
                            [parts["expanded"]] * 2)  # cycle-2 arm B
    pool = np.concatenate([pool_b] + [parts["claude"]] * AUTHOR_WEIGHT +
                          [parts["gemini_new"]] * AUTHOR_WEIGHT)
    held = {}
    for label, text in (("tok_synthetic", syn_held), ("dr_useful", dr_held),
                        ("gemini_old", gem_held), ("expansion", exp_held),
                        ("expanded", expanded_held),
                        ("claude", claude_held),
                        ("gemini_new", gemnew_held)):
        held[label] = (enc(text), len(sanitize(text)))
    shares = {k: round(w * len(parts[k]) / len(pool), 4) for k, w in
              (("syn", 5), ("dr", 5), ("exp_old", 1), ("expanded", 2),
               ("claude", AUTHOR_WEIGHT), ("gemini_new", AUTHOR_WEIGHT))}
    counts = dict(
        unique_tokens={k: int(len(v)) for k, v in parts.items()},
        pool_b_tokens=int(len(pool_b)),
        pool_b_hash=hashlib.sha256(pool_b.tobytes()).hexdigest()[:16],
        pool_tokens=int(len(pool)),
        pool_hash=hashlib.sha256(pool.tobytes()).hexdigest()[:16],
        shares=shares, expanded=expanded_counts, author=author,
        author_weight=AUTHOR_WEIGHT,
        held_blocks_note="every-10th block per author/batch, never trained")
    print(json.dumps(counts, indent=1), flush=True)
    return pool, held, counts


def eval_all(p, held):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, CFG, toks, chars)
        out[name] = round(float(bpc), 4)
    out["primary"] = round((out["tok_synthetic"] + out["dr_useful"]) / 2, 4)
    out["author_mean"] = round((out["claude"] + out["gemini_new"]) / 2, 4)
    out["mean_all7"] = round(float(np.mean(
        [out[k] for k in ("tok_synthetic", "dr_useful", "gemini_old",
                          "expansion", "expanded", "claude",
                          "gemini_new")])), 4)
    return out


def load_base():
    z = np.load(BASE_CKPT)
    return {k[2:]: z[k] for k in z.files if k.startswith("p:")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--receipt", default="cycle4_receipt.json")
    ap.add_argument("--weights", default="weights_medium_cycle4.bin")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--data-only", action="store_true",
                    help="build pool/held-outs and print counts, no train")
    args = ap.parse_args()
    t_start = time.time()
    bpe = BPE.load("bpe512.json")
    pool, held, counts = pools_and_held(bpe)
    if args.data_only:
        print("data-only: pool", len(pool), "held",
              {k: len(v[0]) for k, v in held.items()})
        return
    base = load_base()
    assert sum(x.size for x in base.values()) == TARGET
    base_ev = eval_all(base, held)
    print("base cycle2_B held_bpc", json.dumps(base_ev), flush=True)
    p, losses, secs = train_arm("cycle4_author_mix", pool, args.steps,
                                args.batch, args.seq)
    ev = eval_all(p, held)
    print("cycle4 held_bpc", json.dumps(ev), flush=True)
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
        print(f"compile {rec['compile_compiled']}/{len(results)}",
              flush=True)
    os.makedirs("checkpoints", exist_ok=True)
    np.savez("checkpoints/cycle4_author_mix.npz",
             **{("p:" + k): x for k, x in p.items()})
    export2({k: x.astype(np.float64) for k, x in p.items()}, CFG, bpe,
            args.weights)
    deltas = {k: round(ev[k] - base_ev[k], 4) for k in ev}
    receipt = dict(
        cycle=4,
        question="Claude x4 + Gemini-new (batches 3-7) x4 added to "
                 "cycle-2 arm B pool?",
        seed=SEED, params=TARGET, cfg=CFG,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd, no ema",
        mix="syn5/dr5/exp_old1/gem_old0 + expanded x2 + claude x4 + "
            "gemini_new x4",
        steps=args.steps, batch=args.batch, seq=args.seq,
        token_positions=args.steps * args.batch * args.seq,
        data=counts,
        base=dict(checkpoint=BASE_CKPT, held_bpc=base_ev,
                  primary_recorded_cycle2=BASE_PRIMARY_BPC,
                  compile_recorded=BASE_COMPILE),
        arm=rec, delta_bpc_vs_base=deltas,
        weights=args.weights, weights_bytes=os.path.getsize(args.weights),
        weights_sha256=hashlib.sha256(
            open(args.weights, "rb").read()).hexdigest(),
        command=(f"python3 cycle4.py --steps {args.steps} "
                 f"--batch {args.batch} --seq {args.seq}"),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(args.receipt, receipt)
    print(f"VERDICT primary base {base_ev['primary']} -> cycle4 "
          f"{ev['primary']} (delta {deltas['primary']:+.4f}); "
          f"author_mean {base_ev['author_mean']} -> {ev['author_mean']} "
          f"(delta {deltas['author_mean']:+.4f}); "
          f"mean_all7 {base_ev['mean_all7']} -> {ev['mean_all7']} "
          f"(delta {deltas['mean_all7']:+.4f})")


if __name__ == "__main__":
    main()
