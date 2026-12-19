"""tok-ai-mini v4: v3 recipe + Gemini Tok corpus at low weight.

Everything from v3 held fixed (see train3.py): tiny preset,
ablation-winner A arch (flags=0), BPE-512, 800 steps, curriculum
code->instruct, old recipe, seed 42, batch 32x128, original
code+instruct with last-4% held-out intact, synthetic Tok corpus
remainder x3 with its every-10th-block holdout intact.

Added: Gemini's 320 template Tok programs
(corpus-tok-gemini/corpus_tok_gemini.txt, 4 families, 320/320
compile-verified) at the low weight its README recommends
(~10-20% of the Tok slice; full weight would make ~56% of Tok
training chars near-duplicates of 4 templates):

- Holdout first, never trained on: every 10th program within each
  family (32 programs, ~6.2k chars) -> Gemini held-out bpc,
  scored for both weights3 and weights4. Caveat: held-out programs
  are the same 4 templates with different constants, so this
  measures template-shape fit, not general Tok ability -- that is
  what the synthetic held-out (diverse programs) is for.
- Train subsample: from the remaining 288, within-family index
  % 5 < 2 -> 128 programs (40 arith / 24 narrow / 32 adt /
  32 slices, ~24.8k chars), x1, code side. Tok slice accounting
  (chars): original Tok ~89.9k (93.6k x 96% train split) +
  synthetic Tok 28.3k x3 = 84.9k + Gemini 24.8k -> Gemini is
  ~12% of the Tok slice, inside the recommended band.

Usage:
  python3 train4.py --baseline-only   # score weights3, no training
  python3 train4.py                   # baseline + train v4 -> weights4.bin
  python3 train4.py --eval weights4.bin
Needs corpus.txt + instruct_mix.txt locally (gitignored, as for v3).
"""
import numpy as np, os, re, sys, time
from bpe import BPE, sanitize
from model2 import make_cfg, flags_of, init_params, export2, load2, generate2
from train2 import eval_bpc, train
from train3 import (REPEAT, STEPS, SEED, PROMPTS, load_original,
                    load_synthetic, eval_bpc_tokens)

GEMINI = "corpus-tok-gemini/corpus_tok_gemini.txt"

def load_gemini():
    text = open(GEMINI).read()
    blocks = [b for b in re.split(r"(?m)(?=^<tok>)", text) if b.strip()]
    fams = {}
    for b in blocks:
        m = re.match(r"<tok>\n// gemini/([^/]+)/", b)
        assert m, b[:80]
        fams.setdefault(m.group(1), []).append(b)
    held, sub = [], []
    for fam, bs in sorted(fams.items()):
        h = [b for i, b in enumerate(bs) if i % 10 == 9]
        s = [b for i, b in enumerate(bs) if i % 10 != 9 and i % 5 < 2]
        held += h; sub += s
        print(f"gemini {fam}: {len(bs)} programs, held {len(h)} "
              f"({sum(len(b) for b in h)} chars), train subsample {len(s)} "
              f"({sum(len(b) for b in s)} chars)")
    print(f"gemini total {len(blocks)} held {len(held)} "
          f"({sum(len(b) for b in held)} chars) train {len(sub)} "
          f"({sum(len(b) for b in sub)} chars) x1")
    train_text = "".join("\x00" + b for b in sub)
    held_text = "".join("\x00" + b for b in held)
    return train_text, held_text

def report(label, p, cfg, bpe, data, syn_held, gem_held):
    obpc, onll = eval_bpc(p, cfg, data)
    tbpc, tnll = eval_bpc_tokens(p, cfg, syn_held[0], syn_held[1])
    gbpc, gnll = eval_bpc_tokens(p, cfg, gem_held[0], gem_held[1])
    print(f"{label}: original held-out bpc {obpc:.3f} (nll/tok {onll:.3f}) | "
          f"Tok synthetic held-out bpc {tbpc:.3f} (nll/tok {tnll:.3f}) | "
          f"Gemini held-out bpc {gbpc:.3f} (nll/tok {gnll:.3f})")
    reps = []
    for prompt in PROMPTS:
        out = generate2(p, cfg, bpe, prompt, 60, 0.8, seed=7)
        words = out[len(prompt):].split()
        rep = 1 - len(set(words)) / max(1, len(words))
        reps.append(rep)
        print(f"--- {label} prompt {prompt!r} repetition {rep:.2f}")
        print(out)
    print(f"{label}: mean repetition {np.mean(reps):.3f}")
    return obpc, tbpc, gbpc, float(np.mean(reps))

def main():
    out = "weights4.bin"
    if "--out" in sys.argv: out = sys.argv[sys.argv.index("--out") + 1]
    assert os.path.basename(out) not in ("weights2.bin", "weights3.bin"), \
        "refusing to overwrite shipped weights"
    steps = STEPS
    if "--steps" in sys.argv: steps = int(sys.argv[sys.argv.index("--steps") + 1])

    bpe = BPE.load("bpe512.json")
    assert bpe.vocab == 512
    data = load_original(bpe)
    syn_tok, syn_inst, syn_held_text = load_synthetic()
    gem_train_text, gem_held_text = load_gemini()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    syn_held = (enc(syn_held_text), len(sanitize(syn_held_text)))
    gem_held = (enc(gem_held_text), len(sanitize(gem_held_text)))
    print(f"Tok synthetic held-out: {len(syn_held[0])} tokens, {syn_held[1]} chars")
    print(f"Gemini held-out: {len(gem_held[0])} tokens, {gem_held[1]} chars")

    if "--eval" in sys.argv:
        path = sys.argv[sys.argv.index("--eval") + 1]
        p, cfg, bpe2 = load2(path)
        print(path, cfg, "flags", flags_of(cfg))
        report(path, p, cfg, bpe2, data, syn_held, gem_held)
        return

    # baseline: shipped weights3 on all three held-out sets
    p3, cfg3, bpe3 = load2("weights3.bin")
    print("weights3 cfg", cfg3, "flags", flags_of(cfg3),
          "params", sum(v.size for v in p3.values()))
    base = report("weights3 (baseline)", p3, cfg3, bpe3, data, syn_held, gem_held)
    if "--baseline-only" in sys.argv:
        return

    cfg = make_cfg("tiny", vocab=bpe.vocab, rope=0, tied=0, act="relu", rms=0)
    assert cfg == cfg3 and flags_of(cfg) == 0, (cfg, cfg3)
    syn_tok_toks, syn_inst_toks = enc(syn_tok), enc(syn_inst)
    gem_toks = enc(gem_train_text)
    data4 = dict(data)
    data4["code"] = np.concatenate([data["code"]] + [syn_tok_toks] * REPEAT
                                   + [gem_toks])
    data4["inst"] = np.concatenate([data["inst"]] + [syn_inst_toks] * REPEAT)
    share_gem_code = len(gem_toks) / len(data4["code"])
    # Tok-slice share in chars: original Tok 93.6k x .96 + synthetic x3 + gemini
    tok_slice = 93616 * 0.96 + len(syn_tok) * REPEAT + len(gem_train_text)
    print(f"gemini {len(gem_toks)} toks x1 -> {share_gem_code:.1%} of code pool, "
          f"~{len(gem_train_text) / tok_slice:.1%} of Tok slice (chars); "
          f"synthetic x{REPEAT} as v3")
    print(cfg, "params", sum(x.size for x in init_params(cfg, np.random.default_rng(0)).values()),
          f"steps {steps} recipe=old curriculum=on seed {SEED}")
    t0 = time.time()
    _, p4 = train(cfg, data4, steps, recipe=False, curriculum=True, seed=SEED)
    print(f"train time {time.time() - t0:.0f}s")
    export2(p4, cfg, bpe, out)
    print(out, os.path.getsize(out), "bytes")
    v4 = report("weights4 (v4)", p4, cfg, bpe, data, syn_held, gem_held)
    print(f"SUMMARY original bpc {base[0]:.3f} -> {v4[0]:.3f} | "
          f"Tok synthetic held-out bpc {base[1]:.3f} -> {v4[1]:.3f} | "
          f"Gemini held-out bpc {base[2]:.3f} -> {v4[2]:.3f} | "
          f"repetition {base[3]:.3f} -> {v4[3]:.3f}")

if __name__ == "__main__":
    main()
