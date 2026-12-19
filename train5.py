"""tok-ai-mini v5: v4 recipe + Dr Useful Tok corpus full weight.

Everything from v4 held fixed: tiny preset, flags=0, BPE-512,
800 steps, curriculum code->instruct, old recipe, seed 42,
original + synthetic-x3 + Gemini low-weight mix, all existing
holdouts intact (original last-4%, synthetic every-10th,
Gemini every-10th-per-family).

Added: Dr Useful's Tok corpus (corpus-tok-dr-useful/, 105 programs
+ 30 instruct pairs, all compile-verified, 105/105 unique
templates) at full weight x3 like the synthetic corpus, per its
README recommendation. Whole-block holdout first, never trained:
every 10th block -> Dr Useful held-out bpc scored for weights4
and weights5. Remaining blocks: <tok> -> code side x3,
<instruction> -> instruct side x3.

Clubhouse task t-4fec44379b9b, lane tok-ai-model, base 41c3521.

Usage:
  python3 train5.py --baseline-only
  python3 train5.py                  # -> weights5.bin
  python3 train5.py --eval weights5.bin
"""
import numpy as np, os, re, sys, time
from bpe import BPE, sanitize
from model2 import make_cfg, flags_of, init_params, export2, load2, generate2
from train2 import eval_bpc, train
from train3 import (REPEAT, STEPS, SEED, PROMPTS, load_original,
                    load_synthetic, eval_bpc_tokens)
from train4 import load_gemini

DR = "corpus-tok-dr-useful/corpus_tok_dr_useful.txt"

def load_dr():
    text = open(DR).read()
    blocks = [b for b in re.split(r"(?m)(?=^<(?:tok|instruction)>)", text) if b.strip()]
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    tb = [b for i, b in enumerate(blocks) if i % 10 != 9]
    tok = "".join("\x00" + b for b in tb if b.startswith("<tok>"))
    inst = "".join("\x00" + b for b in tb if b.startswith("<instruction>"))
    held_text = "".join("\x00" + b for b in held)
    print(f"dr-useful blocks {len(blocks)} held {len(held)} "
          f"({sum(len(b) for b in held)} chars) train {len(tb)} "
          f"({sum(len(b) for b in tb)} chars) x{REPEAT}")
    return tok, inst, held_text

def report(label, p, cfg, bpe, data, syn_held, gem_held, dr_held):
    obpc, onll = eval_bpc(p, cfg, data)
    tbpc, tnll = eval_bpc_tokens(p, cfg, syn_held[0], syn_held[1])
    gbpc, gnll = eval_bpc_tokens(p, cfg, gem_held[0], gem_held[1])
    dbpc, dnll = eval_bpc_tokens(p, cfg, dr_held[0], dr_held[1])
    print(f"{label}: original held-out bpc {obpc:.3f} | Tok synthetic "
          f"held-out bpc {tbpc:.3f} | Gemini held-out bpc {gbpc:.3f} | "
          f"Dr Useful held-out bpc {dbpc:.3f}")
    reps = []
    for prompt in PROMPTS:
        out = generate2(p, cfg, bpe, prompt, 60, 0.8, seed=7)
        words = out[len(prompt):].split()
        rep = 1 - len(set(words)) / max(1, len(words))
        reps.append(rep)
        print(f"--- {label} prompt {prompt!r} repetition {rep:.2f}")
        print(out)
    print(f"{label}: mean repetition {np.mean(reps):.3f}")
    return obpc, tbpc, gbpc, dbpc, float(np.mean(reps))

def main():
    out = "weights5.bin"
    if "--out" in sys.argv: out = sys.argv[sys.argv.index("--out") + 1]
    assert os.path.basename(out) not in ("weights2.bin", "weights3.bin", "weights4.bin")
    steps = STEPS
    if "--steps" in sys.argv: steps = int(sys.argv[sys.argv.index("--steps") + 1])
    bpe = BPE.load("bpe512.json"); assert bpe.vocab == 512
    data = load_original(bpe)
    syn_tok, syn_inst, syn_held_text = load_synthetic()
    gem_train_text, gem_held_text = load_gemini()
    dr_tok, dr_inst, dr_held_text = load_dr()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    syn_held = (enc(syn_held_text), len(sanitize(syn_held_text)))
    gem_held = (enc(gem_held_text), len(sanitize(gem_held_text)))
    dr_held = (enc(dr_held_text), len(sanitize(dr_held_text)))
    if "--eval" in sys.argv:
        path = sys.argv[sys.argv.index("--eval") + 1]
        p, cfg, bpe2 = load2(path)
        report(path, p, cfg, bpe2, data, syn_held, gem_held, dr_held); return
    p4, cfg4, bpe4 = load2("weights4.bin")
    print("weights4 cfg", cfg4, "flags", flags_of(cfg4),
          "params", sum(v.size for v in p4.values()))
    base = report("weights4 (baseline)", p4, cfg4, bpe4, data, syn_held, gem_held, dr_held)
    if "--baseline-only" in sys.argv: return
    cfg = make_cfg("tiny", vocab=bpe.vocab, rope=0, tied=0, act="relu", rms=0)
    assert cfg == cfg4 and flags_of(cfg) == 0
    data5 = dict(data)
    data5["code"] = np.concatenate([data["code"]] + [enc(syn_tok)] * REPEAT
                                   + [enc(gem_train_text)] + [enc(dr_tok)] * REPEAT)
    data5["inst"] = np.concatenate([data["inst"]] + [enc(syn_inst)] * REPEAT
                                   + [enc(dr_inst)] * REPEAT)
    print(f"dr-useful code {len(dr_tok)} chars x{REPEAT}, inst {len(dr_inst)} chars x{REPEAT}; "
          f"code pool {len(data5['code'])} toks, inst pool {len(data5['inst'])} toks")
    print(cfg, f"steps {steps} recipe=old curriculum=on seed {SEED}")
    t0 = time.time()
    _, p5 = train(cfg, data5, steps, recipe=False, curriculum=True, seed=SEED)
    print(f"train time {time.time() - t0:.0f}s")
    export2(p5, cfg, bpe, out); print(out, os.path.getsize(out), "bytes")
    v5 = report("weights5 (v5)", p5, cfg, bpe, data, syn_held, gem_held, dr_held)
    print(f"SUMMARY original bpc {base[0]:.3f} -> {v5[0]:.3f} | Tok synthetic "
          f"{base[1]:.3f} -> {v5[1]:.3f} | Gemini {base[2]:.3f} -> {v5[2]:.3f} | "
          f"Dr Useful {base[3]:.3f} -> {v5[3]:.3f} | repetition {base[4]:.3f} -> {v5[4]:.3f}")

if __name__ == "__main__":
    main()
