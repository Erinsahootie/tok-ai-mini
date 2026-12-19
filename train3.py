"""tok-ai-mini v3: shipped v2 recipe + synthetic Tok corpus.

Replicates the shipped weights2.bin config exactly (see train_final.log):
tiny preset, ablation-winner A arch (flags=0: ReLU, learned pos, untied,
LayerNorm), existing BPE-512 (bpe512.json), 800 steps, curriculum
code->instruct, OLD recipe (recipe=False: no dropout/label-smooth/EMA/
warmup/clip/AdamW), seed 42, batch 32x128. NOTE: train2.py main()
defaults (base preset, trick recipe) are NOT the shipped weights.

Data: original code+instruct training portions with the original
held-out split intact (last 4% of each, never trained on, same
doc-separator + dedup transforms as train2.prep), plus the synthetic
Tok corpus (corpus-tok-synthetic/corpus_tok_synthetic.txt, written
after weights2 was trained):

- Whole-program holdout: every 10th block (index % 10 == 9) of the
  157 blocks (127 <tok> + 30 <instruction>) is held out: 15 blocks
  (12 Tok programs + 3 instruct pairs, ~3.5k chars), never trained on.
  Deterministic, spread across categories by file order. Caveat: the
  corpus contains near-duplicate concepts across standalone/instruct
  (e.g. is_sorted vs an instruct sorted-check), so Tok held-out bpc
  is somewhat optimistic -- equally for v2 and v3.
- Remaining 142 blocks: <tok> blocks join the code side, instruct
  pairs join the instruct side, each repeated REPEAT=3 times.
  Synthetic train text is ~35k chars vs ~1.1M original, so x1 would
  be ~3% of the pool and barely register in 800 steps; x3 makes it
  ~10% of sampled tokens (curriculum-weighted) and roughly doubles
  Tok exposure (Tok was ~16% of the original code corpus), while
  keeping synthetic epochs (~16 passes over unique synthetic tokens)
  from ballooning into pure memorisation at x4+ (~21).

Usage:
  python3 train3.py --baseline-only   # score weights2.bin, no training
  python3 train3.py                   # baseline + train v3 -> weights3.bin
  python3 train3.py --eval weights3.bin
Needs corpus.txt + instruct_mix.txt locally (gitignored, as for train2).
"""
import numpy as np, os, re, sys, time
from bpe import BPE, sanitize
from model2 import make_cfg, flags_of, init_params, forward, export2, load2, generate2
from train2 import dedup_blocks, eval_bpc, train

REPEAT = 3
STEPS = 800
SEED = 42
SYNTH = "corpus-tok-synthetic/corpus_tok_synthetic.txt"
PROMPTS = [
    "<tok>\nfn fib(n:i64) -> i64 {\n  ",
    "<instruction>Write a Tok function that squares a number.<response>\n```tok\n",
    "<tok>\nfn main() !io {\n  ",
]

def load_original(bpe):
    """Same transforms/split as train2.prep, minus the npz cache file."""
    code = open("corpus.txt", errors="ignore").read()
    inst = open("instruct_mix.txt", errors="ignore").read()
    code = re.sub(r"\n(<(tok|python|js|rust|c|asm|html|css|sh|md|sql|json|yaml)>)",
                  lambda m: "\x00" + m.group(1), code)
    inst = inst.replace("<instruction>", "\x00<instruction>")
    code, r1 = dedup_blocks(code); inst, r2 = dedup_blocks(inst)
    print(f"dedup removed code {r1} instruct {r2} chars")
    hc, hi = code[int(len(code) * .96):], inst[int(len(inst) * .96):]
    code, inst = code[:int(len(code) * .96)], inst[:int(len(inst) * .96)]
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    data = dict(code=enc(code), inst=enc(inst), held_code=enc(hc), held_inst=enc(hi),
                held_chars=len(sanitize(hc)) + len(sanitize(hi)))
    for k in ("code", "inst", "held_code", "held_inst"):
        print(k, len(data[k]), "tokens")
    return data

def load_synthetic():
    text = open(SYNTH).read()
    blocks = [b for b in re.split(r"(?m)(?=^<(?:tok|instruction)>)", text) if b.strip()]
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    train_blocks = [b for i, b in enumerate(blocks) if i % 10 != 9]
    def name(b):
        m = re.match(r"<tok>\n// (\S+)", b)
        return m.group(1) if m else b.split("<response>")[0]
    print(f"synthetic blocks {len(blocks)} held {len(held)} "
          f"({sum(len(b) for b in held)} chars) train {len(train_blocks)} "
          f"({sum(len(b) for b in train_blocks)} chars)")
    print("held-out:", ", ".join(name(b) for b in held))
    # doc separator before each block, mirroring train2.prep
    tok = "".join("\x00" + b for b in train_blocks if b.startswith("<tok>"))
    inst = "".join("\x00" + b for b in train_blocks if b.startswith("<instruction>"))
    held_text = "".join("\x00" + b for b in held)
    return tok, inst, held_text

def eval_bpc_tokens(p, cfg, toks, chars):
    """Same non-overlapping-window bpc as train2.eval_bpc, one stream."""
    tot_loss, tot_tok = 0.0, 0
    T = cfg["ctx"]
    for s in range(0, len(toks) - T - 1, T):
        idx = toks[s:s + T][None]; tgt = toks[s + 1:s + T + 1][None]
        loss, _ = forward(p, cfg, idx, tgt)
        tot_loss += float(loss) * T; tot_tok += T
    return (tot_loss / tot_tok) / np.log(2) * (tot_tok / chars), tot_loss / tot_tok

def report(label, p, cfg, bpe, data, held_toks, held_chars):
    obpc, onll = eval_bpc(p, cfg, data)
    tbpc, tnll = eval_bpc_tokens(p, cfg, held_toks, held_chars)
    print(f"{label}: original held-out bpc {obpc:.3f} (nll/tok {onll:.3f}) | "
          f"Tok synthetic held-out bpc {tbpc:.3f} (nll/tok {tnll:.3f})")
    reps = []
    for prompt in PROMPTS:
        out = generate2(p, cfg, bpe, prompt, 60, 0.8, seed=7)
        words = out[len(prompt):].split()
        rep = 1 - len(set(words)) / max(1, len(words))
        reps.append(rep)
        print(f"--- {label} prompt {prompt!r} repetition {rep:.2f}")
        print(out)
    print(f"{label}: mean repetition {np.mean(reps):.3f}")
    return obpc, tbpc, float(np.mean(reps))

def main():
    out = "weights3.bin"
    if "--out" in sys.argv: out = sys.argv[sys.argv.index("--out") + 1]
    assert os.path.basename(out) != "weights2.bin", "refusing to overwrite weights2.bin"
    repeat = REPEAT
    if "--repeat" in sys.argv: repeat = int(sys.argv[sys.argv.index("--repeat") + 1])
    steps = STEPS
    if "--steps" in sys.argv: steps = int(sys.argv[sys.argv.index("--steps") + 1])

    bpe = BPE.load("bpe512.json")
    assert bpe.vocab == 512
    data = load_original(bpe)
    syn_tok, syn_inst, held_text = load_synthetic()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    held_toks, held_chars = enc(held_text), len(sanitize(held_text))
    print(f"Tok held-out: {len(held_toks)} tokens, {held_chars} chars")

    if "--eval" in sys.argv:
        path = sys.argv[sys.argv.index("--eval") + 1]
        p, cfg, bpe2 = load2(path)
        print(path, cfg, "flags", flags_of(cfg))
        report(path, p, cfg, bpe2, data, held_toks, held_chars)
        return

    # baseline: shipped weights2 on both held-out sets
    p2, cfg2, bpe2 = load2("weights2.bin")
    print("weights2 cfg", cfg2, "flags", flags_of(cfg2),
          "params", sum(v.size for v in p2.values()))
    base = report("weights2 (baseline)", p2, cfg2, bpe2, data, held_toks, held_chars)
    if "--baseline-only" in sys.argv:
        return

    cfg = make_cfg("tiny", vocab=bpe.vocab, rope=0, tied=0, act="relu", rms=0)
    assert cfg == cfg2 and flags_of(cfg) == 0, (cfg, cfg2)
    syn_tok_toks, syn_inst_toks = enc(syn_tok), enc(syn_inst)
    data3 = dict(data)
    data3["code"] = np.concatenate([data["code"]] + [syn_tok_toks] * repeat)
    data3["inst"] = np.concatenate([data["inst"]] + [syn_inst_toks] * repeat)
    # curriculum-weighted sampled share: code side 0.6*.85+0.4*.45=.69, inst .31
    share_code = repeat * len(syn_tok_toks) / len(data3["code"])
    share_inst = repeat * len(syn_inst_toks) / len(data3["inst"])
    print(f"synthetic x{repeat}: tok {len(syn_tok_toks)} toks -> {share_code:.1%} of code pool; "
          f"instruct {len(syn_inst_toks)} toks -> {share_inst:.1%} of instruct pool; "
          f"~{0.69 * share_code + 0.31 * share_inst:.1%} of sampled tokens")
    print(cfg, "params", sum(x.size for x in init_params(cfg, np.random.default_rng(0)).values()),
          f"steps {steps} recipe=old curriculum=on seed {SEED}")
    t0 = time.time()
    _, p3 = train(cfg, data3, steps, recipe=False, curriculum=True, seed=SEED)
    print(f"train time {time.time() - t0:.0f}s")
    export2(p3, cfg, bpe, out)
    print(out, os.path.getsize(out), "bytes")
    v3 = report("weights3 (v3)", p3, cfg, bpe, data, held_toks, held_chars)
    print(f"SUMMARY original bpc {base[0]:.3f} -> {v3[0]:.3f} | "
          f"Tok held-out bpc {base[1]:.3f} -> {v3[1]:.3f} | "
          f"repetition {base[2]:.3f} -> {v3[2]:.3f}")

if __name__ == "__main__":
    main()
