"""Ladder specialists: micro=shell, small=Gambas.

Erin 2026-12-19: teach smallest micro 128k shell scripting;
give 512k small model Gambas Basic (RustyIDE relevance).
Shell eval: held-out bpc + bash -n syntax rate of generated
scripts, compared against Tok micro.  Gambas eval: held-out bpc +
pattern checks (no Gambas compiler in sandbox, honest).
"""
import argparse, json, os, re, subprocess, time

import numpy as np

from bpe import BPE, sanitize
from ladder_train import BATCH, LR, SEQ, cfg_of, params_of, train_phase
from model2 import export2, generate2, init_params, load2
from stream_train import atomic_json
from train3 import eval_bpc_tokens

SPECS = {
    "shell": dict(preset="micro", corpus="corpus-shell/corpus_shell.txt",
                  tag="<sh>", steps=300),
    "gambas": dict(preset="small", corpus="corpus-gambas/corpus_gambas.txt",
                   tag="<gambas>", steps=200),
}
SHELL_PROMPTS = [
    "<sh>\n#!/bin/sh\nfor f in *.txt; do\n  ",
    "<sh>\n#!/bin/bash\nset -euo pipefail\nname=\"${1:-world}\"\n",
    "<sh>\n#!/bin/sh\ncount=0\nwhile read -r line; do\n  ",
    "<sh>\n#!/bin/bash\nif [ -f \"$1\" ]; then\n  ",
]
GAMBAS_PROMPTS = [
    "<gambas>\nPublic Sub Form_Open()\n  ",
    "<gambas>\nPublic Sub Button1_Click()\n  Dim x As Integer\n  ",
    "<gambas>\nPublic Function Total(Limit As Integer) As Integer\n  ",
    "<gambas>\nPublic Sub Form_Open()\n  Dim Names As New String[]\n  ",
]


def load_corpus(spec):
    text = open(spec["corpus"]).read()
    blocks = [b for b in re.split(r"(?m)(?=^" + re.escape(spec["tag"]) + ")",
                                  text) if b.strip()]
    held = [b for i, b in enumerate(blocks) if i % 10 == 9]
    train = [b for i, b in enumerate(blocks) if i % 10 != 9]
    print(f"{spec['corpus']}: blocks {len(blocks)} held {len(held)} "
          f"train {len(train)} chars {len(text)}")
    return ("".join("\x00" + b for b in train),
            "".join("\x00" + b for b in held))


def shell_syntax_rate(p, cfg, bpe, label):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    results = []
    for pi, prompt in enumerate(SHELL_PROMPTS):
        for s in range(4):
            out = generate2(p64, cfg, bpe, prompt, 80, 0.8,
                            seed=200 + pi * 10 + s)
            prog = out[len("<sh>\n"):].split("\x00")[0].split("<sh>")[0]
            r = subprocess.run(["bash", "-n"], input=prog,
                               capture_output=True, text=True, timeout=10)
            results.append(dict(compiled=r.returncode == 0,
                                program=prog[:300]))
    rate = sum(r["compiled"] for r in results) / len(results)
    print(label, "bash -n syntax rate", rate, "/", len(results))
    return rate, results


def gambas_pattern_rate(p, cfg, bpe, label):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    checks = []
    for pi, prompt in enumerate(GAMBAS_PROMPTS):
        for s in range(4):
            out = generate2(p64, cfg, bpe, prompt, 80, 0.8,
                            seed=300 + pi * 10 + s)
            prog = out[len("<gambas>\n"):].split("\x00")[0]
            score = dict(
                has_end=bool(re.search(r"(?m)^End\s*$", prog)),
                has_dim="Dim " in prog or "As " in prog,
                no_tok="fn " not in prog and "!io" not in prog,
                balanced_sub=prog.count("Public Sub") +
                prog.count("Public Function") >= 1)
            checks.append(dict(score=score, program=prog[:300],
                               passed=all(score.values())))
    rate = sum(c["passed"] for c in checks) / len(checks)
    print(label, "gambas pattern pass rate", rate, "/", len(checks),
          "(no compiler in sandbox)")
    return rate, checks


def train_specialist(kind, steps):
    spec = SPECS[kind]
    name = spec["preset"]
    cfg = cfg_of(name)
    bpe = BPE.load("bpe512.json")
    train_text, held_text = load_corpus(spec)
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    pool = enc(train_text)
    held = (enc(held_text), len(sanitize(held_text)))
    rng = np.random.default_rng(20261219)
    p = {k: x.astype(np.float32) for k, x in init_params(cfg, rng).items()}
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    # repeat pool x3 in sampling by training longer; pool is the corpus
    losses, secs = train_phase(p, m, v, cfg, pool, steps, 0, steps,
                               LR[name], BATCH[name], SEQ[name], rng,
                               f"{name}/{kind}-only")
    weights = f"weights_{name}_{kind}.bin"
    export2({k: x.astype(np.float64) for k, x in p.items()}, cfg, bpe, weights)
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    bpc, nll = eval_bpc_tokens(p64, cfg, held[0], held[1])
    rec = dict(kind=kind, preset=name, params=params_of(name), cfg=cfg,
               steps=steps, train_seconds=round(secs, 1),
               loss_first10=round(float(np.mean(losses[:10])), 4),
               loss_last10=round(float(np.mean(losses[-10:])), 4),
               heldout_bpc=round(float(bpc), 4),
               weights=weights, weights_bytes=os.path.getsize(weights))
    if kind == "shell":
        rate, results = shell_syntax_rate(p, cfg, bpe, "micro/shell")
        rec["syntax_rate"] = rate
        rec["syntax_samples"] = results[:4]
        # compare: Tok micro on shell held-out + syntax
        if os.path.exists("weights_ladder_micro_tok.bin"):
            tp, tcfg, _ = load2("weights_ladder_micro_tok.bin")
            tbpc, _ = eval_bpc_tokens(tp, tcfg, held[0], held[1])
            trate, _ = shell_syntax_rate(tp, tcfg, bpe, "micro/tok on shell")
            rec["tok_micro_compare"] = dict(
                shell_heldout_bpc=round(float(tbpc), 4), syntax_rate=trate)
    else:
        rate, checks = gambas_pattern_rate(p, cfg, bpe, "small/gambas")
        rec["pattern_rate"] = rate
        rec["pattern_samples"] = checks[:4]
        rec["rustyide_note"] = ("RustyIDE targets Gambas designer/tools "
                                "parity (FMain.form + FMain.class); this "
                                "small Gambas model is a codegen/"
                                "completion seed for that lane.")
    prompt = (SHELL_PROMPTS if kind == "shell" else GAMBAS_PROMPTS)[0]
    rec["sample"] = generate2(p64, cfg, bpe, prompt, 80, 0.8, seed=7)
    atomic_json(f"specialist_{kind}.json", rec)
    print(json.dumps({k: rec[k] for k in
                      ("kind", "preset", "params", "steps", "heldout_bpc")}))
    print(rec["sample"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=list(SPECS), required=True)
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args()
    train_specialist(args.train, args.steps or SPECS[args.train]["steps"])


if __name__ == "__main__":
    main()
