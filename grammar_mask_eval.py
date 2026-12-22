"""Grammar-mask-v3 constrained-compile eval on cycle-6 weights.

Cheap CPU only, no training, weights read-only. Same 16 jobs as the
cycle-6 unconstrained baseline (8 COMPILE_PROMPTS x seeds
100+10*pi+s, 80 tokens, temp 0.8 / topk40 / topp0.95 / rep1.15,
cycle3.generate_batch sampling algorithm), three generation arms:

  A  unconstrained (paired re-run; cycle6_receipt.json baseline is
     0/16 via float64 generate2/rng.choice -- same prompts/seeds/
     sampler settings, not bit-identical RNG consumption)
  B  grammar_mask_v3 (vocab771) applied per token, no early stop
  C  grammar_mask_v3 + stop when brackets balance (cycle-3 arm C)

Every generated program is compiled raw AND after cycle3.repair
(scaffold: close string/comment/brackets, default ret, stub main),
so mask effect, repair effect, and early-stop effect separate:
A / A+repair / B / B+repair / C-raw / C+repair. Repair is labelled
scaffold, not model skill. tokc x86_64 via cycle3.compile_prog.

Cycle-6 CFG is rope+tied, so cycle3.kv_step (flags=0 only) cannot
run it; generation batches the 2 seeds of each prompt through full
model2.forward (batch2, seq<=~95). Mask latency is timed per call
as shipped (grammar_mask_v3 re-runs cycle3._init_pieces each call).

Usage: python3 grammar_mask_eval.py [--tokens 80]
Writes grammar_mask_v3_receipt.json. LOCAL ONLY, nothing pushed.
"""
import argparse, collections, hashlib, json, re, time

import numpy as np

from cycle3 import compile_prog, repair, scan
from cycle5 import load_ckpt
from cycle6 import CFG, DOC_SEP, MID, PRE, SUF
from cycle7_prep import CKPT6, grammar_mask_v3, load_bpe6
from ladder_train import COMPILE_PROMPTS
from model2 import forward

SPECIALS = (PRE, SUF, MID, DOC_SEP)


def sample_next(logits, ids, rng, temp=0.8):
    """cycle3.generate_batch sampler: rep1.15, temp, topk40, topp.95."""
    lg = logits.astype(np.float64).copy()
    for t in set(ids[-64:]):
        lg[t] = lg[t] / 1.15 if lg[t] > 0 else lg[t] * 1.15
    return lg


def draw(lg, rng, temp=0.8):
    z = lg / max(temp, 1e-6)
    order = np.argsort(-z)
    z[order[40:]] = -1e30
    z = z - z.max()
    e = np.exp(z)
    pr = e / e.sum()
    sp = np.sort(pr)[::-1]
    cum = np.cumsum(sp)
    keep = set(np.argsort(-pr)[:max(1, int((cum < 0.95).sum()) + 1)]
               .tolist())
    pr = np.array([pr[i] if i in keep else 0.0
                   for i in range(len(pr))])
    pr /= pr.sum()
    return min(int(np.searchsorted(np.cumsum(pr), rng.random())),
               len(pr) - 1)


def generate_arm(p, bpe, jobs, arm, n_tokens=80, mask_fn=None):
    """jobs=[(prompt,seed)]; returns per-job dicts + mask timings.

    mask_fn(prefix_text, bpe)->bool[771] injectable for tests;
    defaults to grammar_mask_v3 for arms B/C."""
    if mask_fn is None and arm in "BC":
        mask_fn = grammar_mask_v3
    rows = [dict(prompt=prompt, seed=seed, ids=bpe.encode(prompt),
                 out=[], rng=np.random.default_rng(seed), done=False,
                 fallbacks=0, mask_ms=[], mask_allowed=[],
                 body0=prompt[len("<tok>\n"):])
            for prompt, seed in jobs]
    assert len({r["prompt"] for r in rows}) == 1  # batch = one prompt
    for _ in range(n_tokens):
        if all(r["done"] for r in rows):
            break
        ctx = np.array([r["ids"][-CFG["ctx"]:] for r in rows])
        logits = forward(p, CFG, ctx)[0][:, -1]
        for i, r in enumerate(rows):
            if r["done"]:
                r["ids"].append(r["ids"][-1])  # keep batch rectangular
                continue
            lg = sample_next(logits[i], r["ids"], r["rng"])
            if mask_fn is not None:
                prefix = r["body0"] + bpe.decode(r["out"])
                t0 = time.perf_counter()
                ok = mask_fn(prefix, bpe)
                r["mask_ms"].append((time.perf_counter() - t0) * 1000)
                r["mask_allowed"].append(int(ok.sum()))
                if ok.any():
                    lg = np.where(ok, lg, -1e30)
                else:
                    r["fallbacks"] += 1
            nxt = draw(lg, r["rng"])
            r["ids"].append(nxt)
            r["out"].append(nxt)
            if arm == "C":
                text = bpe.decode(r["out"])
                stack, in_str, _ = scan(r["body0"] + text)
                if not stack and not in_str and "}" in text:
                    r["done"] = True
    out = []
    for r in rows:
        prog = r["body0"] + bpe.decode(r["out"])
        prog = prog.split("\x00")[0].split("<tok>")[0] \
                   .split("<instruction>")[0]
        out.append(dict(
            prompt=r["prompt"], seed=r["seed"], program=prog,
            tokens_generated=len(r["out"]),
            stopped_balanced=bool(r["done"]),
            masked_fallbacks=r["fallbacks"],
            specials_emitted=int(sum(t in SPECIALS for t in r["out"])),
            mask_ms=r["mask_ms"], mask_allowed=r["mask_allowed"]))
    return out


def classify_failure(err):
    """Bucket a tokc error tail; 'compiled' handled by caller."""
    e = err.lower()
    for label, pats in (
            ("undeclared/unknown name",
             (r"undeclared", r"unknown (name|identifier|variable|fn|"
              r"function)", r"undefined", r"not (declared|defined|found)")),
            # semantic type errors name concrete types; bare
            # "expected X, got Y" is tokc's parse error, below
            ("type mismatch",
             (r"no implicit conversion", r"type mismatch",
              r"expected (i64|i32|u8|u64|bool|f64|\[\])",
              r"cannot assign")),
            ("parse/syntax",
             (r"parse", r"syntax", r"unexpected", r"expected",
              r"newline in string", r"unterminated")),
            ("missing main", (r"main",)),
            ("arity/args", (r"argument", r"arity", r"parameter")),
            ("timeout", (r"timeout",))):
        if any(re.search(pat, e) for pat in pats):
            return label
    return "other: " + (err.strip().splitlines() or [""])[-1][:80]


def compile_cell(prog):
    ok, err = compile_prog(prog)
    return dict(compiled=bool(ok),
                failure=None if ok else classify_failure(err),
                err_tail="" if ok else err.strip()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--receipt", default="grammar_mask_v3_receipt.json")
    args = ap.parse_args()
    weights_md5 = hashlib.md5(
        open("weights_medium_cycle6.bin", "rb").read()).hexdigest()
    bpe = load_bpe6()
    p = {k: x.astype(np.float32) for k, x in load_ckpt(CKPT6).items()}
    assert sum(x.size for x in p.values()) == 1_024_000
    jobs = [(prompt, 100 + pi * 10 + s)
            for pi, prompt in enumerate(COMPILE_PROMPTS)
            for s in range(2)]
    arms, all_mask_ms, all_allowed = {}, [], []
    for arm in "ABC":
        t0 = time.time()
        results = []
        for pi, prompt in enumerate(COMPILE_PROMPTS):
            pair = [(prompt, 100 + pi * 10 + s) for s in range(2)]
            results += generate_arm(p, bpe, pair, arm, args.tokens)
        gen_s = time.time() - t0
        t0 = time.time()
        for r in results:
            r["raw"] = compile_cell(r["program"])
            r["repaired_program"] = repair(r["program"])
            r["repair"] = compile_cell(r["repaired_program"])
            all_mask_ms += r.pop("mask_ms")
            all_allowed += r.pop("mask_allowed")
        arms[arm] = dict(
            gen_seconds=round(gen_s, 1),
            compile_seconds=round(time.time() - t0, 1),
            raw_compiled=sum(r["raw"]["compiled"] for r in results),
            repair_compiled=sum(r["repair"]["compiled"]
                                for r in results),
            n=len(results),
            masked_fallbacks=sum(r["masked_fallbacks"] for r in results),
            specials_emitted=sum(r["specials_emitted"] for r in results),
            stopped_balanced=sum(r["stopped_balanced"] for r in results),
            raw_failures=dict(collections.Counter(
                r["raw"]["failure"] for r in results
                if not r["raw"]["compiled"])),
            repair_failures=dict(collections.Counter(
                r["repair"]["failure"] for r in results
                if not r["repair"]["compiled"])),
            results=results)
        print(f"arm {arm}: raw {arms[arm]['raw_compiled']}/16 "
              f"+repair {arms[arm]['repair_compiled']}/16 "
              f"gen {gen_s:.1f}s fallbacks "
              f"{arms[arm]['masked_fallbacks']} specials "
              f"{arms[arm]['specials_emitted']} stopped "
              f"{arms[arm]['stopped_balanced']}", flush=True)
        print(f"  raw failures {arms[arm]['raw_failures']}")
        print(f"  repair failures {arms[arm]['repair_failures']}")
    ms = np.array(all_mask_ms)
    allowed = np.array(all_allowed)
    mask_stats = dict(
        calls=int(len(ms)),
        ms_mean=round(float(ms.mean()), 2),
        ms_median=round(float(np.median(ms)), 2),
        ms_p95=round(float(np.percentile(ms, 95)), 2),
        ms_max=round(float(ms.max()), 2),
        allowed_mean=round(float(allowed.mean()), 1),
        allowed_min=int(allowed.min()),
        allowed_median=float(np.median(allowed)))
    print("mask", json.dumps(mask_stats))
    rec = dict(
        protocol=dict(prompts=COMPILE_PROMPTS, seeds="100+10*pi+s",
                      tokens=args.tokens, temp=0.8, topk=40, topp=0.95,
                      rep_penalty=1.15, checkpoint=CKPT6,
                      weights_md5=weights_md5,
                      baseline_cycle6_receipt="0/16 unconstrained "
                      "(float64 generate2; arm A is the paired re-run)"),
        arms=arms, mask=mask_stats)
    json.dump(rec, open(args.receipt, "w"), indent=1)
    assert hashlib.md5(open("weights_medium_cycle6.bin", "rb")
                       .read()).hexdigest() == weights_md5
    print("wrote", args.receipt, "weights untouched", weights_md5)


if __name__ == "__main__":
    main()
