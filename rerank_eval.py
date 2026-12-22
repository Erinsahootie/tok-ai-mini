"""Parser-mask-v4 arm + generate-k compile reranking (cycle-6 weights).

Cheap CPU, no training, weights read-only, LOCAL ONLY.

One generation pool serves both questions, same protocol as
grammar_mask_eval (8 COMPILE_PROMPTS, 80 tokens, temp 0.8/topk40/
topp0.95/rep1.15, tokc x86_64, stop-when-balanced):

  D arm (mask v4 vs v3): candidates 0-1 per prompt use the paired
    seeds 100+10*pi+s, exactly arm C's jobs but grammar_mask_v4
    instead of v3. Compare vs receipt arms A/B/C (0/16, 0/16,
    0/16 raw / 1/16 +repair).
  Generate-k rerank: k=8 candidates per prompt = the 2 paired
    seeds + 5 extra sampled seeds (300+10*pi+s) + 1 greedy
    (argmax of masked logits), all under v4+stop. Selections:
      first          candidate 0 (single-sample baseline)
      greedy         the greedy candidate
      model_score    max mean model logprob/token (no verifier;
                     logprob from unmasked logits, chosen tokens)
      oracle_raw     among raw-compiling candidates max score,
                     else model_score pick (compile verifier)
      oracle_repair  same with scaffold-repair compile (labelled
                     scaffold, not model skill)
      pass@k         any candidate compiles (oracle ceiling)
    Oracle selections use tokc at selection time: they measure
    what a compile verifier buys, not what the model does alone.
    Model-score is the deployable-without-verifier arm; in the IDE
    tokc is available, so oracle is deployable there too, at k
    compiles of latency.

Every candidate compiled raw and after cycle3.repair. Mask
latency/allowed-counts timed per call for v4, with v3 allowed
count on the same prefixes for paired selectivity.

Usage: python3 rerank_eval.py [--k 8] [--tokens 80] [--prompts 8]
Writes rerank_v4_receipt.json.
"""
import argparse, collections, hashlib, json, time

import numpy as np

from cycle3 import repair, scan
from cycle5 import load_ckpt
from cycle6 import CFG, DOC_SEP, MID, PRE, SUF
from cycle7_prep import CKPT6, grammar_mask_v3, load_bpe6
from grammar_mask_eval import compile_cell, draw, sample_next
from ladder_train import COMPILE_PROMPTS
from model2 import forward
from parser_mask_v4 import grammar_mask_v4

SPECIALS = (PRE, SUF, MID, DOC_SEP)


def generate_pool(p, bpe, prompt, pi, k=8, n_tokens=80):
    """k candidates for one prompt, batched. Row layout:
    0-1 paired seeds, 2..k-2 extra seeds, k-1 greedy."""
    rows = []
    for j in range(k):
        greedy = j == k - 1
        seed = None if greedy else (100 + pi * 10 + j if j < 2
                                    else 300 + pi * 10 + (j - 2))
        rows.append(dict(
            kind="greedy" if greedy else
                 ("paired" if j < 2 else "extra"),
            seed=seed, ids=bpe.encode(prompt), out=[],
            rng=np.random.default_rng(seed or 0), done=False,
            fallbacks=0, mask_ms=[], mask_allowed=[],
            v3_allowed=[], logprob=0.0,
            body0=prompt[len("<tok>\n"):]))
    for _ in range(n_tokens):
        if all(r["done"] for r in rows):
            break
        ctx = np.array([r["ids"][-CFG["ctx"]:] for r in rows])
        logits = forward(p, CFG, ctx)[0][:, -1]
        for i, r in enumerate(rows):
            if r["done"]:
                r["ids"].append(r["ids"][-1])
                continue
            raw = logits[i].astype(np.float64)
            lg = sample_next(raw, r["ids"], r["rng"])
            prefix = r["body0"] + bpe.decode(r["out"])
            t0 = time.perf_counter()
            ok = grammar_mask_v4(prefix, bpe)
            r["mask_ms"].append((time.perf_counter() - t0) * 1000)
            r["mask_allowed"].append(int(ok.sum()))
            r["v3_allowed"].append(
                int(grammar_mask_v3(prefix, bpe).sum()))
            if ok.any():
                lg = np.where(ok, lg, -1e30)
            else:
                r["fallbacks"] += 1
            if r["kind"] == "greedy":
                nxt = int(np.argmax(lg))
            else:
                nxt = draw(lg, r["rng"])
            z = raw - raw.max()
            r["logprob"] += float(z[nxt] - np.log(np.exp(z).sum()))
            r["ids"].append(nxt)
            r["out"].append(nxt)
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
            prompt=prompt, kind=r["kind"], seed=r["seed"],
            program=prog, tokens_generated=len(r["out"]),
            stopped_balanced=bool(r["done"]),
            masked_fallbacks=r["fallbacks"],
            specials_emitted=int(sum(t in SPECIALS
                                     for t in r["out"])),
            mean_logprob=round(r["logprob"] /
                               max(1, len(r["out"])), 4),
            mask_ms=r["mask_ms"], mask_allowed=r["mask_allowed"],
            v3_allowed=r["v3_allowed"]))
    return out


def select(cands, mode):
    """Index chosen by a rerank mode (see module docstring)."""
    if mode == "first":
        return 0
    if mode == "greedy":
        return next(i for i, c in enumerate(cands)
                    if c["kind"] == "greedy")
    best = max(range(len(cands)),
               key=lambda i: cands[i]["mean_logprob"])
    if mode == "model_score":
        return best
    key = "raw" if mode == "oracle_raw" else "repair"
    compiling = [i for i, c in enumerate(cands)
                 if c[key]["compiled"]]
    if compiling:
        return max(compiling,
                   key=lambda i: cands[i]["mean_logprob"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--receipt", default="rerank_v4_receipt.json")
    args = ap.parse_args()
    weights_md5 = hashlib.md5(
        open("weights_medium_cycle6.bin", "rb").read()).hexdigest()
    bpe = load_bpe6()
    p = {k: x.astype(np.float32) for k, x in load_ckpt(CKPT6).items()}
    assert sum(x.size for x in p.values()) == 1_024_000
    prompts = COMPILE_PROMPTS[:args.prompts]
    per_prompt, all_ms, all_allowed, all_v3 = [], [], [], []
    t_gen = time.time()
    for pi, prompt in enumerate(prompts):
        cands = generate_pool(p, bpe, prompt, pi, args.k,
                              args.tokens)
        for c in cands:
            all_ms += c.pop("mask_ms")
            all_allowed += c.pop("mask_allowed")
            all_v3 += c.pop("v3_allowed")
        per_prompt.append(cands)
        print(f"prompt {pi} generated k={args.k} "
              f"{time.time()-t_gen:.0f}s", flush=True)
    gen_s = time.time() - t_gen
    t_cmp = time.time()
    for cands in per_prompt:
        for c in cands:
            c["raw"] = compile_cell(c["program"])
            c["repaired_program"] = repair(c["program"])
            c["repair"] = compile_cell(c["repaired_program"])
    compile_s = time.time() - t_cmp

    paired = [c for cands in per_prompt for c in cands[:2]]
    arm_d = dict(
        n=len(paired),
        raw_compiled=sum(c["raw"]["compiled"] for c in paired),
        repair_compiled=sum(c["repair"]["compiled"]
                            for c in paired),
        stopped_balanced=sum(c["stopped_balanced"] for c in paired),
        masked_fallbacks=sum(c["masked_fallbacks"] for c in paired),
        specials_emitted=sum(c["specials_emitted"] for c in paired),
        raw_failures=dict(collections.Counter(
            c["raw"]["failure"] for c in paired
            if not c["raw"]["compiled"])),
        repair_failures=dict(collections.Counter(
            c["repair"]["failure"] for c in paired
            if not c["repair"]["compiled"])))
    modes = ("first", "greedy", "model_score", "oracle_raw",
             "oracle_repair")
    rerank = {}
    for mode in modes:
        picks = [cands[select(cands, mode)]
                 for cands in per_prompt]
        rerank[mode] = dict(
            n=len(picks),
            raw_compiled=sum(c["raw"]["compiled"] for c in picks),
            repair_compiled=sum(c["repair"]["compiled"]
                                for c in picks),
            picks=[dict(kind=c["kind"], seed=c["seed"],
                        mean_logprob=c["mean_logprob"],
                        raw=c["raw"]["compiled"],
                        repair=c["repair"]["compiled"])
                   for c in picks])
    pool = [c for cands in per_prompt for c in cands]
    rerank["pass_at_k"] = dict(
        n_prompts=len(per_prompt), k=args.k,
        raw_prompts=sum(any(c["raw"]["compiled"] for c in cands)
                        for cands in per_prompt),
        repair_prompts=sum(any(c["repair"]["compiled"]
                               for c in cands)
                           for cands in per_prompt),
        pool_raw_compiled=sum(c["raw"]["compiled"] for c in pool),
        pool_repair_compiled=sum(c["repair"]["compiled"]
                                 for c in pool),
        pool_n=len(pool))
    ms, allowed, v3 = (np.array(all_ms), np.array(all_allowed),
                       np.array(all_v3))
    mask_stats = dict(
        calls=int(len(ms)),
        v4_ms_mean=round(float(ms.mean()), 2),
        v4_ms_median=round(float(np.median(ms)), 2),
        v4_ms_p95=round(float(np.percentile(ms, 95)), 2),
        v4_allowed_mean=round(float(allowed.mean()), 1),
        v4_allowed_median=float(np.median(allowed)),
        v4_allowed_min=int(allowed.min()),
        v3_allowed_mean_same_prefixes=round(float(v3.mean()), 1),
        v3_allowed_median_same_prefixes=float(np.median(v3)))
    print("arm D (v4+stop, paired 16):", json.dumps(arm_d))
    print("rerank:", json.dumps(
        {m: (r["raw_compiled"], r["repair_compiled"])
         if "raw_compiled" in r else r
         for m, r in rerank.items()}))
    print("mask:", json.dumps(mask_stats))
    print(f"gen {gen_s:.0f}s compile {compile_s:.0f}s")
    rec = dict(
        protocol=dict(prompts=prompts, k=args.k, tokens=args.tokens,
                      temp=0.8, topk=40, topp=0.95, rep_penalty=1.15,
                      checkpoint=CKPT6, weights_md5=weights_md5,
                      paired_seeds="100+10*pi+s (arm C jobs)",
                      extra_seeds="300+10*pi+s", greedy="argmax "
                      "masked logits",
                      baselines="grammar_mask_v3_receipt.json: "
                      "A unconstrained 0/16 raw 0/16 repair; "
                      "B v3 0/16 0/16; C v3+stop 0/16 raw "
                      "1/16 repair"),
        gen_seconds=round(gen_s, 1),
        compile_seconds=round(compile_s, 1),
        arm_d_v4_stop=arm_d, rerank=rerank, mask=mask_stats,
        per_prompt=per_prompt)
    json.dump(rec, open(args.receipt, "w"), indent=1)
    assert hashlib.md5(open("weights_medium_cycle6.bin", "rb")
                       .read()).hexdigest() == weights_md5
    print("wrote", args.receipt, "weights untouched", weights_md5)


if __name__ == "__main__":
    main()
