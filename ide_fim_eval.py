"""Rounds G+H: cache-LM lam sweep + repetition/early-stop tuning
on the FIM held protocol (local only, 2026-12-22). No training,
no pushes, AIO untouched. Receipt: ide_fim_eval_receipt.json.

Packs are the shipping int8 packs the IDE seam serves (cycle6 Tok
+ rust phase-1), Python forward for teacher-forced scoring, Q2
elf KV greedy for baseline trajectories (ids proven == Python in
ide_fim_receipt.json).

G -- cache-LM lam sweep, teacher-forced middle NLL/argmax:
  Tok: cycle-6 FIM held protocol exactly (75 eligible held author
  blocks, header-stripped, prefix<=50, middle 8-24, suffix<=40,
  PSM trained format). Rust: held-file spans (pre50/mid24/suf40,
  stride 5000, no doc-sep, round-robin across held repos, cap 80;
  probe excluded -- deviation from train_rust.fim_eval's
  spans[:80] noted, balanced repos instead of pluto+risky only).
  Cache variants: "prefix" (the original hook) and
  "prefix+suffix" (whole visible file, segment bigrams). Cache
  grows with the teacher middle, as in cycle6_cache_eval.
  PRE-REGISTERED BAR: enable lam>0 by default only if some
  (variant, lam) improves middle NLL by >=0.02 vs lam=0 on BOTH
  packs with argmax accuracy dropping <=0.005 on either.
  Otherwise lam stays 0.0 and the curve is reported as-is.

H -- repetition/early-stop, greedy middles max_new=32:
  Baseline trajectory per case (Tok first 48 eligible = cycle-6
  greedy subset; Rust first 48 spans). Truncation variants are
  post-hoc cuts of that one trajectory (exact, they cannot
  change earlier tokens): caps 12/16/24, blank_line,
  repeat_line, loop_ngram 4/6/8, blank+repeat, all-combined.
  Blocking variants change the trajectory, so they re-run greedy
  in Python on the first 16 cases/pack (CPU-bound, ~0.1s/token):
  no_repeat_ngram 4/6, cache lam=0.1 greedy, cache+no_repeat6,
  paired against the same 16 baseline rows.
  Metrics: mean edit_sim vs true middle, exact, mean tokens,
  mean common-prefix tokens, overshoot tokens past true middle
  length, fraction of middles containing a repeated 6-gram.
  Suffix-echo trim applied to every variant (the seam does).
  PRE-REGISTERED BAR: recommend a rule as IDE default only if
  edit_sim improves >=0.01 on BOTH packs, repeated-6gram rate
  does not rise on either, and mean tokens >=12 (not a
  degenerate-short win). No quality claim beyond these numbers:
  600-step packs, greedy, these held sets.

Usage: python3 ide_fim_eval.py [--g-only|--h-only]
       [--receipt ide_fim_eval_receipt.json]
"""
import argparse, collections, difflib, json, os, time

# batch-1 forwards: BLAS threads only contend, esp. across the
# H worker pool; pin before numpy loads
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ide_fim import (DOC_SEP, MID, PRE, SUF, banned_ngram_tokens,
                     early_stop_cut, finish_middle, greedy_complete,
                     load_fim_bpe, make_cache_hook, python_logits_fn,
                     q2_greedy_ids)
from int8_pack import load_int8
from model2 import forward

LAMS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
MAX_NEW = 32
RUST_HELD = ["pluto_held", "risky_held", "rustos_held",
             "RustyIDE_held"]


def tok_cases():
    """Cycle-6 FIM held protocol cases (prefix, middle, suffix)."""
    from cycle5 import AUTHORS
    from cycle6 import load_texts, strip_headers
    bpe = load_fim_bpe("bpe_tok768_stripped.json")
    _, held_texts, _, _ = load_texts()
    cases = []
    for label, _, _ in AUTHORS:
        for block in held_texts[label].split("\x00"):
            if not block.strip():
                continue
            ids = bpe.encode(strip_headers(block))
            if len(ids) < 60:
                continue
            pre = min(50, int(len(ids) * 0.45))
            mid = min(24, max(8, int(len(ids) * 0.2)))
            cases.append(dict(
                source=label, prefix=ids[:pre],
                middle=ids[pre:pre + mid],
                suffix=ids[pre + mid:pre + mid + 40]))
    return bpe, cases


def rust_cases(cap=80):
    """Rust held-file spans, round-robin across repos."""
    bpe = load_fim_bpe("../rust-ai-mini/tokenizer/rust_bpe768.json")
    per_repo = []
    for name in RUST_HELD:
        arr = np.load(f"../rust-ai-mini/encoded/{name}.npy")
        spans = []
        for s in range(0, len(arr) - 114, 5000):
            span = arr[s:s + 114].tolist()
            if DOC_SEP not in span:
                spans.append(dict(source=name, prefix=span[:50],
                                  middle=span[50:74],
                                  suffix=span[74:114]))
        per_repo.append(spans)
    cases, i = [], 0
    while len(cases) < cap and any(i < len(s) for s in per_repo):
        for spans in per_repo:
            if i < len(spans) and len(cases) < cap:
                cases.append(spans[i])
        i += 1
    return bpe, cases


PACKS = [
    dict(name="tok_cycle6", pack="weights_medium_cycle6.int8.bin",
         merges="bpe_tok768_stripped.json", cases=tok_cases),
    dict(name="rust_phase1",
         pack="../rust-ai-mini/weights_rust_phase1.int8.bin",
         merges="../rust-ai-mini/tokenizer/rust_bpe768.json",
         cases=rust_cases),
]


def cache_probs_vec(prefix, suffix, gen, variant, vocab=771):
    """Full cache distribution, make_cache_hook's formula."""
    hook = make_cache_hook(
        prefix, lam=1.0, vocab=vocab,
        suffix_ids=suffix if variant == "prefix+suffix" else ())
    return hook([], gen, np.zeros(vocab))


def round_g(pack, bpe, cases):
    """Teacher-forced middle NLL/argmax per (variant, lam)."""
    p, cfg, _ = load_int8(pack)
    variants = ("prefix", "prefix+suffix")
    tot = {(v, lam): [0.0, 0, 0] for v in variants for lam in LAMS}
    for case in cases:
        seq = ([PRE] + case["prefix"] + [SUF] + case["suffix"]
               + [MID] + case["middle"])
        logits = forward(p, cfg, np.array([seq]))[0][0]
        start = len(seq) - len(case["middle"])
        for j, tok in enumerate(case["middle"]):
            lg = logits[start + j - 1].astype(np.float64)
            lg = lg - lg.max()
            pm = np.exp(lg) / np.exp(lg).sum()
            for v in variants:
                pc = cache_probs_vec(case["prefix"], case["suffix"],
                                     case["middle"][:j], v,
                                     cfg["vocab"])
                for lam in LAMS:
                    prob = (1 - lam) * pm + lam * pc
                    s = tot[(v, lam)]
                    s[0] += -np.log(max(prob[tok], 1e-12))
                    s[1] += 1
                    s[2] += int(np.argmax(prob) == tok)
    out = {}
    for v in variants:
        out[v] = {str(lam): dict(
            middle_nll=round(tot[(v, lam)][0] / tot[(v, lam)][1], 4),
            argmax_acc=round(tot[(v, lam)][2] / tot[(v, lam)][1], 4),
            n_tokens=tot[(v, lam)][1]) for lam in LAMS}
    return out


def middle_metrics(rows):
    """rows: (gen_ids, gen_text, case, bpe) -> aggregate dict."""
    sims, exact, toks, prefix_match, over, rep6 = [], 0, [], [], [], 0
    for gen_ids, gen_text, case, bpe in rows:
        mid_text = bpe.decode(case["middle"])
        sims.append(difflib.SequenceMatcher(
            None, gen_text, mid_text).ratio())
        exact += int(gen_text == mid_text)
        toks.append(len(gen_ids))
        k = 0
        while (k < min(len(gen_ids), len(case["middle"]))
               and gen_ids[k] == case["middle"][k]):
            k += 1
        prefix_match.append(k)
        over.append(max(0, len(gen_ids) - len(case["middle"])))
        grams = [tuple(gen_ids[i:i + 6])
                 for i in range(len(gen_ids) - 5)]
        rep6 += int(len(grams) != len(set(grams)))
    n = len(rows)
    return dict(n=n, mean_edit_sim=round(float(np.mean(sims)), 4),
                exact=exact, mean_tokens=round(float(np.mean(toks)), 2),
                mean_prefix_match_tokens=round(
                    float(np.mean(prefix_match)), 2),
                mean_overshoot_tokens=round(float(np.mean(over)), 2),
                repeat6_middles=rep6,
                repeat6_rate=round(rep6 / n, 4))


TRUNC_VARIANTS = [
    ("baseline32", None),
    ("cap12", ("cap", 12)), ("cap16", ("cap", 16)),
    ("cap24", ("cap", 24)),
    ("blank_line", dict(blank_line=True)),
    ("repeat_line", dict(repeat_line=True)),
    ("loop4", dict(loop_ngram=4)), ("loop6", dict(loop_ngram=6)),
    ("loop8", dict(loop_ngram=8)),
    ("blank+repeat", dict(blank_line=True, repeat_line=True)),
    ("all", dict(blank_line=True, repeat_line=True, loop_ngram=6)),
]


def apply_trunc(gen_ids, bpe, rule):
    if rule is None:
        return list(gen_ids), "max_new_or_stop"
    if isinstance(rule, tuple):
        return list(gen_ids[:rule[1]]), f"cap{rule[1]}"
    cut = early_stop_cut(gen_ids, bpe, **rule)
    if cut is None:
        return list(gen_ids), "no_cut"
    return list(gen_ids[:cut[0]]), cut[1]


_WORKER = {}


def _blocking_job(job):
    """One (variant, case) greedy run in a worker process.
    Python forward is ~0.1s/token single-case; variants x cases
    x 32 tokens is ~17min serial, ~4min on 4 workers."""
    name, ngram, lam, case = job
    if "logits_fn" not in _WORKER:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        p, cfg, _ = load_int8(_WORKER["pack"])
        _WORKER["logits_fn"] = python_logits_fn(p, cfg)
        _WORKER["bpe"] = load_fim_bpe(_WORKER["merges"])
    bpe = _WORKER["bpe"]
    prompt = dict(ids=[PRE] + case["prefix"] + [SUF]
                  + case["suffix"] + [MID], max_new=MAX_NEW)
    hook = (make_cache_hook(case["prefix"], lam=lam,
                            suffix_ids=case["suffix"])
            if lam else None)
    out = greedy_complete(prompt, bpe, _WORKER["logits_fn"],
                          suffix_text=bpe.decode(case["suffix"]),
                          cache_hook=hook, no_repeat_ngram=ngram)
    return name, out["ids"], out["text"], out["stop_reason"]


def _worker_init(pack, merges):
    _WORKER["pack"] = pack
    _WORKER["merges"] = merges


def round_h(pack, bpe, cases, merges, n_greedy=48, n_block=16,
            workers=2):
    cases = cases[:n_greedy]
    base_ids = []
    for case in cases:
        prompt = dict(ids=[PRE] + case["prefix"] + [SUF]
                      + case["suffix"] + [MID], max_new=MAX_NEW)
        base_ids.append(q2_greedy_ids(pack, prompt,
                                      no_repeat_ngram=0))  # raw baseline
    trunc = {}
    for name, rule in TRUNC_VARIANTS:
        rows, reasons = [], collections.Counter()
        for gen, case in zip(base_ids, cases):
            cut_ids, reason = apply_trunc(gen, bpe, rule)
            reasons[reason] += 1
            fin = finish_middle(cut_ids, bpe,
                                bpe.decode(case["suffix"]))
            rows.append((fin["ids"], fin["text"], case, bpe))
        trunc[name] = dict(middle_metrics(rows),
                           reasons=dict(reasons))
    # blocking: trajectory-changing, Python greedy, paired subset
    # (name, no_repeat_ngram, cache_lam): cache rows check round
    # G's TF win survives greedy decoding; combo is cache+block.
    variants = [("baseline_paired16", 0, 0.0),
                ("no_repeat4", 4, 0.0), ("no_repeat6", 6, 0.0),
                ("cache_lam0.1", 0, 0.1),
                ("cache+no_repeat6", 6, 0.1)]
    sub = cases[:n_block]
    jobs = [(name, ngram, lam, case)
            for name, ngram, lam in variants for case in sub]
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers, initializer=_worker_init,
                     initargs=(pack, merges)) as pool:
            results = pool.map(_blocking_job, jobs)
    else:
        _worker_init(pack, merges)
        results = [_blocking_job(j) for j in jobs]
    blocking = {}
    for vi, (name, _, _) in enumerate(variants):
        rows, reasons = [], collections.Counter()
        for (_, gen_ids, gen_text, reason), case in zip(
                results[vi * len(sub):(vi + 1) * len(sub)], sub):
            reasons[reason] += 1
            rows.append((gen_ids, gen_text, case, bpe))
        blocking[name] = dict(middle_metrics(rows),
                              reasons=dict(reasons))
    samples = [dict(source=c["source"],
                    true_middle=bpe.decode(c["middle"])[:120],
                    baseline=bpe.decode(g)[:120])
               for c, g in zip(cases[:3], base_ids[:3])]
    return dict(n_greedy=len(cases), truncation=trunc,
                blocking=blocking, samples=samples)


def verdicts(g, h):
    """Apply the pre-registered bars to both packs' results."""
    out = {}
    if g:
        best = None
        for variant in ("prefix", "prefix+suffix"):
            for lam in LAMS[1:]:
                gains, acc_drops = [], []
                for pack in g:
                    base = g[pack][variant]["0.0"]
                    row = g[pack][variant][str(lam)]
                    gains.append(base["middle_nll"]
                                 - row["middle_nll"])
                    acc_drops.append(base["argmax_acc"]
                                     - row["argmax_acc"])
                cand = dict(variant=variant, lam=lam,
                            nll_gain_per_pack=[round(x, 4)
                                               for x in gains],
                            argmax_drop_per_pack=[round(x, 4)
                                                  for x in acc_drops],
                            clears_bar=(min(gains) >= 0.02
                                         and max(acc_drops) <= 0.005))
                if best is None or min(gains) > min(
                        best["nll_gain_per_pack"]):
                    best = cand
        out["g_best_by_worst_pack_gain"] = best
        out["g_enable_lam"] = bool(best and best["clears_bar"])
    if h:
        rec = []
        for name, _ in TRUNC_VARIANTS[1:]:
            gains, rep_ok, toks = [], True, []
            for pack in h:
                base = h[pack]["truncation"]["baseline32"]
                row = h[pack]["truncation"][name]
                gains.append(row["mean_edit_sim"]
                             - base["mean_edit_sim"])
                rep_ok &= (row["repeat6_rate"]
                           <= base["repeat6_rate"])
                toks.append(row["mean_tokens"])
            if min(gains) >= 0.01 and rep_ok and min(toks) >= 12:
                rec.append(dict(rule=name, kind="truncation",
                                edit_sim_gain=[round(x, 4)
                                               for x in gains]))
        for name in ("no_repeat4", "no_repeat6"):
            gains, rep_ok, toks = [], True, []
            for pack in h:
                base = h[pack]["blocking"]["baseline_paired16"]
                row = h[pack]["blocking"][name]
                gains.append(row["mean_edit_sim"]
                             - base["mean_edit_sim"])
                rep_ok &= (row["repeat6_rate"]
                           <= base["repeat6_rate"])
                toks.append(row["mean_tokens"])
            if min(gains) >= 0.01 and rep_ok and min(toks) >= 12:
                rec.append(dict(rule=name, kind="blocking",
                                edit_sim_gain=[round(x, 4)
                                               for x in gains]))
        out["h_recommended_defaults"] = rec
    return out


def confirm(pack, bpe, cases, merges, n=48, workers=2):
    """48-case paired confirm for the trajectory variants that
    matter (blocking subset was n=16): no_repeat4, cache lam0.1,
    cache+no_repeat6 vs elf baseline32 on the same cases."""
    cases = cases[:n]
    base_rows = []
    for case in cases:
        prompt = dict(ids=[PRE] + case["prefix"] + [SUF]
                      + case["suffix"] + [MID], max_new=MAX_NEW)
        gen = q2_greedy_ids(pack, prompt, no_repeat_ngram=0)  # raw
        fin = finish_middle(gen, bpe, bpe.decode(case["suffix"]))
        base_rows.append((fin["ids"], fin["text"], case, bpe))
    out = {"baseline32": middle_metrics(base_rows)}
    variants = [("no_repeat4", 4, 0.0), ("cache_lam0.1", 0, 0.1),
                ("cache+no_repeat6", 6, 0.1),
                ("cache+no_repeat4", 4, 0.1)]
    jobs = [(name, ngram, lam, case)
            for name, ngram, lam in variants for case in cases]
    import multiprocessing as mp
    with mp.Pool(workers, initializer=_worker_init,
                 initargs=(pack, merges)) as pool:
        results = pool.map(_blocking_job, jobs)
    for vi, (name, _, _) in enumerate(variants):
        rows = [(gen_ids, gen_text, case, bpe)
                for (_, gen_ids, gen_text, _), case in zip(
                    results[vi * len(cases):(vi + 1) * len(cases)],
                    cases)]
        out[name] = middle_metrics(rows)
        print(" CONFIRM", name, out[name], flush=True)
    print(" CONFIRM baseline32", out["baseline32"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-only", action="store_true")
    ap.add_argument("--h-only", action="store_true")
    ap.add_argument("--confirm", action="store_true",
                    help="48-case trajectory confirm only")
    ap.add_argument("--receipt", default="ide_fim_eval_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    if args.confirm:
        out = {}
        for spec in PACKS:
            bpe, cases = spec["cases"]()
            out[spec["name"]] = confirm(spec["pack"], bpe, cases,
                                        spec["merges"])
            print(spec["name"], json.dumps(out[spec["name"]]),
                  flush=True)
        out["seconds"] = round(time.time() - t0, 1)
        out["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                  time.gmtime())
        json.dump(out, open("ide_fim_eval_confirm.json", "w"),
                  indent=1)
        print("VERDICT ide fim confirm done", out["seconds"])
        return
    g, h, case_info = {}, {}, {}
    for spec in PACKS:
        bpe, cases = spec["cases"]()
        case_info[spec["name"]] = dict(
            cases=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            middle_tokens=sum(len(c["middle"]) for c in cases))
        print(spec["name"], case_info[spec["name"]], flush=True)
        if not args.h_only:
            g[spec["name"]] = round_g(spec["pack"], bpe, cases)
            for v, curve in g[spec["name"]].items():
                print(" G", spec["name"], v,
                      " ".join(f"lam{lam}:{curve[str(lam)]['middle_nll']}"
                               f"/{curve[str(lam)]['argmax_acc']}"
                               for lam in LAMS), flush=True)
        if not args.g_only:
            h[spec["name"]] = round_h(spec["pack"], bpe, cases,
                                      spec["merges"])
            for kind in ("truncation", "blocking"):
                for name, row in h[spec["name"]][kind].items():
                    print(" H", spec["name"], kind, name,
                          f"sim{row['mean_edit_sim']}",
                          f"tok{row['mean_tokens']}",
                          f"rep6 {row['repeat6_middles']}/{row['n']}",
                          f"over{row['mean_overshoot_tokens']}",
                          flush=True)
    receipt = dict(
        kind="ide_fim_rounds_g_h", local_only=True,
        note="G cache-lam TF sweep + H repetition/early-stop greedy "
             "tuning on FIM held protocol, int8 packs; bars "
             "pre-registered in ide_fim_eval.py docstring; no "
             "quality claim beyond measured rows",
        lams=LAMS, max_new=MAX_NEW, cases=case_info,
        g_cache_lam=g, h_stop_rules=h,
        verdicts=verdicts(g, h),
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt["verdicts"], indent=1))
    print(f"VERDICT ide fim G+H: g_enable_lam="
          f"{receipt['verdicts'].get('g_enable_lam')} "
          f"h_recommended="
          f"{receipt['verdicts'].get('h_recommended_defaults')} "
          f"seconds={receipt['seconds']}")


if __name__ == "__main__":
    main()
