"""Round J: whole-file cache + SPM interaction (local only,
2026-12-22). No training, no pushes, AIO untouched.
Receipt: ide_fim_eval2_receipt.json.

Round G measured the KEPT-WINDOW cache (prompt prefix<=50 /
suffix<=40, lam=0.1 scoring win on both packs). The IDE host
actually sees the whole file. Round I ported cache+no_repeat4
into the Q2 elf with whole-file id override, so both questions
are now measurable end to end:

J1 teacher-forced middle NLL/argmax, PSM and SPM prompts x
   cache {kept-window, whole-file} x lam {0,.05,.1,.15,.2},
   same held cases as round G (Tok 75 author-held blocks,
   Rust 80 held spans). Whole-file segments: Tok = the whole
   held block either side of the middle (prefix is already
   <=50 by protocol, so Tok whole-file mostly extends the
   suffix); Rust = held-file tokens either side of the
   middle, stopping at doc-sep file boundaries, capped
   2000/2000. Cache formula = make_cache_hook exactly
   (segment bigrams, never across the cursor; cache grows
   with the teacher middle). SPM is UNTRAINED for both packs
   (cycle-7 prep) -- its rows measure interaction (does cache
   help the untrained format more?), not a format claim.
   PRE-REGISTERED BAR (scoring): whole-file replaces
   kept-window as the scoring cache only if whole lam=0.1
   beats kept lam=0.1 middle NLL by >=0.01 on BOTH packs
   with argmax drop <=0.005 vs kept. Otherwise kept-window
   stays (simpler, already measured).

J2 greedy middles through the Q2 elf (round-I port), cap16 +
   no_repeat4 (current defaults), n=48/pack: PSM cache
   {none, kept lam.1, whole lam.1}, SPM cache {none, whole
   lam.1}. Metrics as round H (edit-sim, repeat-6gram, ...).
   PRE-REGISTERED BAR (greedy): cache becomes a greedy
   candidate only if whole lam.1 edit-sim beats none by
   >=0.01 on BOTH packs with repeat-6gram rate not up;
   round H's kept-window cache failed this at cap32, so the
   default expectation is cache stays scoring-only.
No quality claim beyond these rows: 600-step packs.

Usage: python3 ide_fim_eval2.py [--tf-only|--greedy-only]
"""
import argparse, collections, json, os, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ide_fim import (DOC_SEP, MID, PRE, SUF, finish_middle,
                     load_fim_bpe, make_cache_hook, q2_greedy_ids)
from ide_fim_eval import PACKS, RUST_HELD, middle_metrics
from int8_pack import load_int8
from model2 import forward

LAMS = [0.0, 0.05, 0.1, 0.15, 0.2]
WHOLE_CAP = 2000
GREEDY_N = 48
GREEDY_CAP = 16          # current default max_new (round H)


def tok_cases_whole():
    """Round-G Tok cases + whole-block cache segments."""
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
                suffix=ids[pre + mid:pre + mid + 40],
                whole_prefix=ids[:pre],
                whole_suffix=ids[pre + mid:]))
    return bpe, cases


def rust_cases_whole(cap=80):
    """Round-G Rust cases + whole-file segments (doc-sep
    bounded, WHOLE_CAP either side of the middle)."""
    bpe = load_fim_bpe("../rust-ai-mini/tokenizer/rust_bpe768.json")
    per_repo = []
    for name in RUST_HELD:
        arr = np.load(f"../rust-ai-mini/encoded/{name}.npy")
        spans = []
        for s in range(0, len(arr) - 114, 5000):
            span = arr[s:s + 114].tolist()
            if DOC_SEP in span:
                continue
            lo = s + 50
            while lo > 0 and arr[lo - 1] != DOC_SEP \
                    and s + 50 - lo < WHOLE_CAP:
                lo -= 1
            hi = s + 74
            while hi < len(arr) and arr[hi] != DOC_SEP \
                    and hi - (s + 74) < WHOLE_CAP:
                hi += 1
            spans.append(dict(
                source=name, prefix=span[:50], middle=span[50:74],
                suffix=span[74:114],
                whole_prefix=arr[lo:s + 50].tolist(),
                whole_suffix=arr[s + 74:hi].tolist()))
        per_repo.append(spans)
    cases, i = [], 0
    while len(cases) < cap and any(i < len(s) for s in per_repo):
        for spans in per_repo:
            if i < len(spans) and len(cases) < cap:
                cases.append(spans[i])
        i += 1
    return bpe, cases


CASES_WHOLE = {"tok_cycle6": tok_cases_whole,
               "rust_phase1": rust_cases_whole}


def cache_segments(case, variant):
    if variant == "kept":
        return case["prefix"], case["suffix"]
    return case["whole_prefix"], case["whole_suffix"]


def round_j_tf(pack, cases):
    """TF middle NLL/argmax: fmt x cache variant x lam.
    Cache probs are format-independent: computed once per
    (case, variant, middle token) via make_cache_hook(lam=1).
    """
    p, cfg, _ = load_int8(pack)
    variants = ("kept", "whole")
    fmts = ("psm", "spm")
    tot = {(f, v, lam): [0.0, 0, 0]
           for f in fmts for v in variants for lam in LAMS}
    for case in cases:
        pcs = {}
        for v in variants:
            pre, suf = cache_segments(case, v)
            hook = make_cache_hook(pre, lam=1.0, vocab=cfg["vocab"],
                                   suffix_ids=suf)
            pcs[v] = [hook([], case["middle"][:j],
                           np.zeros(cfg["vocab"]))
                      for j in range(len(case["middle"]))]
        for fmt in fmts:
            if fmt == "psm":
                seq = ([PRE] + case["prefix"] + [SUF]
                       + case["suffix"] + [MID] + case["middle"])
            else:
                seq = ([SUF] + case["suffix"] + [PRE]
                       + case["prefix"] + [MID] + case["middle"])
            logits = forward(p, cfg, np.array([seq]))[0][0]
            start = len(seq) - len(case["middle"])
            for j, tok in enumerate(case["middle"]):
                lg = logits[start + j - 1].astype(np.float64)
                lg = lg - lg.max()
                pm = np.exp(lg) / np.exp(lg).sum()
                for v in variants:
                    for lam in LAMS:
                        prob = (1 - lam) * pm + lam * pcs[v][j]
                        s = tot[(fmt, v, lam)]
                        s[0] += -np.log(max(prob[tok], 1e-12))
                        s[1] += 1
                        s[2] += int(np.argmax(prob) == tok)
    out = {}
    for fmt in fmts:
        out[fmt] = {}
        for v in variants:
            out[fmt][v] = {str(lam): dict(
                middle_nll=round(float(tot[(fmt, v, lam)][0])
                                 / tot[(fmt, v, lam)][1], 4),
                argmax_acc=round(tot[(fmt, v, lam)][2]
                                 / tot[(fmt, v, lam)][1], 4),
                n_tokens=tot[(fmt, v, lam)][1]) for lam in LAMS}
    return out


def _greedy_job(job):
    pack, fmt, variant, lam, case = job
    if fmt == "psm":
        ids = [PRE] + case["prefix"] + [SUF] + case["suffix"] + [MID]
    else:
        ids = [SUF] + case["suffix"] + [PRE] + case["prefix"] + [MID]
    prompt = dict(ids=ids, max_new=GREEDY_CAP)
    kw = {}
    if variant == "whole":
        kw = dict(cache_prefix_ids=case["whole_prefix"],
                  cache_suffix_ids=case["whole_suffix"])
    gen = q2_greedy_ids(pack, prompt, no_repeat_ngram=4,
                        cache_lam=lam, **kw)
    return gen


GREEDY_VARIANTS = [("psm_none", "psm", "kept", 0.0),
                   ("psm_kept_lam0.1", "psm", "kept", 0.1),
                   ("psm_whole_lam0.1", "psm", "whole", 0.1),
                   ("spm_none", "spm", "kept", 0.0),
                   ("spm_whole_lam0.1", "spm", "whole", 0.1)]


def round_j_greedy(pack, bpe, cases, workers=4):
    cases = cases[:GREEDY_N]
    jobs = [(pack, fmt, variant, lam, case)
            for _, fmt, variant, lam in GREEDY_VARIANTS
            for case in cases]
    import multiprocessing as mp
    with mp.Pool(workers) as pool:
        results = pool.map(_greedy_job, jobs)
    out = {}
    for vi, (name, _, _, _) in enumerate(GREEDY_VARIANTS):
        rows = []
        for gen, case in zip(
                results[vi * len(cases):(vi + 1) * len(cases)],
                cases):
            fin = finish_middle(gen, bpe, bpe.decode(case["suffix"]))
            rows.append((fin["ids"], fin["text"], case, bpe))
        out[name] = middle_metrics(rows)
    return out


def verdicts(tf, greedy):
    out = {}
    if tf:
        gains, drops = [], []
        for pack in tf:
            kept = tf[pack]["psm"]["kept"]["0.1"]
            whole = tf[pack]["psm"]["whole"]["0.1"]
            gains.append(round(kept["middle_nll"]
                               - whole["middle_nll"], 4))
            drops.append(round(kept["argmax_acc"]
                               - whole["argmax_acc"], 4))
        out["tf_whole_vs_kept_lam0.1"] = dict(
            nll_gain_per_pack=gains, argmax_drop_per_pack=drops,
            clears_bar=bool(min(gains) >= 0.01
                            and max(drops) <= 0.005))
        # SPM interaction: whole-cache gain (lam.1 vs lam0)
        # under SPM minus under PSM, and the SPM+whole vs
        # PSM-no-cache gap. Descriptive, no bar.
        inter = {}
        for pack in tf:
            g_psm = (tf[pack]["psm"]["whole"]["0.0"]["middle_nll"]
                     - tf[pack]["psm"]["whole"]["0.1"]["middle_nll"])
            g_spm = (tf[pack]["spm"]["whole"]["0.0"]["middle_nll"]
                     - tf[pack]["spm"]["whole"]["0.1"]["middle_nll"])
            inter[pack] = dict(
                psm_whole_cache_gain=round(g_psm, 4),
                spm_whole_cache_gain=round(g_spm, 4),
                interaction_spm_minus_psm=round(g_spm - g_psm, 4),
                spm_whole_lam01_nll=tf[pack]["spm"]["whole"]["0.1"]["middle_nll"],
                psm_no_cache_nll=tf[pack]["psm"]["whole"]["0.0"]["middle_nll"])
        out["tf_spm_interaction"] = inter
    if greedy:
        gains, rep_ok = [], True
        for pack in greedy:
            base = greedy[pack]["psm_none"]
            row = greedy[pack]["psm_whole_lam0.1"]
            gains.append(round(row["mean_edit_sim"]
                               - base["mean_edit_sim"], 4))
            rep_ok &= row["repeat6_rate"] <= base["repeat6_rate"]
        out["greedy_whole_lam0.1_vs_none"] = dict(
            edit_sim_gain_per_pack=gains, repeat6_not_up=bool(rep_ok),
            clears_bar=bool(min(gains) >= 0.01 and rep_ok))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf-only", action="store_true")
    ap.add_argument("--greedy-only", action="store_true")
    ap.add_argument("--receipt",
                    default="ide_fim_eval2_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    tf, greedy, case_info = {}, {}, {}
    for spec in PACKS:
        bpe, cases = CASES_WHOLE[spec["name"]]()
        case_info[spec["name"]] = dict(
            cases=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            mean_kept_prefix=round(float(np.mean(
                [len(c["prefix"]) for c in cases])), 1),
            mean_kept_suffix=round(float(np.mean(
                [len(c["suffix"]) for c in cases])), 1),
            mean_whole_prefix=round(float(np.mean(
                [len(c["whole_prefix"]) for c in cases])), 1),
            mean_whole_suffix=round(float(np.mean(
                [len(c["whole_suffix"]) for c in cases])), 1),
            max_whole_prefix=max(len(c["whole_prefix"])
                                 for c in cases),
            max_whole_suffix=max(len(c["whole_suffix"])
                                 for c in cases))
        print(spec["name"], case_info[spec["name"]], flush=True)
        if not args.greedy_only:
            tf[spec["name"]] = round_j_tf(spec["pack"], cases)
            for fmt in ("psm", "spm"):
                for v in ("kept", "whole"):
                    curve = tf[spec["name"]][fmt][v]
                    print(" J-TF", spec["name"], fmt, v,
                          " ".join(
                              f"lam{lam}:{curve[str(lam)]['middle_nll']}"
                              f"/{curve[str(lam)]['argmax_acc']}"
                              for lam in LAMS), flush=True)
        if not args.tf_only:
            greedy[spec["name"]] = round_j_greedy(
                spec["pack"], bpe, cases)
            for name, row in greedy[spec["name"]].items():
                print(" J-GREEDY", spec["name"], name,
                      f"sim{row['mean_edit_sim']}",
                      f"tok{row['mean_tokens']}",
                      f"rep6 {row['repeat6_middles']}/{row['n']}",
                      flush=True)
    receipt = dict(
        kind="ide_fim_round_j", local_only=True,
        note="whole-file cache + SPM interaction: TF PSM/SPM x "
             "kept/whole x lam sweep + elf greedy cap16+nr4 "
             "cache variants; bars pre-registered in "
             "ide_fim_eval2.py docstring; SPM untrained for "
             "both packs; no quality claim beyond measured rows",
        lams=LAMS, whole_cap=WHOLE_CAP,
        greedy_n=GREEDY_N, greedy_cap=GREEDY_CAP,
        cases=case_info, tf=tf, greedy=greedy,
        verdicts=verdicts(tf, greedy),
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt["verdicts"], indent=1))
    print(f"VERDICT ide fim J: tf_whole_clears="
          f"{receipt['verdicts'].get('tf_whole_vs_kept_lam0.1', {}).get('clears_bar')} "
          f"greedy_whole_clears="
          f"{receipt['verdicts'].get('greedy_whole_lam0.1_vs_none', {}).get('clears_bar')} "
          f"seconds={receipt['seconds']}")


if __name__ == "__main__":
    main()
