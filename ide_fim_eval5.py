"""Round O: cap tuning 8/12/16/24 join/sim tradeoff
(local only, 2026-12-22). No training, no pushes, AIO untouched.
Receipt: ide_fim_eval5_receipt.json.

STATUS: written + bars pre-registered BEFORE any round-O numbers
exist. Round H priced caps 12/16/24 on edit-sim only (PSM, no
join); round M priced join at cap16 only and found gap-closed
negative for every format (inserting a cap16 middle makes the
suffix head less predictable than inserting nothing), round N
found stop-id unreliable so max_new is the effective stop and
cap16 stays. Open: is 16 the right cap once join is priced --
a shorter cap might join less badly (less divergent text before
the suffix) at some sim cost, a longer cap might complete the
true middle (~19-24 tok) and join better at sim/repeat cost.
This round prices that tradeoff per format without deciding
the format default (PSM stays; L2R vs SPM vs cycle7 is Erin's).

Method: same held cases as G/J/K/M (Tok 75 author-held, Rust 80
spans; greedy n=48/pack), formats {psm, spm, l2r}, no cache,
no_repeat4. ONE elf greedy trajectory at cap24 per case/format;
caps 8/12/16 are exact post-hoc cuts of it (greedy + no_repeat
blocking depend only on the generated prefix; M/N verified
cap32-prefix == cap16 48/48 every row). If a trajectory stops
early (<24, stop id), cuts above its length equal the full gen.
Per cap: middle_metrics edit-sim/repeat6/mean tokens (echo-
trimmed insertion text, as the seam serves it) + M join metrics
(raw overlap, exact continuation, join-window/joined sim, join
TF suffix-head-12 NLL vs oracle/no-middle baselines from M's
protocol, gap-closed). Join-TF forwards parallelised (pool 4,
each worker loads the int8 pack once); deterministic either way.

Replication check (must pass or the round is void): cap16
edit-sim and join TF NLL reproduce ide_fim_eval4_receipt.json
(M) within 0.0001 for every pack/format.

PRE-REGISTERED BARS (before any O numbers exist):
 O1 cap change: a cap != 16 replaces 16 as seam default only if
    ALL of: (a) mean edit-sim across the 3 formats improves
    >= +0.01 vs cap16 on BOTH packs; (b) no pack/format sim
    drops > 0.005 vs its cap16; (c) mean join TF NLL across
    formats worsens <= +0.02 vs cap16 on either pack;
    (d) mean tokens >= 8 on both packs (no degenerate-short
    win). Otherwise cap16 stays, whatever single rows do.
 O2 join-by-cap read (reported, not a default change): does
    any cap reach gap-closed > 0 (join better than inserting
    nothing) for any pack/format? M cap16: none. If a shorter
    cap crosses 0 while sim cost vs cap16 is <= 0.01 mean,
    that is flagged as a join-first candidate for Erin, not
    adopted here.
 O3 verdict labels: "cap<k>_replaces_16" iff O1 for k (smallest
    such k if several -- shorter ghost text wins ties);
    else "cap16_stays". Format default untouched either way.

Usage: python3 ide_fim_eval5.py [--receipt PATH]
"""
import argparse, collections, json, os, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ide_fim import finish_middle, q2_greedy_ids
from ide_fim_eval import PACKS, middle_metrics
from ide_fim_eval3 import prompt_ids
from ide_fim_eval4 import (JOIN_SUFFIX_TOKENS, _probs,
                           join_metrics_row, loadavg)
from int8_pack import load_int8
from model2 import forward

FMTS = ("psm", "spm", "l2r")
CAPS = (8, 12, 16, 24)
GREEDY_N = 48
BASE_CAP = 16


def cut(gen, cap):
    """Exact post-hoc cap cut of a greedy trajectory. Pure."""
    return list(gen[:cap])


def _greedy_job(job):
    pack, fmt, case = job
    ids = prompt_ids(fmt, case["prefix"], case["suffix"])
    return q2_greedy_ids(pack, dict(ids=ids, max_new=max(CAPS)),
                         no_repeat_ngram=4, cache_lam=0.0)


# join-TF worker state: pack loaded once per worker process
_W = {}


def _join_init(pack):
    _W["p"], _W["cfg"], _ = load_int8(pack)


def _join_job(job):
    """(context_ids, suffix_ids) -> (nll, hits, ntok) suffix head."""
    context_ids, suffix_ids = job
    head = list(suffix_ids[:JOIN_SUFFIX_TOKENS])
    seq = list(context_ids) + head
    logits = forward(_W["p"], _W["cfg"], np.array([seq]))[0][0]
    start = len(context_ids)
    nll, hits = 0.0, 0
    for j, tok in enumerate(head):
        pm = _probs(logits[start + j - 1])
        nll += -np.log(max(pm[tok], 1e-12))
        hits += int(np.argmax(pm) == tok)
    return nll, hits, len(head)


def _pool_map(fn, jobs, init=None, initargs=(), workers=4):
    import multiprocessing as mp
    with mp.Pool(workers, initializer=init,
                 initargs=initargs) as pool:
        return pool.map(fn, jobs)


def round_o(pack, bpe, cases):
    cases = cases[:GREEDY_N]
    jobs = [(pack, fmt, case) for fmt in FMTS for case in cases]
    gens = _pool_map(_greedy_job, jobs)
    gen = {fmt: gens[vi * len(cases):(vi + 1) * len(cases)]
           for vi, fmt in enumerate(FMTS)}
    # join-TF jobs: baselines + every fmt x cap, one pool
    join_jobs, join_keys = [], []
    for name, ctx_of in (("oracle_true_middle",
                          lambda c: c["prefix"] + c["middle"]),
                         ("no_middle", lambda c: c["prefix"])):
        for case in cases:
            join_jobs.append((list(ctx_of(case)), case["suffix"]))
            join_keys.append(("base", name))
    for fmt in FMTS:
        for cap in CAPS:
            for g, case in zip(gen[fmt], cases):
                join_jobs.append((list(case["prefix"])
                                  + cut(g, cap), case["suffix"]))
                join_keys.append((fmt, cap))
    results = _pool_map(_join_job, join_jobs, _join_init, (pack,))
    agg = {}
    for key, (nll, hits, ntok) in zip(join_keys, results):
        a = agg.setdefault(key, [0.0, 0, 0])
        a[0] += nll; a[1] += hits; a[2] += ntok
    base = {name: dict(
        join_tf_nll=round(float(agg[("base", name)][0])
                          / agg[("base", name)][2], 4),
        join_tf_argmax_acc=round(agg[("base", name)][1]
                                 / agg[("base", name)][2], 4),
        n_tokens=agg[("base", name)][2])
        for name in ("oracle_true_middle", "no_middle")}
    denom = (base["no_middle"]["join_tf_nll"]
             - base["oracle_true_middle"]["join_tf_nll"])
    rows = {}
    for fmt in FMTS:
        rows[fmt] = {}
        for cap in CAPS:
            mrows, jrows, echo = [], [], []
            for g, case in zip(gen[fmt], cases):
                gcap = cut(g, cap)
                suffix_text = bpe.decode(case["suffix"])
                fin = finish_middle(gcap, bpe, suffix_text)
                mrows.append((fin["ids"], fin["text"], case, bpe))
                echo.append(fin["suffix_echo_trimmed"])
                jrows.append(join_metrics_row(
                    bpe.decode(gcap), fin["text"],
                    bpe.decode(case["middle"]), suffix_text))
            row = middle_metrics(mrows)
            nll, hits, ntok = agg[(fmt, cap)]
            row.update(
                cap=cap,
                mean_suffix_echo_trimmed_chars=round(
                    float(np.mean(echo)), 2),
                mean_raw_overlap_chars=round(float(np.mean(
                    [r["raw_overlap_chars"] for r in jrows])), 2),
                overlap_ge4_rate=round(float(np.mean(
                    [r["overlap_ge4"] for r in jrows])), 4),
                exact_continuation_8_rate=round(float(np.mean(
                    [r["exact_continuation_8"] for r in jrows])), 4),
                exact_continuation_16_rate=round(float(np.mean(
                    [r["exact_continuation_16"]
                     for r in jrows])), 4),
                mean_join_window_sim=round(float(np.mean(
                    [r["join_window_sim"] for r in jrows])), 4),
                mean_joined_sim=round(float(np.mean(
                    [r["joined_sim"] for r in jrows])), 4),
                join_tf_nll=round(float(nll) / ntok, 4),
                join_tf_argmax_acc=round(hits / ntok, 4),
                join_tf_n_tokens=ntok)
            row["join_gap_closed_vs_oracle"] = (
                round((base["no_middle"]["join_tf_nll"]
                       - row["join_tf_nll"]) / denom, 4)
                if denom > 0 else None)
            rows[fmt][str(cap)] = row
    stopped = {fmt: int(sum(len(g) < max(CAPS) for g in gen[fmt]))
               for fmt in FMTS}
    return rows, base, stopped


def _mean(rows, pack, cap, field):
    return float(np.mean([rows[pack][f][str(cap)][field]
                          for f in FMTS]))


def verdicts_o(rows):
    """Apply O1-O3 bars. Pure: stub rows in tests.

    rows: {pack: {fmt: {str(cap): row}}} with mean_edit_sim,
    join_tf_nll, mean_tokens, join_gap_closed_vs_oracle."""
    packs = list(rows)
    per_cap = {}
    for cap in CAPS:
        if cap == BASE_CAP:
            continue
        sub = {}
        for pack in packs:
            sim_gain = (_mean(rows, pack, cap, "mean_edit_sim")
                        - _mean(rows, pack, BASE_CAP,
                                "mean_edit_sim"))
            worst_drop = min(
                rows[pack][f][str(cap)]["mean_edit_sim"]
                - rows[pack][f][str(BASE_CAP)]["mean_edit_sim"]
                for f in FMTS)
            join_delta = (_mean(rows, pack, cap, "join_tf_nll")
                          - _mean(rows, pack, BASE_CAP,
                                  "join_tf_nll"))
            sub[pack] = dict(
                mean_sim_gain_vs_16=round(sim_gain, 4),
                worst_fmt_sim_delta_vs_16=round(worst_drop, 4),
                mean_join_tf_nll_delta_vs_16=round(join_delta, 4),
                mean_tokens=round(
                    _mean(rows, pack, cap, "mean_tokens"), 2),
                clears=bool(sim_gain >= 0.01
                            and worst_drop >= -0.005
                            and join_delta <= 0.02
                            and _mean(rows, pack, cap,
                                      "mean_tokens") >= 8))
        per_cap[str(cap)] = dict(
            per_pack=sub,
            clears_both_packs=bool(all(
                s["clears"] for s in sub.values())))
    winners = [c for c in CAPS if c != BASE_CAP
               and per_cap[str(c)]["clears_both_packs"]]
    verdict = (f"cap{min(winners)}_replaces_16" if winners
               else "cap16_stays")
    # O2: any cap/format/pack joins better than inserting nothing
    gap_positive = [
        dict(pack=p, fmt=f, cap=c,
             gap_closed=rows[p][f][str(c)]
             ["join_gap_closed_vs_oracle"])
        for p in packs for f in FMTS for c in CAPS
        if (rows[p][f][str(c)]["join_gap_closed_vs_oracle"]
            or -1) > 0]
    join_first = []
    for cap in CAPS:
        if cap >= BASE_CAP:
            continue
        if any(g["cap"] == cap for g in gap_positive) and all(
                _mean(rows, p, BASE_CAP, "mean_edit_sim")
                - _mean(rows, p, cap, "mean_edit_sim") <= 0.01
                for p in packs):
            join_first.append(cap)
    return dict(per_cap=per_cap, o3_verdict=verdict,
                o2_gap_closed_positive=gap_positive,
                o2_join_first_candidates=join_first)


def replication_check(rows, m_receipt_path="ide_fim_eval4_receipt.json"):
    """Cap16 rows must reproduce round M within 0.0001."""
    m = json.load(open(m_receipt_path))
    diffs = {}
    for pack in rows:
        for fmt in FMTS:
            diffs[f"{pack}/{fmt}"] = dict(
                sim_diff=round(abs(
                    rows[pack][fmt][str(BASE_CAP)]["mean_edit_sim"]
                    - m["greedy"][pack][fmt]["mean_edit_sim"]), 4),
                join_nll_diff=round(abs(
                    rows[pack][fmt][str(BASE_CAP)]["join_tf_nll"]
                    - m["join"][pack][fmt]["join_tf_nll"]), 4))
    ok = all(d["sim_diff"] <= 0.0001 and d["join_nll_diff"] <= 0.0001
             for d in diffs.values())
    return dict(ok=bool(ok), diffs=diffs,
                vs="ide_fim_eval4_receipt.json (round M)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt",
                    default="ide_fim_eval5_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    load_start = loadavg()
    rows, base, stopped, case_info = {}, {}, {}, {}
    for spec in PACKS:
        bpe, cases = spec["cases"]()
        case_info[spec["name"]] = dict(
            cases=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            loadavg_before=loadavg())
        print(spec["name"], case_info[spec["name"]], flush=True)
        (rows[spec["name"]], base[spec["name"]],
         stopped[spec["name"]]) = round_o(
            spec["pack"], bpe, cases)
        for fmt in FMTS:
            for cap in CAPS:
                r = rows[spec["name"]][fmt][str(cap)]
                print(" O", spec["name"], fmt, f"cap{cap}",
                      f"sim{r['mean_edit_sim']}",
                      f"join_nll{r['join_tf_nll']}",
                      f"gap{r['join_gap_closed_vs_oracle']}",
                      f"window{r['mean_join_window_sim']}",
                      f"rep6 {r['repeat6_middles']}/48",
                      f"tok{r['mean_tokens']}", flush=True)
        print(" JOIN-BASE", spec["name"], base[spec["name"]],
              "stopped<24", stopped[spec["name"]], flush=True)
    repl = replication_check(rows)
    verdict = verdicts_o(rows)
    receipt = dict(
        kind="ide_fim_round_o_cap_tuning", local_only=True,
        note="O cap 8/12/16/24 join/sim tradeoff: one elf "
             "cap24+nr4 trajectory per case/format (n=48/pack, "
             "same held cases as G/J/K/M), exact post-hoc cuts, "
             "no cache; sim + M join metrics per cap; bars "
             "pre-registered in ide_fim_eval5.py docstring "
             "before running; cap16 replication vs round M "
             "required; format default stays PSM, L2R vs SPM "
             "vs cycle7 is Erin's call; loadavg recorded, "
             "quality numbers deterministic",
        formats=list(FMTS), caps=list(CAPS), greedy_n=GREEDY_N,
        join_suffix_tokens=JOIN_SUFFIX_TOKENS,
        cases=case_info, rows=rows, join_baselines=base,
        stopped_before_24=stopped, replication=repl,
        verdicts=verdict,
        loadavg_start=load_start, loadavg_end=loadavg(),
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(verdict, indent=1))
    print(f"VERDICT ide fim O: {verdict['o3_verdict']} "
          f"replication_ok={repl['ok']} "
          f"gap_positive={len(verdict['o2_gap_closed_positive'])} "
          f"loadavg={receipt['loadavg_start']}->"
          f"{receipt['loadavg_end']} seconds={receipt['seconds']}")


if __name__ == "__main__":
    main()
