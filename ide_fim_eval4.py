"""Rounds M+N: L2R-default candidate + stop-id/boundary check
(local only, 2026-12-22). No training, no pushes, AIO untouched.
Receipt: ide_fim_eval4_receipt.json.

STATUS 2026-12-22: written + bars pre-registered before any
M/N numbers existed; run same day on Erin's go-ahead (rounds
till 1pm MST, local only) -- receipt
ide_fim_eval4_receipt.json (345.5s), results in IDE_FIM.md
M/N: M3 `l2r_default_candidate_clears`, N no format reliable.
  python3 ide_fim_eval4.py [--m-only|--n-only]

Round K: neither PSM nor SPM demonstrably uses the suffix
(K1/K3 failed both packs), SPM's J win is prefix adjacency +
avoiding the trained-PSM suffix penalty, and plain L2R
(prefix only) beat both formats TF + greedy on both packs.
That raises an L2R-default candidate Erin has not decided:
flip SPM vs train SPM cycle 7 vs L2R default. Round M prices
the missing piece -- suffix JOIN quality: a completion can
score well vs the true middle yet join badly with the code
after the cursor (duplicating it, or leaving it implausible).
Round N checks whether stop ids can be trusted as the
boundary on these 600-step packs (demo: never fired, max_new
was the effective stop), which decides whether cap16 can
rise safely on longer-trained packs. Quiet latency
re-measure (L contended) only if load is low; loadavg is
recorded in the receipt and contention labelled honestly --
M/N quality numbers are deterministic and contention does
not bias them, only wall time.

M -- L2R candidate, both packs, same held cases as G/J/K
(Tok 75 author-held, Rust 80 held spans), real suffix only,
no cache. Formats {psm (trained), spm (untrained), l2r}.
  M-TF: teacher-forced middle NLL/argmax, all cases.
  M-greedy: Q2 elf cap16 + no_repeat4 (current defaults),
    n=48/pack, middle_metrics edit-sim etc (echo-trimmed
    insertion text, as the seam serves it).
  M-join (cap16 greedy, vs the REAL suffix):
    raw_overlap_chars = longest k with raw gen text ending
      in suffix_text[:k] (duplication the seam must trim;
      >=4 is echo-trimmed, <4 is kept as plausible code);
    exact_continuation_8/16 = raw overlap >=8 / >=16 chars
      (gen ran on into the suffix verbatim);
    join_window_sim = difflib ratio of
      (gen_trimmed[-40:] + suffix_text[:40]) vs
      (true_middle[-40:] + suffix_text[:40]) -- the boundary
      window only;
    joined_sim = ratio of (gen_trimmed + suffix_text[:40])
      vs (true_middle + suffix_text[:40]);
    join_tf_nll = teacher-forced NLL of the first 12 suffix
      tokens given prefix + raw gen ids as plain code (the
      file as inserted, format-neutral: lower = gen sets up
      the suffix). Baselines: oracle (prefix + true middle)
      and no_middle (prefix alone); gap_closed =
      (no_middle - fmt) / (no_middle - oracle).
  PRE-REGISTERED BARS (before any M numbers exist):
   M1 completion: L2R greedy edit-sim >= PSM+0.01 AND
      >= SPM+0.01, and L2R TF middle NLL <= PSM-0.02 AND
      <= SPM-0.02, on BOTH packs (K replication, paired).
   M2 join non-inferiority vs the BETTER of PSM/SPM, both
      packs: join_tf_nll <= best_fim + 0.05 (margin), AND
      join_window_sim >= best_fim - 0.01, AND raw
      overlap>=4 rate <= best_fim + 0.05.
   M3 verdict: "l2r_default_candidate_clears" iff M1+M2;
      "l2r_completion_only_join_cost" iff M1 and not M2;
      "l2r_not_candidate" iff not M1. Candidate != flip:
      L2R structurally ignores the suffix (suffix-dependent
      edits unserved) and the default stays PSM until Erin
      decides flip-SPM vs train-SPM-cycle7 vs L2R.

N -- stop-id / boundary, both packs, same cases:
  N-TF (piggyback M-TF forwards, all cases): at the position
    predicting the token after the true middle (trained
    end-of-middle: middle + doc-sep) and at the position
    predicting middle[0] (premature stop): mean P(stop set
    {96,768,769,770}), mean P(doc-sep 96), argmax-is-stop
    rate. Per format.
  N-greedy: elf cap32 + no_repeat4, n=48/pack (cap16 rows
    from M): stop-by-16 / stop-by-32 rate (gen len < cap;
    elf never emits the stop id), mean len, len<8 rate.
    Cap32 trajectory's first 16 ids must match M cap16
    (blocking depends only on the generated prefix) --
    checked, mismatches recorded.
  PRE-REGISTERED BAR: stop-id is a reliable boundary for a
    format iff TF argmax-stop after true middle >=0.5 AND
    greedy stop-by-32 rate >=0.5, on BOTH packs. Otherwise
    max_new remains the effective stop and cap cannot rise
    on stop-id trust. Premature-stop rates reported either
    way.

Usage: python3 ide_fim_eval4.py [--m-only|--n-only]
       [--receipt ide_fim_eval4_receipt.json]
"""
import argparse, collections, difflib, json, os, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ide_fim import DOC_SEP, STOP_IDS, finish_middle, q2_greedy_ids
from ide_fim_eval import PACKS, middle_metrics
from ide_fim_eval3 import prompt_ids
from int8_pack import load_int8
from model2 import forward

FMTS = ("psm", "spm", "l2r")
GREEDY_N = 48
GREEDY_CAP = 16
STOP_CAP = 32
JOIN_SUFFIX_TOKENS = 12
JOIN_WINDOW_CHARS = 40


def loadavg():
    return [round(float(x), 2)
            for x in open("/proc/loadavg").read().split()[:3]]


def raw_overlap_chars(gen_text, suffix_text):
    """Longest k: gen_text ends with suffix_text[:k]. Pure."""
    best = 0
    for k in range(1, min(len(gen_text), len(suffix_text)) + 1):
        if gen_text.endswith(suffix_text[:k]):
            best = k
    return best


def join_metrics_row(gen_raw_text, gen_trimmed_text, true_mid_text,
                     suffix_text):
    """Per-case join metrics. Pure."""
    ov = raw_overlap_chars(gen_raw_text, suffix_text)
    w = JOIN_WINDOW_CHARS
    return dict(
        raw_overlap_chars=ov,
        overlap_ge4=int(ov >= 4),
        exact_continuation_8=int(ov >= 8),
        exact_continuation_16=int(ov >= 16),
        join_window_sim=difflib.SequenceMatcher(
            None, gen_trimmed_text[-w:] + suffix_text[:w],
            true_mid_text[-w:] + suffix_text[:w]).ratio(),
        joined_sim=difflib.SequenceMatcher(
            None, gen_trimmed_text + suffix_text[:w],
            true_mid_text + suffix_text[:w]).ratio())


def _probs(logits_row):
    lg = logits_row.astype(np.float64)
    lg = lg - lg.max()
    e = np.exp(lg)
    return e / e.sum()


def round_m_tf(pack, cases):
    """TF middle NLL/argmax + N stop probs, all cases, 3 fmts."""
    p, cfg, _ = load_int8(pack)
    tot = {f: [0.0, 0, 0] for f in FMTS}
    stop = {f: dict(after_mid_pstop=0.0, after_mid_pdocsep=0.0,
                    after_mid_argmax_stop=0,
                    at_start_pstop=0.0, at_start_argmax_stop=0,
                    n=0) for f in FMTS}
    for case in cases:
        for fmt in FMTS:
            seq = (prompt_ids(fmt, case["prefix"], case["suffix"])
                   + case["middle"])
            logits = forward(p, cfg, np.array([seq]))[0][0]
            start = len(seq) - len(case["middle"])
            s = tot[fmt]
            for j, tok in enumerate(case["middle"]):
                pm = _probs(logits[start + j - 1])
                s[0] += -np.log(max(pm[tok], 1e-12))
                s[1] += 1
                s[2] += int(np.argmax(pm) == tok)
            st = stop[fmt]
            st["n"] += 1
            for pos, pre in ((start - 1, "at_start"),
                             (start + len(case["middle"]) - 1,
                              "after_mid")):
                pm = _probs(logits[pos])
                st[f"{pre}_pstop"] += float(
                    sum(pm[i] for i in STOP_IDS))
                st[f"{pre}_argmax_stop"] += int(
                    int(np.argmax(pm)) in STOP_IDS)
                if pre == "after_mid":
                    st["after_mid_pdocsep"] += float(pm[DOC_SEP])
    tf, stop_out = {}, {}
    for fmt in FMTS:
        s = tot[fmt]
        tf[fmt] = dict(middle_nll=round(float(s[0]) / s[1], 4),
                       argmax_acc=round(s[2] / s[1], 4),
                       n_tokens=s[1])
        st, n = stop[fmt], stop[fmt]["n"]
        stop_out[fmt] = dict(
            n=n,
            after_mid_mean_p_stop=round(st["after_mid_pstop"] / n, 4),
            after_mid_mean_p_docsep=round(
                st["after_mid_pdocsep"] / n, 4),
            after_mid_argmax_stop_rate=round(
                st["after_mid_argmax_stop"] / n, 4),
            at_start_mean_p_stop=round(st["at_start_pstop"] / n, 4),
            at_start_argmax_stop_rate=round(
                st["at_start_argmax_stop"] / n, 4))
    return tf, stop_out


def _greedy_job(job):
    pack, fmt, cap, cases, i = job
    case = cases[i]
    ids = prompt_ids(fmt, case["prefix"], case["suffix"])
    return q2_greedy_ids(pack, dict(ids=ids, max_new=cap),
                         no_repeat_ngram=4, cache_lam=0.0)


def _greedy_all(pack, cases, cap, workers=4):
    jobs = [(pack, fmt, cap, cases, i)
            for fmt in FMTS for i in range(len(cases))]
    import multiprocessing as mp
    with mp.Pool(workers) as pool:
        results = pool.map(_greedy_job, jobs)
    return {fmt: results[vi * len(cases):(vi + 1) * len(cases)]
            for vi, fmt in enumerate(FMTS)}


def _suffix_head_nll(p, cfg, context_ids, suffix_ids):
    """TF NLL/argmax of suffix head given plain-code context."""
    head = list(suffix_ids[:JOIN_SUFFIX_TOKENS])
    seq = list(context_ids) + head
    logits = forward(p, cfg, np.array([seq]))[0][0]
    start = len(context_ids)
    nll, hits = 0.0, 0
    for j, tok in enumerate(head):
        pm = _probs(logits[start + j - 1])
        nll += -np.log(max(pm[tok], 1e-12))
        hits += int(np.argmax(pm) == tok)
    return nll, hits, len(head)


def round_m_greedy_join(pack, bpe, cases):
    """Cap16 greedy + join metrics + join TF; cap32 for N."""
    cases = cases[:GREEDY_N]
    gen16 = _greedy_all(pack, cases, GREEDY_CAP)
    gen32 = _greedy_all(pack, cases, STOP_CAP)
    p, cfg, _ = load_int8(pack)
    # join-TF baselines, format-neutral plain-code contexts
    base = {}
    for name, ctx_of in (("oracle_true_middle",
                          lambda c: c["prefix"] + c["middle"]),
                         ("no_middle", lambda c: c["prefix"])):
        nll = hits = ntok = 0
        for case in cases:
            a, b, t = _suffix_head_nll(p, cfg, ctx_of(case),
                                       case["suffix"])
            nll, hits, ntok = nll + a, hits + b, ntok + t
        base[name] = dict(join_tf_nll=round(float(nll) / ntok, 4),
                          join_tf_argmax_acc=round(hits / ntok, 4),
                          n_tokens=ntok)
    greedy, join, stop_greedy = {}, {}, {}
    for fmt in FMTS:
        rows, jrows, echo = [], [], []
        nll = hits = ntok = 0
        for gen, case in zip(gen16[fmt], cases):
            suffix_text = bpe.decode(case["suffix"])
            fin = finish_middle(gen, bpe, suffix_text)
            rows.append((fin["ids"], fin["text"], case, bpe))
            echo.append(fin["suffix_echo_trimmed"])
            jrows.append(join_metrics_row(
                bpe.decode(gen), fin["text"],
                bpe.decode(case["middle"]), suffix_text))
            a, b, t = _suffix_head_nll(
                p, cfg, list(case["prefix"]) + list(gen),
                case["suffix"])
            nll, hits, ntok = nll + a, hits + b, ntok + t
        row = middle_metrics(rows)
        row["mean_suffix_echo_trimmed_chars"] = round(
            float(np.mean(echo)), 2)
        greedy[fmt] = row
        n = len(jrows)
        join[fmt] = dict(
            n=n,
            mean_raw_overlap_chars=round(float(np.mean(
                [r["raw_overlap_chars"] for r in jrows])), 2),
            overlap_ge4_rate=round(float(np.mean(
                [r["overlap_ge4"] for r in jrows])), 4),
            exact_continuation_8_rate=round(float(np.mean(
                [r["exact_continuation_8"] for r in jrows])), 4),
            exact_continuation_16_rate=round(float(np.mean(
                [r["exact_continuation_16"] for r in jrows])), 4),
            mean_join_window_sim=round(float(np.mean(
                [r["join_window_sim"] for r in jrows])), 4),
            mean_joined_sim=round(float(np.mean(
                [r["joined_sim"] for r in jrows])), 4),
            join_tf_nll=round(float(nll) / ntok, 4),
            join_tf_argmax_acc=round(hits / ntok, 4),
            join_tf_n_tokens=ntok)
        denom = (base["no_middle"]["join_tf_nll"]
                 - base["oracle_true_middle"]["join_tf_nll"])
        join[fmt]["join_gap_closed_vs_oracle"] = (
            round((base["no_middle"]["join_tf_nll"]
                   - join[fmt]["join_tf_nll"]) / denom, 4)
            if denom > 0 else None)
        lens16 = [len(g) for g in gen16[fmt]]
        lens32 = [len(g) for g in gen32[fmt]]
        stop_greedy[fmt] = dict(
            n=len(cases),
            stop_by_16_rate=round(float(np.mean(
                [l < GREEDY_CAP for l in lens16])), 4),
            stop_by_32_rate=round(float(np.mean(
                [l < STOP_CAP for l in lens32])), 4),
            mean_len_cap32=round(float(np.mean(lens32)), 2),
            len_lt8_cap32_rate=round(float(np.mean(
                [l < 8 for l in lens32])), 4),
            cap32_prefix_matches_cap16=int(sum(
                g32[:len(g16)] == g16
                for g16, g32 in zip(gen16[fmt], gen32[fmt]))))
    return greedy, join, base, stop_greedy


def verdicts_m(tf, greedy, join):
    """Apply M1-M3 bars. Pure: stub receipts in tests."""
    per_pack, m1_all, m2_all = {}, [], []
    for pack in tf:
        sim = {f: greedy[pack][f]["mean_edit_sim"] for f in FMTS}
        nll = {f: tf[pack][f]["middle_nll"] for f in FMTS}
        m1 = bool(sim["l2r"] >= sim["psm"] + 0.01
                  and sim["l2r"] >= sim["spm"] + 0.01
                  and nll["l2r"] <= nll["psm"] - 0.02
                  and nll["l2r"] <= nll["spm"] - 0.02)
        fim = ("psm", "spm")
        best_join_nll = min(join[pack][f]["join_tf_nll"]
                            for f in fim)
        best_window = max(join[pack][f]["mean_join_window_sim"]
                          for f in fim)
        best_overlap = min(join[pack][f]["overlap_ge4_rate"]
                           for f in fim)
        sub = dict(
            join_tf_nll_ok=bool(
                join[pack]["l2r"]["join_tf_nll"]
                <= best_join_nll + 0.05),
            join_window_sim_ok=bool(
                join[pack]["l2r"]["mean_join_window_sim"]
                >= best_window - 0.01),
            overlap_ge4_ok=bool(
                join[pack]["l2r"]["overlap_ge4_rate"]
                <= best_overlap + 0.05))
        m2 = bool(all(sub.values()))
        per_pack[pack] = dict(
            m1_completion=m1, m2_join_noninferior=m2,
            m2_sub_bars=sub,
            l2r_sim_advantage_vs_psm=round(sim["l2r"] - sim["psm"], 4),
            l2r_sim_advantage_vs_spm=round(sim["l2r"] - sim["spm"], 4),
            l2r_tf_nll_advantage_vs_psm=round(
                nll["psm"] - nll["l2r"], 4),
            l2r_tf_nll_advantage_vs_spm=round(
                nll["spm"] - nll["l2r"], 4),
            l2r_join_tf_nll_minus_best_fim=round(
                join[pack]["l2r"]["join_tf_nll"] - best_join_nll, 4),
            l2r_join_window_sim_minus_best_fim=round(
                join[pack]["l2r"]["mean_join_window_sim"]
                - best_window, 4),
            l2r_overlap_ge4_minus_best_fim=round(
                join[pack]["l2r"]["overlap_ge4_rate"]
                - best_overlap, 4))
        m1_all.append(m1)
        m2_all.append(m2)
    if all(m1_all) and all(m2_all):
        verdict = "l2r_default_candidate_clears"
    elif all(m1_all):
        verdict = "l2r_completion_only_join_cost"
    else:
        verdict = "l2r_not_candidate"
    return dict(per_pack=per_pack,
                m1_completion_both_packs=bool(all(m1_all)),
                m2_join_noninferior_both_packs=bool(all(m2_all)),
                m3_verdict=verdict)


def verdicts_n(stop_tf, stop_greedy):
    """Apply N bar per format. Pure: stub receipts in tests."""
    per_fmt = {}
    for fmt in FMTS:
        tf_rates = [stop_tf[p][fmt]["after_mid_argmax_stop_rate"]
                    for p in stop_tf]
        greedy_rates = [stop_greedy[p][fmt]["stop_by_32_rate"]
                        for p in stop_greedy]
        per_fmt[fmt] = dict(
            after_mid_argmax_stop_rate_per_pack=tf_rates,
            stop_by_32_rate_per_pack=greedy_rates,
            stop_id_reliable_both_packs=bool(
                min(tf_rates) >= 0.5 and min(greedy_rates) >= 0.5))
    return dict(per_format=per_fmt,
                any_format_reliable=bool(any(
                    r["stop_id_reliable_both_packs"]
                    for r in per_fmt.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m-only", action="store_true")
    ap.add_argument("--n-only", action="store_true")
    ap.add_argument("--receipt",
                    default="ide_fim_eval4_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    load_start = loadavg()
    tf, greedy, join, join_base = {}, {}, {}, {}
    stop_tf, stop_greedy, case_info = {}, {}, {}
    for spec in PACKS:
        bpe, cases = spec["cases"]()
        case_info[spec["name"]] = dict(
            cases=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            loadavg_before=loadavg())
        print(spec["name"], case_info[spec["name"]], flush=True)
        # M-TF and N-TF share forwards; M-greedy/join and
        # N-greedy share elf calls -- both halves always run
        # together, flags kept for symmetry with eval3.
        tf[spec["name"]], stop_tf[spec["name"]] = round_m_tf(
            spec["pack"], cases)
        for fmt in FMTS:
            print(" M-TF", spec["name"], fmt,
                  tf[spec["name"]][fmt]["middle_nll"],
                  tf[spec["name"]][fmt]["argmax_acc"],
                  "stop_after_mid_argmax",
                  stop_tf[spec["name"]][fmt]
                  ["after_mid_argmax_stop_rate"], flush=True)
        (greedy[spec["name"]], join[spec["name"]],
         join_base[spec["name"]],
         stop_greedy[spec["name"]]) = round_m_greedy_join(
            spec["pack"], bpe, cases)
        for fmt in FMTS:
            g = greedy[spec["name"]][fmt]
            j = join[spec["name"]][fmt]
            print(" M-GREEDY", spec["name"], fmt,
                  f"sim{g['mean_edit_sim']}",
                  f"join_nll{j['join_tf_nll']}",
                  f"window{j['mean_join_window_sim']}",
                  f"ov4 {j['overlap_ge4_rate']}",
                  "stop32",
                  stop_greedy[spec["name"]][fmt]
                  ["stop_by_32_rate"], flush=True)
        print(" JOIN-BASE", spec["name"], join_base[spec["name"]],
              flush=True)
    receipt = dict(
        kind="ide_fim_rounds_m_n", local_only=True,
        note="M L2R-default candidate: PSM/SPM/L2R real suffix, "
             "TF all held + elf greedy cap16+nr4 n=48/pack + "
             "suffix-join metrics (raw overlap/exact "
             "continuation/join-window+joined sim/join TF "
             "suffix-head NLL vs oracle+no-middle baselines), "
             "no cache; N stop-id TF after true middle + "
             "greedy stop-by-16/32; bars pre-registered in "
             "ide_fim_eval4.py docstring before running; SPM "
             "untrained both packs; default stays PSM, "
             "flip-SPM vs train-SPM-cycle7 vs L2R is Erin's "
             "call; loadavg recorded, quality numbers "
             "deterministic (contention affects wall time "
             "only), quiet latency re-measure not run unless "
             "load low",
        formats=list(FMTS), greedy_n=GREEDY_N,
        greedy_cap=GREEDY_CAP, stop_cap=STOP_CAP,
        join_suffix_tokens=JOIN_SUFFIX_TOKENS,
        cases=case_info, tf=tf, greedy=greedy, join=join,
        join_baselines=join_base, stop_tf=stop_tf,
        stop_greedy=stop_greedy,
        loadavg_start=load_start, loadavg_end=loadavg(),
        verdicts=dict(m=verdicts_m(tf, greedy, join),
                      n=verdicts_n(stop_tf, stop_greedy)),
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt["verdicts"], indent=1))
    print(f"VERDICT ide fim M+N: "
          f"m3={receipt['verdicts']['m']['m3_verdict']} "
          f"n_any_reliable="
          f"{receipt['verdicts']['n']['any_format_reliable']} "
          f"loadavg={receipt['loadavg_start']}->"
          f"{receipt['loadavg_end']} "
          f"seconds={receipt['seconds']}")


if __name__ == "__main__":
    main()
