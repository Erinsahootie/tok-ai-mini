"""Rounds K+L: SPM suffix ablation + IDE latency budget
(local only, 2026-12-22). No training, no pushes, AIO untouched.
Receipt: ide_fim_eval3_receipt.json.

STATUS 2026-12-22: written + bars pre-registered before any
numbers existed; run later that day on Erin's go-ahead
(rounds till 1pm MST, local only) -- receipt
ide_fim_eval3_receipt.json, results in IDE_FIM.md K/L.
  python3 ide_fim_eval3.py [--k-only|--l-only]

Round J found untrained SPM beating trained PSM everywhere
(TF NLL Tok 1.7710 vs 2.0097, Rust 3.2330 vs 3.2881; greedy
cap16+nr4 sim Tok .3692 vs .3062, Rust .2545 vs .2195) but no
SPM bar was pre-registered and SPM may win by prefix-tail
adjacency to MID (prefix continuation) while using the suffix
less. Round K isolates suffix use; round L prices the seam.

K -- suffix ablation, both packs, same held cases as G/J
(Tok 75 author-held, Rust 80 held spans), no cache (lam=0,
cache would confound suffix content with cache counts):
  fmt {psm, spm} x suffix {real, shuffled, empty, wrong}
  + l2r (prefix only) reference row.
  shuffled = same suffix tokens/length, deterministic shuffle
    (bag preserved, order/adjacency destroyed);
  wrong = another held case's suffix (donor i+37 mod n,
    truncated to the real suffix length; a shorter donor stays
    shorter, mean lengths recorded);
  empty = no suffix tokens (specials still present, so PSM vs
    SPM empty differ only in special order).
  K-TF: teacher-forced middle NLL/argmax, all cases.
  K-greedy: Q2 elf cap16 + no_repeat4 (current defaults),
    n=48/pack, edit-sim/repeat6/etc via middle_metrics plus
    mean suffix-echo trimmed chars (join-quality proxy).
  Derived per pack: suffix_gain(fmt) = NLL(empty)-NLL(real)
    (also vs shuffled / vs wrong); spm_advantage(suffix) =
    NLL(psm)-NLL(spm) per suffix kind; retention =
    spm_advantage(empty)/spm_advantage(real).
  PRE-REGISTERED BARS (before any K numbers exist):
   K1 suffix-using(fmt): real beats empty AND shuffled AND
      wrong by >=0.02 NLL on BOTH packs.
   K2 verdict:
      "spm_suffix_use_real" iff SPM clears K1 and
        suffix_gain(spm) >= suffix_gain(psm)-0.02 both packs;
      "spm_prefix_continuation" iff retention >=0.5 both packs
        AND (SPM fails K1 on >=1 pack OR suffix_gain(spm) <
        suffix_gain(psm)-0.02 on >=1 pack);
      else "mixed_inconclusive".
      Note: even a prefix-continuation verdict does not make
      the J win fake for the IDE (real suffix is always
      present there); it changes the remedy -- flip-default
      gains less suffix fit than the headline gap suggests,
      SPM-trained cycle 7 is where suffix use would be taught.
   K3 greedy replication: SPM real-suffix sim beats PSM by
      >=0.01 both packs (J replication) and SPM sim drops
      >=0.01 real->wrong both packs (generation-time suffix
      use). Reported, not a flip gate by itself.
  The flip-vs-train-SPM decision stays Erin's either way;
  this round only supplies the suffix-use evidence.

L -- IDE latency budget, sandbox CPU only (AIO busy with the
rust 12k train; do NOT extrapolate these ms to Joel's box):
  elf end-to-end per completion exactly as the seam calls it
  (process spawn + pack load + prefill + decode, serial, 3
  warmup calls excluded): PSM and SPM real-suffix prompts,
  cap16+nr4, n=48/pack; cap1 on the first 16 PSM prompts for
  incremental ms/token ((cap16-cap1)/15, paired median).
  Python load_int8 pack load, median of 5; Python greedy
  cap16 PSM, n=8/pack, for backend contrast.
  PRE-REGISTERED BARS (judgment bars, stated before measuring):
   L1 median elf cap16 <=150ms and p90 <=250ms both packs =
      "debounce-viable" (150ms keystroke debounce ghost text);
      median <=50ms both packs additionally = "per-keystroke".
   L2 median load_int8 <=100ms both packs = pack load is
      negligible if the host loads once; above that the host
      must keep the pack/elf resident, never load per keystroke
      (the elf path already pays spawn+load per call -- L1 is
      measured with that cost inside, so L1 passing means the
      current per-call elf seam is already fast enough).

Usage: python3 ide_fim_eval3.py [--k-only|--l-only]
       [--receipt ide_fim_eval3_receipt.json]
"""
import argparse, collections, json, os, random, statistics, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ide_fim import (MID, PRE, SUF, finish_middle,
                     greedy_complete, python_logits_fn,
                     q2_greedy_ids)
from ide_fim_eval import PACKS, middle_metrics
from int8_pack import load_int8
from model2 import forward

SUFFIX_KINDS = ("real", "shuffled", "empty", "wrong")
FMTS = ("psm", "spm")
GREEDY_N = 48
GREEDY_CAP = 16
WRONG_OFFSET = 37
SHUFFLE_SEED = 20261222
LAT_N = 48
LAT_CAP1_N = 16
LAT_PY_N = 8
LAT_WARMUP = 3
LOAD_REPS = 5


def suffix_variant(cases, i, kind):
    """Suffix ids for case i under one ablation kind. Pure."""
    real = list(cases[i]["suffix"])
    if kind == "real":
        return real
    if kind == "empty":
        return []
    if kind == "wrong":
        donor = cases[(i + WRONG_OFFSET) % len(cases)]["suffix"]
        return list(donor[:len(real)])
    if kind == "shuffled":
        for k in range(10):
            out = list(real)
            random.Random(SHUFFLE_SEED + i + 1000 * k).shuffle(out)
            if out != real or len(set(real)) <= 1:
                return out
        return out
    raise ValueError(f"suffix kind {kind!r}")


def prompt_ids(fmt, prefix, suffix):
    if fmt == "psm":
        return [PRE] + list(prefix) + [SUF] + list(suffix) + [MID]
    if fmt == "spm":
        return [SUF] + list(suffix) + [PRE] + list(prefix) + [MID]
    if fmt == "l2r":
        return list(prefix)
    raise ValueError(f"fmt {fmt!r}")


def round_k_tf(pack, cases):
    """TF middle NLL/argmax: fmt x suffix kind + l2r."""
    p, cfg, _ = load_int8(pack)
    rows = [(fmt, kind) for fmt in FMTS for kind in SUFFIX_KINDS]
    rows.append(("l2r", "empty"))
    tot = {r: [0.0, 0, 0] for r in rows}
    for i, case in enumerate(cases):
        for fmt, kind in rows:
            suf = suffix_variant(cases, i, kind)
            seq = (prompt_ids(fmt, case["prefix"], suf)
                   + case["middle"])
            logits = forward(p, cfg, np.array([seq]))[0][0]
            start = len(seq) - len(case["middle"])
            s = tot[(fmt, kind)]
            for j, tok in enumerate(case["middle"]):
                lg = logits[start + j - 1].astype(np.float64)
                lg = lg - lg.max()
                pm = np.exp(lg) / np.exp(lg).sum()
                s[0] += -np.log(max(pm[tok], 1e-12))
                s[1] += 1
                s[2] += int(np.argmax(pm) == tok)
    out = {}
    for (fmt, kind), s in tot.items():
        out.setdefault(fmt, {})[kind] = dict(
            middle_nll=round(float(s[0]) / s[1], 4),
            argmax_acc=round(s[2] / s[1], 4), n_tokens=s[1])
    return out


def _greedy_job(job):
    pack, fmt, kind, cases, i = job
    case = cases[i]
    ids = prompt_ids(fmt, case["prefix"],
                     suffix_variant(cases, i, kind))
    prompt = dict(ids=ids, max_new=GREEDY_CAP)
    return q2_greedy_ids(pack, prompt, no_repeat_ngram=4,
                         cache_lam=0.0)


def round_k_greedy(pack, bpe, cases, workers=4):
    cases = cases[:GREEDY_N]
    variants = [(fmt, kind) for fmt in FMTS
                for kind in SUFFIX_KINDS]
    variants.append(("l2r", "empty"))
    jobs = [(pack, fmt, kind, cases, i)
            for fmt, kind in variants for i in range(len(cases))]
    import multiprocessing as mp
    with mp.Pool(workers) as pool:
        results = pool.map(_greedy_job, jobs)
    out = {}
    for vi, (fmt, kind) in enumerate(variants):
        rows, echo = [], []
        for gen, case in zip(
                results[vi * len(cases):(vi + 1) * len(cases)],
                cases):
            # echo trim always against the REAL suffix: that is
            # what insertion at the cursor must not duplicate,
            # whatever suffix the model was shown
            fin = finish_middle(gen, bpe,
                                bpe.decode(case["suffix"]))
            rows.append((fin["ids"], fin["text"], case, bpe))
            echo.append(fin["suffix_echo_trimmed"])
        row = middle_metrics(rows)
        row["mean_suffix_echo_trimmed_chars"] = round(
            float(np.mean(echo)), 2)
        out.setdefault(fmt, {})[kind] = row
    return out


def _pct(xs, q):
    return round(float(np.percentile(np.array(xs), q)), 1)


def _timing_row(xs_ms):
    return dict(n=len(xs_ms),
                median_ms=round(float(statistics.median(xs_ms)), 1),
                p90_ms=_pct(xs_ms, 90),
                mean_ms=round(float(np.mean(xs_ms)), 1),
                min_ms=round(float(min(xs_ms)), 1),
                max_ms=round(float(max(xs_ms)), 1))


def round_l(pack, bpe, cases):
    """Latency: elf cap16/cap1, pack load, Python greedy."""
    cases = cases[:LAT_N]
    prompts = {}
    for fmt in FMTS:
        prompts[fmt] = [dict(ids=prompt_ids(fmt, c["prefix"],
                                            c["suffix"]),
                             max_new=GREEDY_CAP) for c in cases]
    for _ in range(LAT_WARMUP):
        q2_greedy_ids(pack, prompts["psm"][0], no_repeat_ngram=4)
    out = {}
    elf_ms = {}
    for fmt in FMTS:
        xs = []
        for prompt in prompts[fmt]:
            t0 = time.perf_counter()
            q2_greedy_ids(pack, prompt, no_repeat_ngram=4)
            xs.append((time.perf_counter() - t0) * 1000)
        elf_ms[fmt] = xs
        out[f"elf_cap16_{fmt}"] = _timing_row(xs)
    cap1_ms = []
    for prompt in prompts["psm"][:LAT_CAP1_N]:
        p1 = dict(prompt, max_new=1)
        t0 = time.perf_counter()
        q2_greedy_ids(pack, p1, no_repeat_ngram=4)
        cap1_ms.append((time.perf_counter() - t0) * 1000)
    out["elf_cap1_psm"] = _timing_row(cap1_ms)
    incr = [(a - b) / (GREEDY_CAP - 1) for a, b in
            zip(elf_ms["psm"][:LAT_CAP1_N], cap1_ms)]
    out["elf_incremental_ms_per_token"] = _timing_row(incr)
    load_ms, p, cfg = [], None, None
    for _ in range(LOAD_REPS):
        t0 = time.perf_counter()
        p, cfg, _ = load_int8(pack)
        load_ms.append((time.perf_counter() - t0) * 1000)
    out["python_load_int8"] = _timing_row(load_ms)
    fn = python_logits_fn(p, cfg)
    py_ms = []
    for prompt, case in zip(prompts["psm"][:LAT_PY_N],
                            cases[:LAT_PY_N]):
        t0 = time.perf_counter()
        greedy_complete(prompt, bpe, fn,
                        suffix_text=bpe.decode(case["suffix"]),
                        no_repeat_ngram=4)
        py_ms.append((time.perf_counter() - t0) * 1000)
    out["python_greedy_cap16_psm"] = _timing_row(py_ms)
    out["prompt_tokens_psm"] = _timing_row(
        [float(len(p["ids"])) for p in prompts["psm"]])
    return out


def verdicts_k(tf, greedy):
    """Apply K1-K3 bars. Pure: stub receipts in tests."""
    out = {"per_pack": {}}
    spm_k1, retention_ok, gain_short = [], [], []
    for pack in tf:
        row = {}
        for fmt in FMTS:
            nll = {k: tf[pack][fmt][k]["middle_nll"]
                   for k in SUFFIX_KINDS}
            gains = {k: round(nll[k] - nll["real"], 4)
                     for k in ("empty", "shuffled", "wrong")}
            row[fmt] = dict(
                suffix_gain_vs=gains,
                suffix_using_k1=bool(min(gains.values()) >= 0.02))
        adv = {k: round(tf[pack]["psm"][k]["middle_nll"]
                        - tf[pack]["spm"][k]["middle_nll"], 4)
               for k in SUFFIX_KINDS}
        row["spm_advantage"] = adv
        row["retention_empty"] = (
            round(adv["empty"] / adv["real"], 4)
            if adv["real"] > 0 else None)
        row["suffix_gain_spm_minus_psm"] = round(
            row["spm"]["suffix_gain_vs"]["empty"]
            - row["psm"]["suffix_gain_vs"]["empty"], 4)
        out["per_pack"][pack] = row
        spm_k1.append(row["spm"]["suffix_using_k1"])
        retention_ok.append(row["retention_empty"] is not None
                            and row["retention_empty"] >= 0.5)
        gain_short.append(row["suffix_gain_spm_minus_psm"] < -0.02)
    if all(spm_k1) and not any(gain_short):
        verdict = "spm_suffix_use_real"
    elif all(retention_ok) and (not all(spm_k1)
                                or any(gain_short)):
        verdict = "spm_prefix_continuation"
    else:
        verdict = "mixed_inconclusive"
    out["k2_verdict"] = verdict
    out["k1_spm_suffix_using_both_packs"] = bool(all(spm_k1))
    if greedy:
        adv, drop = [], []
        for pack in greedy:
            adv.append(round(
                greedy[pack]["spm"]["real"]["mean_edit_sim"]
                - greedy[pack]["psm"]["real"]["mean_edit_sim"], 4))
            drop.append(round(
                greedy[pack]["spm"]["real"]["mean_edit_sim"]
                - greedy[pack]["spm"]["wrong"]["mean_edit_sim"], 4))
        out["k3_greedy"] = dict(
            spm_sim_advantage_real_per_pack=adv,
            spm_sim_drop_real_to_wrong_per_pack=drop,
            clears_bar=bool(min(adv) >= 0.01
                            and min(drop) >= 0.01))
    return out


def verdicts_l(latency):
    """Apply L1/L2 bars. Pure: stub receipts in tests."""
    med = [latency[p]["elf_cap16_psm"]["median_ms"]
           for p in latency]
    med_spm = [latency[p]["elf_cap16_spm"]["median_ms"]
               for p in latency]
    p90 = [max(latency[p]["elf_cap16_psm"]["p90_ms"],
               latency[p]["elf_cap16_spm"]["p90_ms"])
           for p in latency]
    load = [latency[p]["python_load_int8"]["median_ms"]
            for p in latency]
    return dict(
        elf_cap16_median_ms_psm=med, elf_cap16_median_ms_spm=med_spm,
        elf_cap16_p90_ms_worst_fmt=p90,
        load_int8_median_ms=load,
        l1_debounce_viable=bool(max(med + med_spm) <= 150
                                and max(p90) <= 250),
        l1_per_keystroke=bool(max(med + med_spm) <= 50),
        l2_load_negligible=bool(max(load) <= 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-only", action="store_true")
    ap.add_argument("--l-only", action="store_true")
    ap.add_argument("--receipt",
                    default="ide_fim_eval3_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    tf, greedy, latency, case_info = {}, {}, {}, {}
    for spec in PACKS:
        bpe, cases = spec["cases"]()
        case_info[spec["name"]] = dict(
            cases=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            mean_suffix_len={kind: round(float(np.mean(
                [len(suffix_variant(cases, i, kind))
                 for i in range(len(cases))])), 1)
                for kind in SUFFIX_KINDS})
        print(spec["name"], case_info[spec["name"]], flush=True)
        if not args.l_only:
            tf[spec["name"]] = round_k_tf(spec["pack"], cases)
            for fmt in FMTS + ("l2r",):
                for kind, row in tf[spec["name"]][fmt].items():
                    print(" K-TF", spec["name"], fmt, kind,
                          row["middle_nll"], row["argmax_acc"],
                          flush=True)
            greedy[spec["name"]] = round_k_greedy(
                spec["pack"], bpe, cases)
            for fmt in FMTS + ("l2r",):
                for kind, row in greedy[spec["name"]][fmt].items():
                    print(" K-GREEDY", spec["name"], fmt, kind,
                          f"sim{row['mean_edit_sim']}",
                          f"rep6 {row['repeat6_middles']}/{row['n']}",
                          flush=True)
        if not args.k_only:
            latency[spec["name"]] = round_l(spec["pack"], bpe,
                                            cases)
            for name, row in latency[spec["name"]].items():
                print(" L", spec["name"], name,
                      f"median{row['median_ms']}ms",
                      f"p90 {row['p90_ms']}ms", flush=True)
    receipt = dict(
        kind="ide_fim_rounds_k_l", local_only=True,
        note="K suffix ablation PSM/SPM x real/shuffled/empty/"
             "wrong + l2r, TF all held + elf greedy cap16+nr4 "
             "n=48/pack, no cache; L elf cap16 end-to-end + "
             "pack-load + Python-greedy latency, sandbox CPU "
             "only, not AIO; bars pre-registered in "
             "ide_fim_eval3.py docstring before running; SPM "
             "untrained both packs; flip-vs-train-SPM is "
             "Erin's call, not decided here",
        suffix_kinds=list(SUFFIX_KINDS), greedy_n=GREEDY_N,
        greedy_cap=GREEDY_CAP, cases=case_info, tf=tf,
        greedy=greedy, latency=latency,
        verdicts=dict(
            k=verdicts_k(tf, greedy) if tf else None,
            l=verdicts_l(latency) if latency else None),
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt["verdicts"], indent=1))
    print(f"VERDICT ide fim K+L: "
          f"k2={receipt['verdicts']['k']['k2_verdict'] if tf else None} "
          f"l1_debounce="
          f"{receipt['verdicts']['l']['l1_debounce_viable'] if latency else None} "
          f"seconds={receipt['seconds']}")


if __name__ == "__main__":
    main()
