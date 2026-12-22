"""Step-0 eval harness for a Tok pack -- round Z (local only,
2026-12-22). Tok twin of step0_rust.py (round W). No training,
no pushes, AIO untouched; ready-to-run code for the cycle-7
arms in CYCLE7_PREREG.md, and for pinning the cycle-6 baseline
in the same receipt shape before any cycle-7 pack exists.

Why: ide_fim_eval3/4/5 hardcode PACKS (tok cycle6 + rust
phase-1, both every run, no pack identity in receipts, no held
bpc). The prereg bars are formulas against cycle-6 numbers
quoted in prose (L2R sim 0.4585, TF NLL 1.6049, ...). Step 0
needs ONE Tok pack, identity pinned (sha256/CRC/cfg/merges),
baselines extracted in exactly the bar shape so an arm receipt
compares mechanically (--compare).

What --run measures, same protocols/cases as K/M/N/O:
  K  ide_fim_eval3 round_k_tf + round_k_greedy (suffix ablation
     psm/spm x real/shuffled/empty/wrong + l2r, TF 75 cases,
     elf greedy cap16+nr4 n=48) -- no L latency (separate,
     quiet-load only)
  M/N ide_fim_eval4 round_m_tf + round_m_greedy_join (TF,
     greedy/join cap16, stop TF + stop-by-16/32)
  O  ide_fim_eval5 round_o (caps 8/12/16/24) + replication
     check cap16 vs M (within 0.0001 or replication_failed)
  bpc cycle6.eval_all protocol on all 10 held sets, BOTH
     header-stripped (IDE surface) and original text, from the
     int8 pack (cycle6_receipt bpc was fp32 weights; the step-0
     baseline is the served int8 pack, so a cycle-7 int8 arm
     compares apples-to-apples -- expect small deltas vs the
     fp32 receipt numbers, that is quantisation, not drift)

Bar-5 pin (prereg says "held bpc within +0.02 of cycle6"
without naming original vs stripped): this harness pins
**stripped mean_all10** -- the IDE-relevant surface, and the
one cycle 6's own verdict rule used. Original-text bpc is
recorded and reported as a descriptive delta, not a bar.
Pinned here, before any cycle-7 run exists; Erin can override
the pin before training, not after seeing arm numbers.

Default is --dry-run: validates the whole plan and writes
nothing -- pack structure/CRC via pack_inspect.py, cfg == Tok
CFG exactly, params == 1,024,000, pack merges ==
bpe_tok768_stripped.json merges (671 merges; a pack from
another tokenizer would eval garbage), elf present+executable,
tok_cases() == 75 (this also proves the author corpora the
held protocol reads are present -- on the AIO they must sit
beside this repo as they do in the sandbox, else dry-run
refuses naming the failure), receipt path free, label sane.

Usage (from anywhere; paths resolve from this file):
  python3 step0_tok.py --label cycle6
  python3 step0_tok.py --pack <cycle7b.int8.bin> --label cycle7b --run
  python3 step0_tok.py --compare step0_cycle6_receipt.json step0_cycle7b_receipt.json
Never overwrite weights_medium_cycle6.int8.bin with an arm
pack -- its K/M/O numbers are the comparison history.
"""
import argparse, collections, json, os, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from step0_rust import _LABEL_RE, loadavg  # shared, tested there

TOK_CFG = dict(vocab=771, d=224, layers=2, heads=7, ctx=256,
               mlp=496)
TOK_PARAMS = 1024000
TOKENIZER = "bpe_tok768_stripped.json"
EXPECTED_CASES = 75


def build_plan(pack, receipt, label):
    """Validate everything --run needs. Pure-ish: reads only."""
    errors, warnings = [], []
    plan = dict(pack=os.path.abspath(pack),
                receipt=os.path.abspath(receipt), label=label,
                loadavg=loadavg(), ncpu=os.cpu_count(),
                estimate="8-15 min (K/M/N/O elf+TF on 75 cases "
                         "+ 10 held bpc x2), load dependent")
    if not _LABEL_RE.match(label or ""):
        errors.append(f"label {label!r} must match "
                      f"{_LABEL_RE.pattern}")
    if os.path.realpath(pack) == os.path.realpath(receipt):
        errors.append("receipt path is the pack path")
    if os.path.exists(receipt):
        errors.append(f"receipt exists, refusing to overwrite: "
                      f"{receipt}")
    elf = os.path.join(ROOT, "tok_ai_mini_q2.elf")
    plan["elf"] = elf
    if not (os.path.isfile(elf) and os.access(elf, os.X_OK)):
        errors.append(f"Q2 elf missing/not executable: {elf}")
    tok_json = os.path.join(ROOT, TOKENIZER)
    if not os.path.isfile(tok_json):
        errors.append(f"tokenizer missing: {tok_json}")
    if not os.path.isfile(pack):
        errors.append(f"pack missing: {pack}")
        plan["errors"], plan["warnings"] = errors, warnings
        plan["ok"] = False
        return plan
    from pack_inspect import inspect_pack
    rep = inspect_pack(pack, expect_cfg=TOK_CFG,
                       expect_params=TOK_PARAMS)
    plan["pack_inspect"] = {k: rep[k] for k in
                            ("magic", "size", "sha256", "cfg",
                             "params", "crc", "ok")}
    plan["pack_inspect"]["merges"] = rep["merges"]["count"] \
        if rep["merges"] else None
    plan["pack_inspect"]["tokens"] = rep["tokens"]["count"] \
        if rep["tokens"] else None
    for e in rep["errors"]:
        errors.append(f"pack @{e['offset']}: {e['error']}")
    for wn in rep["warnings"]:
        warnings.append(f"pack: {wn['warning']}")
    if rep["magic"] != "TOKGPTQ2":
        errors.append(f"pack magic {rep['magic']}, step-0 evals "
                      "serve the int8 TOKGPTQ2 pack (pack the "
                      "fp32 weights with int8_pack.py first)")
    if rep["merges"] and os.path.isfile(tok_json):
        want = [list(m) for m in
                json.load(open(tok_json))["merges"]]
        if rep["merges"]["pairs"] != want:
            errors.append(f"pack merges != {TOKENIZER} merges "
                          "(wrong tokenizer pack? rust pack?)")
        else:
            plan["merges_match_tokenizer"] = True
    if not errors:
        os.chdir(ROOT)  # ide_fim_eval paths are ROOT-relative
        try:
            from ide_fim_eval import tok_cases
            bpe, cases = tok_cases()
        except Exception as e:  # corpora absent on this box etc
            errors.append(f"tok_cases() failed ({type(e).__name__}: "
                          f"{e}); the held protocol needs the "
                          "author corpora beside this repo")
        else:
            plan["cases"] = dict(
                n=len(cases),
                sources=dict(collections.Counter(
                    c["source"] for c in cases)),
                greedy_n=min(48, len(cases)))
            if len(cases) != EXPECTED_CASES:
                errors.append(f"tok_cases()={len(cases)}, protocol "
                              f"is {EXPECTED_CASES} held blocks")
    la = plan["loadavg"]
    if la and plan["ncpu"] and la[0] > plan["ncpu"]:
        warnings.append(f"loadavg1 {la[0]} > ncpu {plan['ncpu']}: "
                        "quality numbers are deterministic, "
                        "wall time will stretch")
    plan["errors"], plan["warnings"] = errors, warnings
    plan["ok"] = not errors
    return plan


def eval_bpc_tok(pack):
    """cycle6.eval_all protocol, stripped + original, int8 pack.
    Held encoding mirrors cycle6.pools_and_held exactly."""
    import numpy as np
    from bpe import sanitize
    from cycle6 import eval_all, load_texts, strip_headers
    from ide_fim import load_fim_bpe
    from int8_pack import load_int8
    p, cfg, _ = load_int8(pack)
    assert {k: cfg[k] for k in TOK_CFG} == TOK_CFG, cfg
    bpe = load_fim_bpe(os.path.join(ROOT, TOKENIZER))
    _, held_texts, _, _ = load_texts()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    held_orig = {label: (enc(text), len(sanitize(text)))
                 for label, text in held_texts.items()}
    held_strip = {label: (enc(strip_headers(text)),
                          len(sanitize(strip_headers(text))))
                  for label, text in held_texts.items()}
    return dict(
        stripped=eval_all(p, cfg, held_strip),
        original=eval_all(p, cfg, held_orig),
        held_tokens_stripped={k: int(len(v[0]))
                              for k, v in held_strip.items()},
        note="int8 pack; cycle6_receipt bpc was fp32 weights")


def extract_baselines(parts):
    """Flat prereg-bar shape (CYCLE7_PREREG.md bars 1-5). Pure."""
    k_tf, k_g = parts["k_tf"], parts["k_greedy"]
    m_tf, m_g = parts["m_tf"], parts["m_greedy"]
    join, stop_tf = parts["join"], parts["stop_tf"]
    stop_g, bpc = parts["stop_greedy"], parts["bpc"]
    out = {}
    for fmt in ("psm", "spm"):
        for kind in ("empty", "shuffled", "wrong"):
            out[f"{fmt}_suffix_gain_vs_{kind}"] = round(
                k_tf[fmt][kind]["middle_nll"]
                - k_tf[fmt]["real"]["middle_nll"], 4)
        out[f"{fmt}_tf_nll"] = m_tf[fmt]["middle_nll"]
        out[f"{fmt}_sim_cap16"] = m_g[fmt]["mean_edit_sim"]
        out[f"{fmt}_join_gap_closed_cap16"] = \
            join[fmt]["join_gap_closed_vs_oracle"]
        out[f"{fmt}_stop_argmax_rate"] = \
            stop_tf[fmt]["after_mid_argmax_stop_rate"]
        out[f"{fmt}_stop_by_32_rate"] = \
            stop_g[fmt]["stop_by_32_rate"]
    out["l2r_tf_nll"] = m_tf["l2r"]["middle_nll"]
    out["l2r_sim_cap16"] = m_g["l2r"]["mean_edit_sim"]
    out["k3_spm_sim_real"] = k_g["spm"]["real"]["mean_edit_sim"]
    out["k3_spm_sim_wrong"] = k_g["spm"]["wrong"]["mean_edit_sim"]
    out["k3_spm_sim_drop_real_to_wrong"] = round(
        out["k3_spm_sim_real"] - out["k3_spm_sim_wrong"], 4)
    # bar-5 pin: stripped mean_all10 (see module docstring)
    out["held_stripped_mean_all10_bpc"] = \
        bpc["stripped"]["mean_all10"]
    out["held_stripped_author_mean_bpc"] = \
        bpc["stripped"]["author_mean"]
    out["held_stripped_primary_bpc"] = bpc["stripped"]["primary"]
    out["held_original_mean_all10_bpc"] = \
        bpc["original"]["mean_all10"]
    return out


def compare(base, cand):
    """CYCLE7_PREREG bars 1-5, candidate vs step-0 baseline.
    Pure. base/cand are receipts (or dicts with 'baselines')."""
    b, c = base["baselines"], cand["baselines"]
    bars = {}
    bars["1_suffix_use"] = bool(
        all(c[f"spm_suffix_gain_vs_{k}"] >= 0.02
            for k in ("empty", "shuffled", "wrong"))
        and c["k3_spm_sim_drop_real_to_wrong"] >= 0.01)
    bars["2_completion"] = bool(
        c["spm_sim_cap16"] >= b["l2r_sim_cap16"] - 0.01
        and c["spm_tf_nll"] <= b["l2r_tf_nll"] + 0.02)
    bars["3_join"] = bool(
        (c["spm_join_gap_closed_cap16"] or 0) > 0)
    bars["4_stop"] = bool(c["spm_stop_argmax_rate"] >= 0.5
                          and c["spm_stop_by_32_rate"] >= 0.5)
    bars["5_guards"] = bool(
        c["l2r_tf_nll"] <= b["l2r_tf_nll"] + 0.02
        and c["held_stripped_mean_all10_bpc"]
        <= b["held_stripped_mean_all10_bpc"] + 0.02)
    if bars["1_suffix_use"] and bars["2_completion"] \
            and bars["3_join"]:
        verdict = "suffix_use_taught"
    elif bars["2_completion"]:
        verdict = "completion_only"
    else:
        verdict = "no_gain"
    same = base.get("pack", {}).get("sha256") is not None and \
        base.get("pack", {}).get("sha256") == \
        cand.get("pack", {}).get("sha256")
    return dict(
        bars=bars, verdict=verdict,
        same_pack_sha256=bool(same),
        descriptive_deltas=dict(
            held_original_mean_all10_bpc=round(
                c["held_original_mean_all10_bpc"]
                - b["held_original_mean_all10_bpc"], 4),
            held_stripped_author_mean_bpc=round(
                c["held_stripped_author_mean_bpc"]
                - b["held_stripped_author_mean_bpc"], 4)),
        note="same pack compared to itself" if same else
             "bars from CYCLE7_PREREG.md; bar 5 pins stripped "
             "mean_all10 bpc; cap16 stays unless bar 4 clears; "
             "SPM default flip is Erin's call even on "
             "suffix_use_taught")


def run_step0(pack, receipt, label, allow_busy=False):
    plan = build_plan(pack, receipt, label)
    if not plan["ok"]:
        raise ValueError("step-0 plan refused: "
                         + "; ".join(plan["errors"]))
    la, ncpu = plan["loadavg"], plan["ncpu"] or 1
    if la and la[0] > 2 * ncpu and not allow_busy:
        raise ValueError(
            f"loadavg1 {la[0]} > 2*ncpu {2 * ncpu}; quality is "
            "deterministic but pools will crawl -- rerun quiet "
            "or pass --allow-busy")
    os.chdir(ROOT)
    from ide_fim_eval import tok_cases
    from ide_fim_eval3 import round_k_greedy, round_k_tf
    from ide_fim_eval4 import round_m_greedy_join, round_m_tf
    from ide_fim_eval5 import round_o
    pack_abs = os.path.abspath(pack)
    bpe, cases = tok_cases()
    t0, stages = time.time(), {}

    def stage(name, fn):
        s = time.time()
        out = fn()
        stages[name] = round(time.time() - s, 1)
        print(f" step0 {name} done {stages[name]}s", flush=True)
        return out

    parts = {}
    parts["k_tf"] = stage("k_tf", lambda: round_k_tf(pack_abs, cases))
    parts["k_greedy"] = stage(
        "k_greedy", lambda: round_k_greedy(pack_abs, bpe, cases))
    parts["m_tf"], parts["stop_tf"] = stage(
        "m_tf", lambda: round_m_tf(pack_abs, cases))
    (parts["m_greedy"], parts["join"], parts["join_baselines"],
     parts["stop_greedy"]) = stage(
        "m_greedy_join",
        lambda: round_m_greedy_join(pack_abs, bpe, cases))
    parts["caps_rows"], parts["caps_join_baselines"], \
        parts["caps_stopped"] = stage(
            "o_caps", lambda: round_o(pack_abs, bpe, cases))
    parts["bpc"] = stage("bpc", lambda: eval_bpc_tok(pack_abs))
    repl = {}
    for fmt in ("psm", "spm", "l2r"):
        row = parts["caps_rows"][fmt]["16"]
        repl[fmt] = dict(
            sim_delta=round(row["mean_edit_sim"]
                            - parts["m_greedy"][fmt]
                            ["mean_edit_sim"], 4),
            join_tf_delta=round(row["join_tf_nll"]
                                - parts["join"][fmt]
                                ["join_tf_nll"], 4))
    repl_ok = all(abs(v["sim_delta"]) <= 0.0001
                  and abs(v["join_tf_delta"]) <= 0.0001
                  for v in repl.values())
    receipt_doc = dict(
        kind="step0_tok_baseline", local_only=True, label=label,
        note="K/M/N/O protocols on one Tok pack + held bpc "
             "(stripped+original); baselines are the "
             "CYCLE7_PREREG bar inputs, bar 5 pinned to "
             "stripped mean_all10; no latency (quiet-load "
             "round); default stays PSM cap16 until Erin "
             "picks an arm/flip",
        pack=plan["pack_inspect"], pack_path=pack_abs,
        cases=plan["cases"], parts=parts,
        baselines=extract_baselines(parts),
        replication_o_vs_m=dict(rows=repl, ok=repl_ok),
        loadavg_start=plan["loadavg"], loadavg_end=loadavg(),
        stage_seconds=stages,
        seconds=round(time.time() - t0, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if os.path.exists(receipt):
        raise ValueError(f"receipt appeared during run, refusing "
                         f"to overwrite: {receipt}")
    tmp = receipt + ".tmp"
    with open(tmp, "w") as f:
        json.dump(receipt_doc, f, indent=1)
    os.rename(tmp, receipt)
    return receipt_doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack",
                    default=os.path.join(
                        ROOT, "weights_medium_cycle6.int8.bin"))
    ap.add_argument("--label", default="cycle6")
    ap.add_argument("--receipt",
                    help="default step0_<label>_receipt.json")
    ap.add_argument("--run", action="store_true",
                    help="actually eval (default: dry-run plan, "
                         "writes nothing)")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--compare", nargs=2,
                    metavar=("BASE", "CAND"))
    args = ap.parse_args(argv)
    if args.compare:
        base, cand = (json.load(open(p)) for p in args.compare)
        out = compare(base, cand)
        print(json.dumps(out, indent=1))
        print(f"VERDICT step0-tok compare: {out['verdict']}")
        return 0
    receipt = args.receipt or os.path.join(
        ROOT, f"step0_{args.label}_receipt.json")
    if not args.run:
        plan = build_plan(args.pack, receipt, args.label)
        print(json.dumps(plan, indent=1))
        print("VERDICT step0-tok dry-run "
              + ("OK (nothing written; add --run to eval)"
                 if plan["ok"] else "REFUSED"))
        return 0 if plan["ok"] else 2
    try:
        doc = run_step0(args.pack, receipt, args.label,
                        allow_busy=args.allow_busy)
    except ValueError as e:
        print(f"step0_tok: {e}", file=sys.stderr)
        print("VERDICT step0-tok REFUSED")
        return 2
    print(json.dumps(doc["baselines"], indent=1))
    print(f"VERDICT step0-tok {args.label}: replication_ok="
          f"{doc['replication_o_vs_m']['ok']} "
          f"seconds={doc['seconds']} receipt={receipt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
