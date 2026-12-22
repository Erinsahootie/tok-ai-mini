"""Step-0 eval harness for the AIO-12k rust pack -- round W
(local only, 2026-12-22). No training, no pushes, AIO untouched
by this round; this is the ready-to-run code for when the 12k
pack exists (RUST_CYCLE7_PREREG.md: "measuring them is step 0
for every arm", bars are formulas against that pack).

Gap this closes: ide_fim_eval3/4/5 hardcode PACKS (tok cycle6 +
sandbox 600-step rust pack, both packs every run, no pack
identity in receipts, no held/probe bpc). Step 0 needs ONE pack
(the 12k), rust only, identity pinned, baselines extracted in
exactly the prereg-bar shape so a later arm receipt compares
mechanically (--compare).

What --run measures, same protocols/cases as K/M/N/O:
  K  ide_fim_eval3 round_k_tf + round_k_greedy (suffix ablation
     psm/spm x real/shuffled/empty/wrong + l2r, TF 80 cases,
     elf greedy cap16+nr4 n=48) -- no L latency (separate,
     quiet-load only)
  M/N ide_fim_eval4 round_m_tf + round_m_greedy_join (TF,
     greedy/join cap16, stop TF + stop-by-16/32)
  O  ide_fim_eval5 round_o (caps 8/12/16/24) + replication
     check cap16 vs M (sim + join TF within 0.0001 or the
     receipt says replication_failed, loudly)
  bpc phase-1 held (pluto/risky/rustos/RustyIDE) + rustv probe,
     train_rust.eval_bpc protocol (ctx256 non-overlapping
     windows, cap 30000 tokens/split, char-weighted held mean)
Receipt: pack sha256/size/CRC/cfg/merges, case sources, every
raw part, flat `baselines` dict, loadavg, seconds. Written
tmp+rename, refuses to overwrite an existing receipt or to
write onto the pack. ~864 elf calls + ~1200 TF forwards:
estimate 8-15 min sandbox/AIO, load dependent (both-pack
K+L/M/O receipts were 746/346/241 s in sandbox).

Default is --dry-run: validates the whole plan and writes
nothing -- pack structure/CRC via pack_inspect.py (round X,
identical copy in both repos like int8_pack.py; rust dir is NOT
put on sys.path, its model2/bpe names collide with tok's),
cfg == rust CFG exactly,
params == 1,024,000, pack merges == tokenizer/rust_bpe768.json
merges (a pack from another tokenizer would eval garbage),
FIM specials tail, elf present+executable, encoded held/probe
present, rust_cases() == 80, receipt path free, label sane.

Usage (from anywhere; paths resolve from this file):
  python3 step0_rust.py --pack ../rust-ai-mini/weights_rust_phase1.int8.bin --label sandbox600
  python3 step0_rust.py --pack <aio12k.int8.bin> --label aio12k --run
  python3 step0_rust.py --compare step0_aio12k_receipt.json arm_receipt.json
On the AIO this needs tok-ai-model + rust-ai-mini siblings and
tok_ai_mini_q2.elf built there; in the sandbox it needs the 12k
pack copied in under a NEW name (never overwrite the sandbox
600-step pack -- its K/M/O numbers are the comparison history).
"""
import argparse, collections, json, os, re, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
RUST = os.path.normpath(os.path.join(ROOT, "..", "rust-ai-mini"))
sys.path.insert(0, ROOT)

RUST_CFG = dict(vocab=771, d=224, layers=2, heads=7, ctx=256,
                mlp=496)
RUST_PARAMS = 1024000
HELD_SPLITS = ["pluto_held", "risky_held", "rustos_held",
               "RustyIDE_held"]
BPC_CAP = 30000
_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


def loadavg():
    try:
        return [round(float(x), 2)
                for x in open("/proc/loadavg").read().split()[:3]]
    except OSError:
        return None


def build_plan(pack, receipt, label):
    """Validate everything --run needs. Pure-ish: reads only."""
    errors, warnings = [], []
    plan = dict(pack=os.path.abspath(pack),
                receipt=os.path.abspath(receipt), label=label,
                loadavg=loadavg(), ncpu=os.cpu_count(),
                estimate="8-15 min (864 elf calls + ~1200 TF "
                         "forwards + bpc), load dependent")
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
    for split in HELD_SPLITS + ["rustv_probe"]:
        path = os.path.join(RUST, "encoded", split + ".npy")
        if not os.path.isfile(path):
            errors.append(f"encoded split missing: {path}")
    tok_json = os.path.join(RUST, "tokenizer", "rust_bpe768.json")
    if not os.path.isfile(tok_json):
        errors.append(f"tokenizer missing: {tok_json}")
    if not os.path.isfile(pack):
        errors.append(f"pack missing: {pack}")
        plan["errors"], plan["warnings"] = errors, warnings
        plan["ok"] = False
        return plan
    from pack_inspect import inspect_pack
    rep = inspect_pack(pack, expect_cfg=RUST_CFG,
                       expect_params=RUST_PARAMS)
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
            errors.append("pack merges != tokenizer/"
                          "rust_bpe768.json merges (wrong "
                          "tokenizer pack?)")
        else:
            plan["merges_match_tokenizer"] = True
    if not errors:
        os.chdir(ROOT)  # ide_fim_eval paths are ROOT-relative
        from ide_fim_eval import rust_cases
        bpe, cases = rust_cases()
        plan["cases"] = dict(
            n=len(cases),
            sources=dict(collections.Counter(
                c["source"] for c in cases)),
            greedy_n=min(48, len(cases)))
        if len(cases) != 80:
            errors.append(f"rust_cases()={len(cases)}, protocol "
                          "is 80 held spans")
    la = plan["loadavg"]
    if la and plan["ncpu"] and la[0] > plan["ncpu"]:
        warnings.append(f"loadavg1 {la[0]} > ncpu {plan['ncpu']}: "
                        "quality numbers are deterministic, "
                        "wall time will stretch")
    plan["errors"], plan["warnings"] = errors, warnings
    plan["ok"] = not errors
    return plan


def eval_bpc_splits(pack):
    """train_rust.eval_bpc protocol, local copy (importing
    train_rust would pull rust model2/bpe name collisions)."""
    import numpy as np
    from ide_fim import load_fim_bpe
    from int8_pack import load_int8
    from model2 import forward
    p, cfg, _ = load_int8(pack)
    assert {k: cfg[k] for k in RUST_CFG} == RUST_CFG, cfg
    bpe = load_fim_bpe(os.path.join(
        RUST, "tokenizer", "rust_bpe768.json"))
    tok_lens = np.array([len(t) for t in bpe.tokens])
    out = {}
    for split in HELD_SPLITS + ["rustv_probe"]:
        toks = np.load(os.path.join(
            RUST, "encoded", split + ".npy"))[:BPC_CAP]
        T = cfg["ctx"]
        tot_nll = tot_tok = tot_chars = 0
        for s in range(0, len(toks) - T - 1, T):
            idx, tgt = toks[s:s + T][None], toks[s + 1:s + T + 1][None]
            loss, _ = forward(p, cfg, idx, tgt)
            tot_nll += float(loss) * T
            tot_tok += T
            tot_chars += int(tok_lens[tgt[0]].sum())
        out[split] = dict(
            bits_per_char=round(tot_nll / np.log(2) / tot_chars, 4),
            nll_per_token=round(tot_nll / tot_tok, 4),
            eval_tokens=int(tot_tok), eval_chars=int(tot_chars))
    held = [out[s] for s in HELD_SPLITS]
    out["held_mean_bpc"] = round(
        sum(v["bits_per_char"] * v["eval_chars"] for v in held)
        / sum(v["eval_chars"] for v in held), 4)
    out["cap_tokens_per_split"] = BPC_CAP
    return out


def extract_baselines(parts):
    """Flat prereg-bar shape. Pure: stub parts in tests."""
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
    out["held_mean_bpc"] = bpc["held_mean_bpc"]
    out["rustv_probe_bpc"] = bpc["rustv_probe"]["bits_per_char"]
    return out


def compare(base, cand):
    """Prereg bars 1-5, candidate vs step-0 baseline. Pure.
    base/cand are receipts (or dicts with 'baselines')."""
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
        and c["held_mean_bpc"] <= b["held_mean_bpc"] + 0.02
        and c["rustv_probe_bpc"] <= b["rustv_probe_bpc"] + 0.02)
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
    return dict(bars=bars, verdict=verdict,
                same_pack_sha256=bool(same),
                note="same pack compared to itself" if same else
                     "bars from RUST_CYCLE7_PREREG.md; cap16 "
                     "stays unless bar 4 also clears")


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
    from ide_fim_eval import rust_cases
    from ide_fim_eval3 import round_k_greedy, round_k_tf
    from ide_fim_eval4 import round_m_greedy_join, round_m_tf
    from ide_fim_eval5 import round_o
    pack_abs = os.path.abspath(pack)
    bpe, cases = rust_cases()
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
    parts["bpc"] = stage("bpc", lambda: eval_bpc_splits(pack_abs))
    # O cap16 must replicate M cap16 (same greedy prefix property)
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
        kind="step0_rust_baseline", local_only=True, label=label,
        note="K/M/N/O protocols on one rust pack + held/probe "
             "bpc; baselines are the RUST_CYCLE7_PREREG bar "
             "inputs; no latency (quiet-load round); default "
             "stays PSM cap16 until Erin picks an arm",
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
                        RUST, "weights_rust_phase1.int8.bin"))
    ap.add_argument("--label", default="aio12k")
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
        print(f"VERDICT step0 compare: {out['verdict']}")
        return 0
    receipt = args.receipt or os.path.join(
        ROOT, f"step0_{args.label}_receipt.json")
    if not args.run:
        plan = build_plan(args.pack, receipt, args.label)
        print(json.dumps(plan, indent=1))
        print("VERDICT step0 dry-run "
              + ("OK (nothing written; add --run to eval)"
                 if plan["ok"] else "REFUSED"))
        return 0 if plan["ok"] else 2
    try:
        doc = run_step0(args.pack, receipt, args.label,
                        allow_busy=args.allow_busy)
    except ValueError as e:
        print(f"step0_rust: {e}", file=sys.stderr)
        print("VERDICT step0 REFUSED")
        return 2
    print(json.dumps(doc["baselines"], indent=1))
    print(f"VERDICT step0 {args.label}: replication_ok="
          f"{doc['replication_o_vs_m']['ok']} "
          f"seconds={doc['seconds']} receipt={receipt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
