"""Elf latency profiler -- round AB (local only, 2026-12-22).

Prices the elf-per-request shape the IDE would actually pay
(native-wiring slice 4): spawn + pack load + BPE/prompt build
+ prefill + greedy decode, per request, no daemon. Round L
measured --greedy-ids under loadavg ~3.7-4.4 and its bars
failed as measured (cap1 median > cap16: contention, not
decode cost); re-measure was owed quiet-only ever since.
Round AA added --greedy-fim text mode, so this profiler also
prices fim-vs-ids overhead (elf-side BPE + file reads vs a
host-built id list) on identical cases.

Quiet gate, load-bearing: --run REFUSES unless loadavg1 <= 1.0
(QUIET_LOAD1) at start; --force-load runs anyway but the
receipt is stamped quiet=false and bars get no verdict --
contended numbers must never read as a pass/fail again.
Load is re-checked at the end; a run that started quiet and
ended contended is stamped quiet=false too.

Matrix per pack (interleaved rounds, order rotated each round,
warmup rounds discarded): --dump (load floor), --greedy-fim
cap16 and --greedy-ids cap16 at small/medium/full prompt
sizes (full = budget-filled 240 prompt tokens + cap16 = ctx),
cap1 at full size for both modes (decode ms/token estimate =
(cap16-cap1)/15 on medians; negative = still contended).
Bars (round L, unchanged): L1 fim cap16 full median <=150ms
and p90 <=250ms; L2 load floor median <=100ms. Verdicts only
on a quiet receipt. Sandbox numbers never extrapolate to the
AIO; AIO measurement is Erin's go, on her box.

Default is --dry-run: validates elf/packs/cases, prints the
plan and current load, writes nothing, runs no elf timing.

Usage:
  python3 elf_latency.py                      # dry-run plan
  python3 elf_latency.py --run                # quiet-gated
  python3 elf_latency.py --run --reps 21 --receipt elf_latency_receipt.json
  python3 elf_latency.py --run --tok-only
"""
import argparse, hashlib, json, os, statistics, subprocess
import sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

QUIET_LOAD1 = 1.0
L1_MEDIAN_MS, L1_P90_MS, L2_LOAD_MS = 150.0, 250.0, 100.0
ELF = os.path.join(ROOT, "tok_ai_mini_q2.elf")
PACKS = [
    dict(name="tok", pack=os.path.join(
        ROOT, "weights_medium_cycle6.int8.bin"),
        bpe=os.path.join(ROOT, "bpe_tok768_stripped.json")),
    dict(name="rust", pack=os.path.join(
        ROOT, "..", "rust-ai-mini", "weights_rust_phase1.int8.bin"),
        bpe=os.path.join(ROOT, "..", "rust-ai-mini", "tokenizer",
                         "rust_bpe768.json")),
]
_LINE = "let alpha_beta_gamma = compute_value(x, y);\n"
_LINE2 = "print(alpha_beta_gamma + delta_epsilon);\n"
# (label, prefix repeats, suffix repeats); full overflows the
# budget on purpose so build_prompt truncates to exactly 240
SIZES = [("small", 1, 1), ("medium", 3, 2), ("full", 60, 60)]


def loadavg():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return [None, None, None]


def is_quiet(load=None):
    load = loadavg() if load is None else load
    return load[0] is not None and load[0] <= QUIET_LOAD1


def stats_ms(samples_s):
    ms = sorted(s * 1000.0 for s in samples_s)
    n = len(ms)
    # nearest-rank p90
    p90 = ms[min(n - 1, max(0, int(0.9 * n + 0.999999) - 1))]
    return dict(n=n, median_ms=round(statistics.median(ms), 1),
                p90_ms=round(p90, 1), min_ms=round(ms[0], 1),
                mean_ms=round(sum(ms) / n, 1))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cases(pack_cfg):
    """Cases with exact prompt-token counts for this pack's BPE."""
    from ide_fim import build_prompt, load_fim_bpe
    bpe = load_fim_bpe(pack_cfg["bpe"])
    cases = []
    for label, pre_n, suf_n in SIZES:
        pre, suf = _LINE * pre_n, _LINE2 * suf_n
        prompt = build_prompt(bpe, pre, suf, fmt="psm", ctx=256,
                              max_new=16)
        cases.append(dict(size=label, prefix=pre, suffix=suf,
                          prompt_tokens=prompt["prompt_tokens"],
                          prompt_ids=prompt["ids"]))
    return cases


def build_configs(pack_cfg, cases, td):
    """(label, cmd) list: dump floor, fim/ids cap16 per size,
    fim/ids cap1 at full. Prefix/suffix files written once;
    per-request file writing by the host is excluded (slice-4
    host cost, not elf cost) and noted in the receipt."""
    pack = pack_cfg["pack"]
    configs = [("dump", [ELF, "--dump", pack])]
    for case in cases:
        pre_p = os.path.join(td, f"{pack_cfg['name']}-{case['size']}-pre")
        suf_p = os.path.join(td, f"{pack_cfg['name']}-{case['size']}-suf")
        open(pre_p, "w").write(case["prefix"])
        open(suf_p, "w").write(case["suffix"])
        ids_arg = ",".join(str(i) for i in case["prompt_ids"])
        configs.append((f"fim16-{case['size']}",
                        [ELF, "--greedy-fim", pack, pre_p, suf_p,
                         "16", "psm", "4", "0"]))
        configs.append((f"ids16-{case['size']}",
                        [ELF, "--greedy-ids", pack, ids_arg,
                         "16", "1", "4", "0"]))
        if case["size"] == "full":
            configs.append(("fim1-full",
                            [ELF, "--greedy-fim", pack, pre_p, suf_p,
                             "1", "psm", "4", "0"]))
            configs.append(("ids1-full",
                            [ELF, "--greedy-ids", pack, ids_arg,
                             "1", "1", "4", "0"]))
    return configs


def run_one(cmd):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"elf failed ({r.returncode}): "
                           f"{' '.join(cmd[:3])}... {r.stdout.strip()}")
    return dt


def measure(configs, reps, warmup, runner=run_one):
    """Interleaved rounds, rotated order; warmup rounds dropped."""
    samples = {label: [] for label, _ in configs}
    for rnd in range(warmup + reps):
        order = configs[rnd % len(configs):] + configs[:rnd % len(configs)]
        for label, cmd in order:
            dt = runner(cmd)
            if rnd >= warmup:
                samples[label].append(dt)
    return {label: stats_ms(s) for label, s in samples.items()}


def verdicts(results, quiet):
    """Round-L bars per pack; no verdict unless quiet."""
    out = {}
    for name, res in results.items():
        if not quiet:
            out[name] = dict(L1="not_quiet_no_verdict",
                             L2="not_quiet_no_verdict")
            continue
        fim = res["fim16-full"]
        out[name] = dict(
            L1=("pass" if fim["median_ms"] <= L1_MEDIAN_MS
                and fim["p90_ms"] <= L1_P90_MS else "fail"),
            L2=("pass" if res["dump"]["median_ms"] <= L2_LOAD_MS
                else "fail"))
    return out


def decode_ms_per_token(res, mode):
    return round((res[f"{mode}16-full"]["median_ms"]
                  - res[f"{mode}1-full"]["median_ms"]) / 15.0, 2)


def plan(packs):
    errors = []
    if not (os.path.exists(ELF) and os.access(ELF, os.X_OK)):
        errors.append(f"elf missing/not executable: {ELF}")
    rows = []
    for cfg in packs:
        for key in ("pack", "bpe"):
            if not os.path.exists(cfg[key]):
                errors.append(f"{cfg['name']} {key} missing: {cfg[key]}")
        if errors:
            continue
        cases = build_cases(cfg)
        rows.append(dict(name=cfg["name"], pack=cfg["pack"],
                         cases=[dict(size=c["size"],
                                     prompt_tokens=c["prompt_tokens"])
                                for c in cases]))
    return errors, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true",
                    help="measure (default: dry-run plan only)")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--receipt", default=os.path.join(
        ROOT, "elf_latency_receipt.json"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force-load", action="store_true",
                    help="run despite load; receipt stamped not quiet")
    ap.add_argument("--tok-only", action="store_true")
    ap.add_argument("--rust-only", action="store_true")
    args = ap.parse_args(argv)
    packs = [p for p in PACKS
             if not (args.tok_only and p["name"] != "tok")
             and not (args.rust_only and p["name"] != "rust")]
    if args.reps < 5:
        ap.error("--reps < 5: p90 would be noise")
    errors, rows = plan(packs)
    load = loadavg()
    print(f"loadavg {load} quiet={is_quiet(load)} "
          f"(gate load1<={QUIET_LOAD1})")
    for row in rows:
        print(row["name"], row["pack"],
              [(c["size"], c["prompt_tokens"]) for c in row["cases"]])
    n_configs = 1 + 2 * len(SIZES) + 2
    print(f"configs/pack {n_configs} reps {args.reps} "
          f"warmup {args.warmup} elf runs "
          f"{len(packs) * n_configs * (args.reps + args.warmup)}")
    if errors:
        for e in errors:
            print("PLAN ERROR:", e)
        print("VERDICT elf latency: PLAN FAILED")
        return 1
    if not args.run:
        print("dry-run only: nothing timed, nothing written; "
              "--run measures (quiet-gated)")
        print("VERDICT elf latency: DRY-RUN OK")
        return 0
    quiet_start = is_quiet(load)
    if not quiet_start and not args.force_load:
        print(f"REFUSE not quiet: loadavg1 {load[0]} > {QUIET_LOAD1}; "
              "re-run when load drops, or --force-load for a "
              "stamped-not-quiet receipt")
        print("VERDICT elf latency: REFUSED NOT QUIET")
        return 2
    if os.path.exists(args.receipt) and not args.overwrite:
        print(f"REFUSE receipt exists: {args.receipt} "
              "(--overwrite to replace)")
        print("VERDICT elf latency: REFUSED RECEIPT EXISTS")
        return 2
    results, identities = {}, {}
    with tempfile.TemporaryDirectory(prefix="elf-lat-") as td:
        for cfg in packs:
            cases = build_cases(cfg)
            configs = build_configs(cfg, cases, td)
            results[cfg["name"]] = measure(configs, args.reps,
                                           args.warmup)
            identities[cfg["name"]] = dict(
                pack=cfg["pack"], pack_sha256=sha256(cfg["pack"]),
                prompt_tokens={c["size"]: c["prompt_tokens"]
                               for c in cases})
    load_end = loadavg()
    quiet = quiet_start and is_quiet(load_end)
    receipt = dict(
        kind="elf_latency", local_only=True, quiet=quiet,
        load_start=load, load_end=load_end, quiet_gate=QUIET_LOAD1,
        reps=args.reps, warmup=args.warmup,
        elf=ELF, elf_sha256=sha256(ELF), packs=identities,
        results=results,
        decode_ms_per_token={
            name: dict(fim=decode_ms_per_token(res, "fim"),
                       ids=decode_ms_per_token(res, "ids"))
            for name, res in results.items()},
        fim_minus_ids_median_ms={
            name: {size: round(res[f"fim16-{size}"]["median_ms"]
                               - res[f"ids16-{size}"]["median_ms"], 1)
                   for size, _, _ in SIZES}
            for name, res in results.items()},
        bars=dict(L1_median_ms=L1_MEDIAN_MS, L1_p90_ms=L1_P90_MS,
                  L2_load_ms=L2_LOAD_MS),
        verdicts=verdicts(results, quiet),
        note="elf spawn+load+prefill+decode per request; host "
             "temp-file writing excluded; sandbox CPU only, "
             "never extrapolate to the AIO",
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(args.receipt, "w") as f:
        json.dump(receipt, f, indent=1)
    for name, res in results.items():
        for label in sorted(res):
            s = res[label]
            print(f"{name} {label}: median {s['median_ms']}ms "
                  f"p90 {s['p90_ms']}ms min {s['min_ms']}ms n={s['n']}")
        print(f"{name} verdicts {receipt['verdicts'][name]} "
              f"decode ms/tok {receipt['decode_ms_per_token'][name]} "
              f"fim-ids {receipt['fim_minus_ids_median_ms'][name]}")
    print(f"receipt {args.receipt} quiet={quiet}")
    print(f"VERDICT elf latency: quiet={quiet} "
          f"{receipt['verdicts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
