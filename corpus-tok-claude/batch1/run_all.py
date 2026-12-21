#!/usr/bin/env python3
"""Compile and run every program, compare to manifest.json.
Usage: TOKC=/path/to/tokc.py python3 run_all.py [--target x86_64] [--no-opt] [--selfhost-bin ./tokc]
Failures print id, stage (compile/run/stdout/exit/stderr) and the first diff.
"""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
tokc = os.environ.get("TOKC", "tokc.py")
target = "x86_64"
extra = []
args = sys.argv[1:]
if "--target" in args: target = args[args.index("--target") + 1]
if "--no-opt" in args: extra.append("--no-opt")
m = json.load(open(os.path.join(here, "manifest.json")))
os.makedirs(os.path.join(here, "build"), exist_ok=True)
ok = bad = 0
for t in m:
    out = os.path.join(here, "build", t["id"])
    cmd = ["python3", tokc, os.path.join(here, t["file"]), "--target", target, "--exe", "-o", out] + extra
    c = subprocess.run(cmd, capture_output=True, text=True)
    exe = out + ".elf"
    if c.returncode != 0 or not os.path.exists(exe):
        bad += 1; print(t["id"], "COMPILE", c.stderr.strip()[:300]); continue
    r = subprocess.run([exe], capture_output=True, text=True, timeout=20)
    why = None
    if r.stdout != t["stdout"]: why = f"stdout got {r.stdout!r} want {t['stdout']!r}"
    elif r.returncode != t["exit"]: why = f"exit got {r.returncode} want {t['exit']}"
    elif t["stderr_contains"] and t["stderr_contains"] not in (r.stderr + r.stdout): why = f"missing {t['stderr_contains']!r}"
    if why: bad += 1; print(t["id"], t["file"], why)
    else: ok += 1
print(f"{ok} passed, {bad} failed")
