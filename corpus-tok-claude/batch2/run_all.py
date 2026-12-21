#!/usr/bin/env python3
"""Compile and run every program in manifest.json.
Usage: TOKC=/path/to/tokc.py python3 run_all.py [--target x86_64] [--no-opt]
Handles expect=run (stdout + exit code) and expect=compile_error (compile must fail)."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
tokc = os.environ.get("TOKC", "tokc.py")
args = sys.argv[1:]
target = args[args.index("--target") + 1] if "--target" in args else "x86_64"
extra = ["--no-opt"] if "--no-opt" in args else []
m = json.load(open(os.path.join(here, "manifest.json")))
os.makedirs(os.path.join(here, "build"), exist_ok=True)
ok = bad = 0
for t in m:
    out = os.path.join(here, "build", t["id"])
    exe = out + ".elf"
    if os.path.exists(exe): os.remove(exe)
    cmd = ["python3", tokc, os.path.join(here, t["file"]), "--target", target, "--exe", "-o", out] + extra
    c = subprocess.run(cmd, capture_output=True, text=True)
    if t["expect"] == "compile_error":
        if c.returncode == 0 and os.path.exists(exe): bad += 1; print(t["id"], t["file"], "ACCEPTED (should be rejected)")
        else: ok += 1
        continue
    if c.returncode != 0 or not os.path.exists(exe):
        bad += 1; print(t["id"], "COMPILE", c.stderr.strip()[:300]); continue
    r = subprocess.run([exe], capture_output=True, text=True, timeout=20)
    why = None
    if r.stdout != t["stdout"]: why = f"stdout got {r.stdout!r} want {t['stdout']!r}"
    elif r.returncode != t["exit"]: why = f"exit got {r.returncode} want {t['exit']}"
    if why: bad += 1; print(t["id"], t["file"], why)
    else: ok += 1
print(f"{ok} passed, {bad} failed")
