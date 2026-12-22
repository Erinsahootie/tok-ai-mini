#!/usr/bin/env python3
"""Verify ChatGPT batch8 (ids 351-400) opt + --no-opt, x86_64.
Expected stdout/exit from manifest.json (manifest.csv agrees
exactly; manifest is a bare list with 'id' fields and bare
filenames in this batch, programs live in programs/). History:
as delivered 48/50 exact — two manifest miscounts corrected in
place (380 border product 36288 -> 72576, 392 space count
5 -> 6; programs correct). Every program explicitly prints
print("\n") per the newline reminder. 100/100 after correction.
See VERIFICATION.md.
Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, json, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))

def main():
    man = json.load(open(os.path.join(HERE, 'manifest.json')))
    progs = man if isinstance(man, list) else man['programs']
    npass = ntotal = 0
    by_id = {}
    for p in progs:
        pid = p.get('id', p.get('program', p.get('number')))
        f = os.path.join(HERE, p['file'])
        if not os.path.exists(f):
            f = os.path.join(HERE, 'programs', p['file'])
        exp, eexit = p['expected_stdout'], p['expected_exit_code']
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f"/tmp/chatgpt-batch8-{pid}-{mode}"
            cmd = ['python3', TOKC, f, '--target', 'x86_64', '--exe', '-o', out]
            if mode == 'no-opt':
                cmd.append('--no-opt')
            c = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if c.returncode != 0:
                ok, got = False, ('COMPILE_FAIL', c.returncode)
                detail = 'compile failed: ' + (c.stdout + c.stderr).strip()
            else:
                exe = out + '.elf' if os.path.exists(out + '.elf') else out
                r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
                ok = r.stdout == exp and r.returncode == eexit
                got = (r.stdout, r.returncode)
                detail = f'stdout={r.stdout!r} exit={r.returncode}'
            by_id.setdefault(pid, {})[mode] = got
            npass += ok
            print(('PASS' if ok else 'FAIL'), pid, mode, detail,
                  '' if ok else f'expected={exp!r} exit={eexit}')
    div = [i for i, v in by_id.items() if v.get('opt') != v.get('no-opt')]
    print(f"TOTAL {npass}/{ntotal} mode-runs; programs {len(progs)}")
    print('DIVERGENT opt-vs-no-opt ids:', div)
    return 0 if npass == ntotal and not div else 1

if __name__ == '__main__':
    sys.exit(main())
