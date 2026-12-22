#!/usr/bin/env python3
"""Verify ChatGPT batch3 (ids 101-150) opt + --no-opt, x86_64.
Expected stdout/exit from manifest.json (ChatGPT's, as delivered;
manifest.csv agrees exactly; manifest is a bare list in this batch).
History: as delivered 45/50 exact both modes; manifest expected
outputs for 104/116 were ChatGPT miscounts (programs correct),
corrected in manifest.json/csv; 122-124 invented integer-literal
match arms (not Tok), rewritten as if/else chains. Now 100/100.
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
        f = os.path.join(HERE, 'programs', p['file'])
        exp, eexit = p['expected_stdout'], p['expected_exit_code']
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f"/tmp/chatgpt-batch3-{p['number']}-{mode}"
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
            by_id.setdefault(p['number'], {})[mode] = got
            npass += ok
            print(('PASS' if ok else 'FAIL'), p['number'], mode, detail,
                  '' if ok else f'expected={exp!r} exit={eexit}')
    div = [i for i, v in by_id.items() if v.get('opt') != v.get('no-opt')]
    print(f"TOTAL {npass}/{ntotal} mode-runs; programs {len(progs)}")
    print('DIVERGENT opt-vs-no-opt ids:', div)
    return 0 if npass == ntotal and not div else 1

if __name__ == '__main__':
    sys.exit(main())
