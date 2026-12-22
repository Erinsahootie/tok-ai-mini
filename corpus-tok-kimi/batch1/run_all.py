#!/usr/bin/env python3
"""Verify Kimi batch1 (ids 001-050) opt + --no-opt, x86_64.
Expected stdout is parsed from each file's `// Expected output:` header
block; 026's header has explanatory comment lines after the expected
output, so its expected value is pinned here. Exit 0 for all.
History: as delivered 44/50 exact both modes. 016/018 used qualified
match arms (Light.Red =>) which Tok rejects (bare variants); 024 had a
>i64 array literal; 041 printed the grid after advancing a generation;
018 also accepted on entering Dead at end-of-string; 046 used CRC poly 4099 instead of 4129 (0x1021). All five corrected
in place (see VERIFICATION.md). Now 100/100 mode-runs.
Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
OVERRIDE = {26: 'swar 10\nloop 10\n'}

def expected(path, ident):
    if ident in OVERRIDE:
        return OVERRIDE[ident]
    lines = open(path).read().splitlines()
    for i, l in enumerate(lines):
        if 'Expected output:' in l:
            out = []
            for l2 in lines[i + 1:]:
                if l2.startswith('//'):
                    s = l2[2:]
                    out.append(s[1:] if s.startswith(' ') else s)
                else:
                    break
            return '\n'.join(out) + '\n'
    raise ValueError(path)

def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '*.tok')))
    npass = ntotal = 0
    by_id = {}
    for f in files:
        ident = int(os.path.basename(f)[:3])
        exp = expected(f, ident)
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f'/tmp/kimi-batch1-{ident}-{mode}'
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
                ok = r.stdout == exp and r.returncode == 0
                got = (r.stdout, r.returncode)
                detail = f'stdout={r.stdout!r} exit={r.returncode}'
            by_id.setdefault(ident, {})[mode] = got
            npass += ok
            print(('PASS' if ok else 'FAIL'), ident, mode, detail,
                  '' if ok else f'expected={exp!r} exit=0')
    div = [i for i, v in by_id.items() if v.get('opt') != v.get('no-opt')]
    print(f'TOTAL {npass}/{ntotal} mode-runs; programs {len(files)}')
    print('DIVERGENT opt-vs-no-opt ids:', div)
    return 0 if npass == ntotal and not div else 1

if __name__ == '__main__':
    sys.exit(main())
