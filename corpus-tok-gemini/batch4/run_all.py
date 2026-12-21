#!/usr/bin/env python3
"""Verify Gemini batch4 (ids 188-227) opt + --no-opt, x86-64.

Expected values from MANIFEST.md with corrections (see
VERIFICATION.md): 189 -> 14.0 (manifest arithmetic), 194 ->
4.5036e15 (2^52+0.5 ties-to-even, print scientific), 196
rewritten within 6 argument registers -> 90.0, 199 float
print format 9.0e-5 / 1.0e15, 224 block match arm rewritten
via helper. As delivered: 35/40 exact both modes, no
opt-vs-no-opt divergence (BCE fix already in).

Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
# id: (expected stdout without trailing newline, exit); None = must reject
EXP = {
    188: ('78.0', 0), 189: ('14.0', 0), 190: ('55.0', 0),
    191: ('46.5', 0), 192: ('2.0,4.0,-2.0,-3.0,-2.0,-2.0', 0),
    193: ('-0.0,-0.0,0.0,nan,nan', 0), 194: ('4.5036e15', 0),
    195: ('0.0,0.0', 0), 196: ('90.0', 0),
    197: ('-3,3,255,42.0', 0), 198: ('inf,-inf,nan', 0),
    199: ('0.0,-0.0,3.75,7.0,0.0001,9.0e-5,1.0e15', 0),
    200: None, 201: None, 202: None, 203: None,
    204: ('0,4,8,16', 0), 205: ('77,88', 0), 206: ('10,0,30', 0),
    207: ('3.0,0.25,0.75,3', 0), 208: ('0', 0),
    209: ('10,20,30,40', 0), 210: ('1,999', 0), 211: ('24', 0),
    212: ('1,2,3', 0),
    213: None, 214: None, 215: None, 216: None, 217: None, 218: None,
    219: ('-3,-1,44,255', 0), 220: ('1,2,-1,-2,2', 0),
    221: ('1,16', 0), 222: ('1225', 0), 223: ('42,99', 0),
    224: ('15', 0), 225: ('5.0,3.5,2.0,3.0,2.0,-2.0,-4.0,9.0', 0),
    226: ('1,2', 0), 227: ('ok', 44),
}


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '*.tok')))
    npass = ntotal = 0
    by_id = {}
    for f in files:
        ident = int(os.path.basename(f)[:3])
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f'/tmp/gem-batch4-{ident}-{mode}'
            cmd = ['python3', TOKC, f, '--target', 'x86_64', '--exe', '-o', out]
            if mode == 'no-opt':
                cmd.append('--no-opt')
            c = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            exp = EXP[ident]
            if exp is None:
                ok = c.returncode != 0
                got = (c.returncode != 0, None, None)
                detail = (c.stdout + c.stderr).strip().splitlines()[-1:] 
                detail = detail[0] if detail else ''
            elif c.returncode != 0:
                ok = False
                got = (True, None, None)
                detail = 'compile failed: ' + (c.stdout + c.stderr).strip()
            else:
                exe = out + '.elf' if os.path.exists(out + '.elf') else out
                r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
                ok = r.stdout.rstrip('\n') == exp[0] and r.returncode == exp[1]
                got = (False, r.stdout, r.returncode)
                detail = f'stdout={r.stdout!r} exit={r.returncode}'
            by_id.setdefault(ident, {})[mode] = got
            npass += ok
            print(('PASS' if ok else 'FAIL'), ident, mode, detail,
                  '' if ok else f'expected={exp!r}')
    div = [i for i, v in by_id.items() if v.get('opt') != v.get('no-opt')]
    print(f'TOTAL {npass}/{ntotal} mode-runs; programs {len(files)}')
    print('DIVERGENT opt-vs-no-opt ids:', div)
    return 0 if npass == ntotal else 1


if __name__ == '__main__':
    sys.exit(main())
