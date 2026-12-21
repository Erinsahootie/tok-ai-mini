#!/usr/bin/env python3
"""Verify Gemini batch5 (ids 228-267) opt + --no-opt, x86-64.

Expected values from MANIFEST.md with one correction (see
VERIFICATION.md): 247 -> 'tok!:4:99' (zip already carries the
%s fix; manifest row still says tok:4:99). Trap programs
233-235: trap message on stdout, exit 1.

Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
# id: (expected stdout without trailing newline, exit); None = must reject
EXP = {
    228: ('0,0,0', 0), 229: ('0,0', 0), 230: ('777', 0),
    231: ('10,20,10', 0), 232: ('0,0', 0),
    233: ('trap: bad arena mark', 1),
    234: ('trap: bad arena mark', 1),
    235: ('trap: arena exhausted', 1),
    236: ('10,30,35', 0), 237: ('1,2,3', 0),
    238: ('42', 0), 239: ('100', 0), 240: ('88', 0), 241: ('7', 0),
    242: None, 243: None, 244: None, 245: None,
    246: ('1-2-3-4-5-6', 0), 247: ('tok!:4:99', 0),
    248: ('5', 0), 249: ('42', 0), 250: ('24.0', 0),
    251: None, 252: None, 253: None, 254: None, 255: None,
    256: None, 257: None,
    258: ('3,97,0,98', 0), 259: ('6,10,9,13,92,34,39', 0),
    260: ('0,0,5', 0), 261: ('266', 0), 262: ('0', 0),
    263: ('1', 0), 264: ('tok-ok', 0), 265: ('0,0', 0),
    266: ('77', 0), 267: None,
}


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '[0-9]*.tok')))
    npass = ntotal = 0
    by_id = {}
    for f in files:
        ident = int(os.path.basename(f)[:3])
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f'/tmp/gem-batch5-{ident}-{mode}'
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
