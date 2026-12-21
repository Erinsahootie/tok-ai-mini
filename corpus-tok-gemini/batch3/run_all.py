#!/usr/bin/env python3
"""Verify Gemini batch3 (ids 148-187) opt + --no-opt.

Expected values: MANIFEST.md rows 148-172 (with Gemini's corrections
165 -> 0,2,0,0,0 and 172 -> 1,2,10,11,19,20, already in the zip's
manifest), 173 from its source (short-source trap), 174-187 computed
independently from SPEC semantics (manifest in the zip truncates
after a garbled 173 row). Trap messages go to stdout.

History: as delivered, 149/150 diverged opt vs --no-opt (tokc
BCE bug, since fixed in both compilers), 154's manifest value
was corrected 12 -> 15, and 160/161 were rewritten from invalid
bare blocks to `if true` shadow scopes. Now 80/80 mode-runs,
no divergent ids (see VERIFICATION.md).

Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
TRAP_IOB = 'trap: index out of bounds\n'
TRAP_DIV = 'trap: division by zero\n'
# id: (expected stdout, exit); (None, None) = compilation must fail
EXP = {
    148: ('30', 0), 149: (TRAP_IOB, 1), 150: (TRAP_IOB, 1), 151: ('100', 0),
    152: (TRAP_IOB, 1), 153: (TRAP_IOB, 1), 154: ('15', 0), 155: ('9', 0),
    156: (TRAP_IOB, 1), 157: (TRAP_IOB, 1), 158: (TRAP_IOB, 1),
    159: ('1,20,30,4', 0), 160: (TRAP_IOB, 1), 161: (TRAP_IOB, 1),
    162: (TRAP_IOB, 1), 163: (TRAP_IOB, 1), 164: ('12,24,36,48,60,72,84', 0),
    165: ('0,2,0,0,0', 0), 166: ('45', 0),
    167: ('7.5,14.5,23.5,34.5,47.5', 0), 168: ('0.0', 0),
    169: ('0,0,0,0,0', 0), 170: ('1,1,1,1,1,1', 0),
    171: ('2,3,4,5,6,6', 0), 172: ('1,2,10,11,19,20', 0),
    173: (TRAP_IOB, 1), 174: ('0|10|30|60', 0),
    175: ('42,42,42,42,42|1.5,1.5,1.5,1.5,1.5', 0),
    176: ('0,6,-12', 0), 177: ('1,0,1', 0), 178: (TRAP_DIV, 1),
    179: ('5', 0), 180: (TRAP_DIV, 1),
    181: ('-9223372036854775808,0', 0), 182: ('44,31,15', 0),
    183: ('20000100000', 0),
    184: (None, None), 185: (None, None), 186: (None, None), 187: (None, None),
}


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '*.tok')))
    npass = ntotal = 0
    by_id = {}
    for f in files:
        base = os.path.basename(f)
        ident = int(base[:3])
        for mode in ('opt', 'no-opt'):
            ntotal += 1
            out = f'/tmp/gem-batch3-{ident}-{mode}'
            cmd = ['python3', TOKC, f, '--target', 'x86_64', '--exe', '-o', out]
            if mode == 'no-opt':
                cmd.append('--no-opt')
            c = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            exp_out, exp_exit = EXP[ident]
            if exp_out is None:
                ok = c.returncode != 0
                got = (c.returncode != 0, None, None)
                detail = (c.stdout + c.stderr).strip()
            elif c.returncode != 0:
                ok = False
                got = (True, None, None)
                detail = 'compile failed: ' + (c.stdout + c.stderr).strip()
            else:
                exe = out + '.elf' if os.path.exists(out + '.elf') else out
                r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
                ok = r.stdout == exp_out and r.returncode == exp_exit
                got = (False, r.stdout, r.returncode)
                detail = f'stdout={r.stdout!r} exit={r.returncode}'
            by_id.setdefault(ident, {})[mode] = got
            npass += ok
            print(('PASS' if ok else 'FAIL'), ident, mode, detail,
                  '' if ok else f'expected={exp_out!r} exit={exp_exit}')
    div = [i for i, v in by_id.items() if v.get('opt') != v.get('no-opt')]
    print(f'TOTAL {npass}/{ntotal} mode-runs; programs {len(files)}')
    print('DIVERGENT opt-vs-no-opt ids:', div)
    return 0 if npass == ntotal else 1


if __name__ == '__main__':
    sys.exit(main())
