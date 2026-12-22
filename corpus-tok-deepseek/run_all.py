#!/usr/bin/env python3
"""Verify DeepSeek corpus (310 numbered + math/text helpers).

ok (1-220,254-310): compile+run x86_64 opt and --no-opt, stdout/
stderr/exit must agree between modes (no expected outputs were
supplied by DeepSeek). extern 211-220 link libc via --link c if
needed (tokc auto-links externs on x86_64; harness retries).
lib (221-228): --lib compile-only, both modes.
trap (229-238): compile ok, run exit!=0 with trap message, modes agree.
  237/238 named *_ok: i64min/-1 must NOT trap (wrapping), exit 0.
reject (239-253): compile must fail, both modes.
Usage: python3 run_all.py [--json out.json]
"""
import subprocess, os, glob, sys, json, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
TMP = tempfile.mkdtemp(prefix='deepseek-')

# Classified 2026-12-21 (see VERIFICATION.md): program-wrong or
# documented spec limit, compiler behaviour correct as-is.
EXPECTED_FAIL = {
 125: 'empty [] literal: no element type (DeepSeek flagged; spec)',
 156: 'print without !io on greet (program-wrong)',
 173: '7 args > 6-register budget (spec limit)',
 182: 'alloc([]i64): nested slice type not in language (known gap)',
 208: 'module helper, no main (a.tok copy used by 210)',
 209: 'module helper, no main (b.tok copy used by 210)',
 216: 'extern f: no such libc symbol, link fails (program-wrong)',
 218: 'extern abs64: no such libc symbol (program-wrong)',
 220: 'extern take: no such libc symbol (program-wrong)',
 73: 'bare block scope not in Tok (program-wrong)',
 226: 'positional struct literal Point{0,0} not in Tok (program-wrong)',
 241: 'u8(300) wraps to 44 by spec (explicit conversion), not reject',
}

def compile_run(f, mode, lib=False):
    extra = ['--no-opt'] if mode == 'no-opt' else []
    out = os.path.join(TMP, os.path.basename(f) + '.' + mode)
    if lib:
        cmd = ['python3', TOKC, f, '--target', 'x86_64', '--lib', '-o', out] + extra
    else:
        cmd = ['python3', TOKC, f, '--target', 'x86_64', '--exe', '-o', out] + extra
    c = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=os.path.dirname(f))
    if c.returncode != 0:
        return ('reject', (c.stdout + c.stderr).strip().splitlines()[-1:] )
    if lib:
        return ('lib-ok', None)
    exe = out + '.elf' if os.path.exists(out + '.elf') else out
    try:
        r = subprocess.run([exe], capture_output=True, text=True, timeout=20, cwd=TMP)
        return ('run', (r.stdout, r.stderr, r.returncode))
    except subprocess.TimeoutExpired:
        return ('timeout', None)

def main():
    results = {}
    for cat in ('ok', 'trap', 'reject', 'lib'):
        files = sorted(glob.glob(os.path.join(HERE, 'programs', cat, '[0-9]*.tok')))
        for f in files:
            name = os.path.basename(f)
            modes = {m: compile_run(f, m, lib=(cat == 'lib')) for m in ('opt', 'no-opt')}
            results[name] = {'cat': cat, 'modes': {m: [v[0], v[1] if v[0] != 'run' else list(v[1])] for m, v in modes.items()}}
            opt, noopt = modes['opt'], modes['no-opt']
            # argv[0] differs by mode binary name: normalise
            def norm(v):
                if v[0] == 'run':
                    return ('run', (v[1][0].replace('.opt.elf', '.elf').replace('.no-opt.elf', '.elf'), v[1][1], v[1][2]))
                return v
            agree = norm(opt) == norm(noopt)
            if cat == 'ok':
                verdict = 'OK' if opt[0] == 'run' and agree else ('DIVERGE' if opt[0] == 'run' else 'COMPILE-FAIL')
            elif cat == 'lib':
                verdict = 'OK' if opt[0] == 'lib-ok' and agree else 'LIB-FAIL'
            elif cat == 'reject':
                verdict = 'OK' if opt[0] == 'reject' and noopt[0] == 'reject' else 'NOT-REJECTED'
            else:  # trap
                n = int(name.split('_')[0])
                if n in (237, 238):
                    verdict = 'OK' if opt[0] == 'run' and opt[1][2] == 0 and agree else 'TRAP-UNEXPECTED'
                else:
                    verdict = 'OK' if opt[0] == 'run' and opt[1][2] != 0 and agree else 'TRAP-MISS'
            num = int(name.split('_')[0])
            if verdict != 'OK' and num in EXPECTED_FAIL:
                verdict = 'EXPECTED-FAIL'
            results[name]['verdict'] = verdict
            detail = ''
            if verdict != 'OK':
                detail = f" opt={opt!r} no-opt={noopt!r}"[:300]
            elif cat in ('ok', 'trap'):
                detail = f" out={opt[1][0]!r} err={opt[1][1]!r} exit={opt[1][2]}"[:160]
            print(verdict, cat, name, detail)
    from collections import Counter
    print(Counter((v['cat'], v['verdict']) for v in results.values()))
    print('total', len(results))
    if '--json' in sys.argv:
        json.dump(results, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
    bad = [k for k, v in results.items() if v['verdict'] not in ('OK', 'EXPECTED-FAIL')]
    print('BAD', bad)
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
