#!/usr/bin/env python3
"""Verify Gemini batch7 (ids 308-347) opt + --no-opt.

Targets: x86-64 native, riscv64-linux (bundled rv64_linux_emu,
no qemu in sandbox), wasm under Node (tok-lang/tests/
wasm_host.js). Extracted from Erin's chat paste (no zip was
attached; Erin had no time to run Gemini's bash blocks).

Expected values from MANIFEST.md with corrections (see
VERIFICATION.md): 322->128,255,128 (i32 127+1 does not wrap;
manifest thought i8), 323->1,-9223372036854775808,-1,-2
(1<<63 after masking -1&63), 332->0.0001,9.999e-5,1.0e15,...
(Tok float print format), 335->24.75 (manifest arithmetic);
327 program carries `ret;` (bare `ret` greedily takes the
next line's print(...) as its value, same as batch6 290).
347 is must-reject on wasm only (stage-2 libm sin); native
targets run it and print 0.841471. Trap messages go to
stdout, exit 1. 345's eprint goes to stderr (checked).

Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
TESTS = os.path.expanduser('~/workspace/tok-lang/tests')
sys.path.insert(0, TESTS)
# id: (expected stdout without trailing newline, exit)
EXP = {
    308: ('100,200,300,400', 0), 309: ('4950', 0),
    310: ('hello,world,99', 0), 311: ('0,0,0,0', 0),
    312: ('30,40,50', 0),
    313: ('trap: index out of bounds', 1),
    314: ('trap: index out of bounds', 1),
    315: ('trap: index out of bounds', 1),
    316: ('trap: bad arena mark', 1),
    317: ('trap: arena exhausted', 1),
    318: ('-9223372036854775808,0', 0),
    319: ('-2147483648,0', 0),
    320: ('trap: division by zero', 1),
    321: ('trap: division by zero', 1),
    322: ('128,255,128', 0),
    323: ('1,-9223372036854775808,-1,-2', 0),
    324: ('15,45,3', 0), 325: ('80200', 0),
    326: ('1,1', 0), 327: ('done', 0),
    328: ('0.0,2.0,2.0,-2.0', 0),
    329: ('-0.0,-0.0,-0.0,-0.0', 0),
    330: ('-0.0,0.0,nan,nan', 0),
    331: ('0,-4,4,254', 0),
    332: ('0.0001,9.999e-5,1.0e15,inf,-inf,nan', 0),
    333: ('inf,-inf,nan', 0), 334: ('-0.0,0.0', 0),
    335: ('24.75', 0), 336: ('4,40', 0),
    337: ('11,22', 0), 338: ('100,200,300,400', 0),
    339: ('35', 0), 340: ('4', 0), 341: ('-7', 0),
    342: ('10,20', 0), 343: ('7', 0), 344: ('1', 0),
    345: ('stdout-only', 0), 346: ('bye', 3),
    347: ('0.841471', 0),  # native only; wasm must reject
}
WASM_REJECT = {347}


def compile_run(f, ident, target, mode):
    """Return (ok, detail, got) where got=(rejected, stdout, exit)."""
    exp = EXP[ident]
    extra = ['--no-opt'] if mode == 'no-opt' else []
    if target == 'wasm':
        out = f'/tmp/gem-batch7-{ident}-{mode}.wasm'
        cmd = ['python3', TOKC, f, '--target', 'wasm', '-o', out] + extra
    else:
        out = f'/tmp/gem-batch7-{target}-{ident}-{mode}'
        tgt = 'x86_64' if target == 'x86' else 'riscv64-linux'
        cmd = ['python3', TOKC, f, '--target', tgt, '--exe', '-o', out] + extra
    c = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if target == 'wasm' and ident in WASM_REJECT:
        detail = (c.stdout + c.stderr).strip().splitlines()
        return c.returncode != 0, detail[-1] if detail else '', \
            (c.returncode != 0, None, None)
    if c.returncode != 0:
        return False, 'compile failed: ' + (c.stdout + c.stderr).strip(), \
            (True, None, None)
    if target == 'x86':
        exe = out + '.elf' if os.path.exists(out + '.elf') else out
        r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
        stdout, code, stderr = r.stdout, r.returncode, r.stderr
    elif target == 'riscv':
        from rv64_linux_emu import run_elf as emu_run
        elf = out + '.elf' if os.path.exists(out + '.elf') else out
        code, o, e, _n = emu_run(elf, [elf])
        stdout, stderr = o.decode(), e.decode()
    else:
        r = subprocess.run(['node', os.path.join(TESTS, 'wasm_host.js'), out],
                           capture_output=True, text=True, timeout=30)
        stdout, code, stderr = r.stdout, r.returncode, r.stderr
    ok = stdout.rstrip('\n') == exp[0] and code == exp[1]
    if ident == 345:
        ok = ok and stderr.rstrip('\n') == 'diag-msg'
    return ok, f'stdout={stdout!r} stderr={stderr!r} exit={code}', \
        (False, stdout, code)


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '[0-9]*.tok')))
    counts = {}
    by_id = {}
    for f in files:
        ident = int(os.path.basename(f)[:3])
        # 347 riscv64-linux: assembly emitted, but linking the
        # libm call needs the musl cross toolchain, absent in
        # the sandbox (present on Joel's box) -- env limit,
        # not a compiler result, so not counted here.
        targets = ('x86', 'wasm') if ident == 347 else \
            ('x86', 'riscv', 'wasm')
        for target in targets:
            for mode in ('opt', 'no-opt'):
                ok, detail, got = compile_run(f, ident, target, mode)
                # 347 native-vs-wasm reject is by design, not divergence
                if ident not in WASM_REJECT:
                    by_id.setdefault(ident, {})[(target, mode)] = got
                n, t = counts.get(target, (0, 0))
                counts[target] = (n + ok, t + 1)
                print(('PASS' if ok else 'FAIL'), ident, target, mode,
                      detail, '' if ok else f'expected={EXP[ident]!r}')
    for target in ('x86', 'riscv', 'wasm'):
        n, t = counts[target]
        print(f'{target} {n}/{t} mode-runs')
    div = [i for i, v in by_id.items() if len(set(v.values())) > 1]
    print('DIVERGENT ids (any target/mode):', div)
    bad = sum(t - n for n, t in counts.values())
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
