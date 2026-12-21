#!/usr/bin/env python3
"""Verify Gemini batch6 (ids 268-307) opt + --no-opt.

Targets: x86-64 native, riscv64-linux (bundled rv64_linux_emu,
no qemu in sandbox), wasm under Node (tok-lang/tests/
wasm_host.js). Must-rejects 300-307 are compile-checked on
x86-64 both modes (target-independent checker).

Expected values from MANIFEST.md with corrections (see
VERIFICATION.md): 269->24, 270->140, 273->135, 289->24,16,12,
293->4,1 (manifest arithmetic); 290 program carries `ret;`
(bare `ret` greedily takes the next line's print(...) as its
value). 283 wasm is a known documented divergence: the wasm
target has no tail calls (SPEC / docs/WASM.md), so its
100001-deep tail recursion is host-stack-bound and fails
empty/exit 1 under Node while native TCO prints 21; it is
reported as KNOWN, not counted as a failure.

Usage: TOKC=~/workspace/tok-lang/tokc.py python3 run_all.py
"""
import subprocess, os, glob, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKC = os.environ.get('TOKC', os.path.expanduser('~/workspace/tok-lang/tokc.py'))
TESTS = os.path.expanduser('~/workspace/tok-lang/tests')
sys.path.insert(0, TESTS)
# id: (expected stdout without trailing newline, exit); None = must reject
EXP = {
    268: ('119', 0), 269: ('24', 0), 270: ('140', 0),
    271: ('-1,255,1', 0), 272: ('120', 0), 273: ('135', 0),
    274: ('36,24,14', 0), 275: ('55', 0), 276: ('150', 0),
    277: ('90', 0), 278: ('10,25', 0), 279: ('111', 0),
    280: ('38', 0), 281: ('29', 0), 282: ('20', 0),
    283: ('21', 0), 284: ('55', 0), 285: ('150', 0),
    286: ('60', 0), 287: ('44', 0), 288: ('4', 0),
    289: ('24,16,12', 0), 290: ('77', 0),
    291: ('1,0,-4,-1', 0), 292: ('44,44,44', 0),
    293: ('4,1', 0), 294: ('10', 0), 295: ('25', 0),
    296: ('255,127,63,31,15,1,127', 0), 297: ('-1,-3', 0),
    298: ('99', 0), 299: ('12', 0),
    300: None, 301: None, 302: None, 303: None,
    304: None, 305: None, 306: None, 307: None,
}
KNOWN_WASM_DIVERGENT = {283}  # no tail calls on wasm (documented)


def compile_run(f, ident, target, mode):
    """Return (ok, detail, got) where got=(rejected, stdout, exit)."""
    exp = EXP[ident]
    extra = ['--no-opt'] if mode == 'no-opt' else []
    if target == 'wasm':
        out = f'/tmp/gem-batch6-{ident}-{mode}.wasm'
        cmd = ['python3', TOKC, f, '--target', 'wasm', '-o', out] + extra
    else:
        out = f'/tmp/gem-batch6-{target}-{ident}-{mode}'
        tgt = 'x86_64' if target == 'x86' else 'riscv64-linux'
        cmd = ['python3', TOKC, f, '--target', tgt, '--exe', '-o', out] + extra
    c = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if exp is None:
        detail = (c.stdout + c.stderr).strip().splitlines()
        return c.returncode != 0, detail[-1] if detail else '', \
            (c.returncode != 0, None, None)
    if c.returncode != 0:
        return False, 'compile failed: ' + (c.stdout + c.stderr).strip(), \
            (True, None, None)
    if target == 'x86':
        exe = out + '.elf' if os.path.exists(out + '.elf') else out
        r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
        stdout, code = r.stdout, r.returncode
    elif target == 'riscv':
        from rv64_linux_emu import run_elf as emu_run
        elf = out + '.elf' if os.path.exists(out + '.elf') else out
        code, o, _err, _n = emu_run(elf, [elf])
        stdout = o.decode()
    else:
        r = subprocess.run(['node', os.path.join(TESTS, 'wasm_host.js'), out],
                           capture_output=True, text=True, timeout=30)
        stdout, code = r.stdout, r.returncode
    ok = stdout.rstrip('\n') == exp[0] and code == exp[1]
    return ok, f'stdout={stdout!r} exit={code}', (False, stdout, code)


def main():
    files = sorted(glob.glob(os.path.join(HERE, 'programs', '[0-9]*.tok')))
    counts = {}
    by_id = {}
    for f in files:
        ident = int(os.path.basename(f)[:3])
        targets = ('x86',) if EXP[ident] is None else ('x86', 'riscv', 'wasm')
        for target in targets:
            for mode in ('opt', 'no-opt'):
                ok, detail, got = compile_run(f, ident, target, mode)
                by_id.setdefault(ident, {})[(target, mode)] = got
                known = (not ok and target == 'wasm'
                         and ident in KNOWN_WASM_DIVERGENT)
                n, t = counts.get(target, (0, 0))
                counts[target] = (n + (ok or known), t + 1)
                print(('PASS' if ok else 'KNOWN' if known else 'FAIL'),
                      ident, target, mode, detail,
                      '' if ok or known else f'expected={EXP[ident]!r}')
    for target in ('x86', 'riscv', 'wasm'):
        n, t = counts[target]
        print(f'{target} {n}/{t} mode-runs (known wasm divergence counted)')
    div = [i for i, v in by_id.items() if len(set(v.values())) > 1]
    print('DIVERGENT ids (any target/mode):', div)
    bad = sum(t - n for n, t in counts.values())
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
