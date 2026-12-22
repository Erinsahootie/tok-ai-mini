"""Round AG: tok-native-ide slice 4 -- real elf ghost backend.

Builds ide.tok to a temp binary (shipped tok-ide untouched)
and drives --ghost-test headlessly:
- flag OFF: backend never called (fake-elf marker absent)
- flag on + fake elf: ghost text printed, exit 0
- slow elf + short timeout: dropped, status names timeout
- failing elf: status names exit code, no ghost
- explicit bad pack: unavailable, no silent fallback
- real elf+pack (when present): non-empty ghost, exit 0
Stale-token / command-shape / path-charset guards live in
the IDE --selftest (196 checks at round AG).
"""
import os
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
IDE = os.path.normpath(os.path.join(ROOT, '..', 'tok-native-ide'))
TOKC = os.path.normpath(os.path.join(ROOT, '..', 'tok-lang',
                                     'tokc.py'))
PACK = os.path.join(ROOT, 'weights_medium_cycle6.int8.bin')
ELF = os.path.join(ROOT, 'tok_ai_mini_q2.elf')


def _build(td):
    out = os.path.join(td, 'tok-ide-test.elf')
    r = subprocess.run(
        [sys.executable, TOKC, os.path.join(IDE, 'ide.tok'),
         '--target', 'x86_64', '--elf', '--link', 'X11',
         '-o', out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def _fake(td, name, body):
    path = os.path.join(td, name)
    with open(path, 'w') as f:
        f.write('#!/bin/sh\ntouch %s\n%s\n'
                % (os.path.join(td, 'called'), body))
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


def _ghost(binary, env_extra, pre='s := 41', suf=''):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith('TOK_IDE_AI'):
            del env[k]
    env['HOME'] = tempfile.mkdtemp(prefix='ghost-home-')
    env.update(env_extra)
    # stdout to a file, not a pipe: an abandoned (timed-out)
    # elf inherits the fd and would hold a pipe open past
    # the IDE's own exit, masking the timeout behaviour.
    with tempfile.TemporaryFile(mode='w+') as out:
        r = subprocess.run([binary, '--ghost-test', pre, suf],
                           stdout=out, stderr=subprocess.STDOUT,
                           env=env, cwd=IDE, timeout=30)
        out.seek(0)
        r.stdout = out.read()
    return r


def test_slice4_ghost_backend():
    if not (os.path.isfile(TOKC)
            and os.path.isfile(os.path.join(IDE, 'ide.tok'))):
        return  # sibling checkouts absent on this box
    with tempfile.TemporaryDirectory(prefix='ghost-ag-') as td:
        binary = _build(td)
        r = subprocess.run([binary, '--selftest'],
                           capture_output=True, text=True)
        assert r.returncode == 0 and 'all passed' in r.stdout
        assert r.stdout.count('PASS ') >= 196

        ok = _fake(td, 'ok.sh', 'printf " + 99"')
        marker = os.path.join(td, 'called')

        # flag off: never calls the backend
        r = _ghost(binary, {'TOK_IDE_AI_ELF': ok,
                            'TOK_IDE_AI_PACK': PACK})
        assert r.returncode == 1 and 'ghost off' in r.stdout
        assert not os.path.exists(marker)

        # flag on + fake elf: real subprocess round-trip
        r = _ghost(binary, {'TOK_IDE_AI': '1',
                            'TOK_IDE_AI_ELF': ok,
                            'TOK_IDE_AI_PACK': PACK})
        assert r.returncode == 0 and '+ 99' in r.stdout, r.stdout
        assert os.path.exists(marker)

        # slow elf: timeout abandons, never shows late
        slow = _fake(td, 'slow.sh', 'sleep 2; echo late')
        t0 = time.time()
        r = _ghost(binary, {'TOK_IDE_AI': '1',
                            'TOK_IDE_AI_TIMEOUT_MS': '300',
                            'TOK_IDE_AI_ELF': slow,
                            'TOK_IDE_AI_PACK': PACK})
        assert r.returncode == 1 and 'timed out' in r.stdout
        assert time.time() - t0 < 1.5

        # failing elf: exit code named, no ghost
        fail = _fake(td, 'fail.sh', 'echo REFUSE >&2; exit 9')
        r = _ghost(binary, {'TOK_IDE_AI': '1',
                            'TOK_IDE_AI_ELF': fail,
                            'TOK_IDE_AI_PACK': PACK})
        assert r.returncode == 1 and 'exit 9' in r.stdout

        # explicit bad pack: unavailable, no fallback model
        r = _ghost(binary, {'TOK_IDE_AI': '1',
                            'TOK_IDE_AI_PACK':
                                os.path.join(td, 'nope.bin')})
        assert r.returncode == 1 and 'unavailable' in r.stdout

        # unsafe path never reaches a shell
        r = _ghost(binary, {'TOK_IDE_AI': '1',
                            'TOK_IDE_AI_ELF': '/tmp/x;id'})
        assert r.returncode == 1 and 'ghost off' in r.stdout

        # real elf + pack via discovery from the IDE dir
        if os.path.isfile(ELF) and os.path.isfile(PACK):
            r = _ghost(binary, {'TOK_IDE_AI': '1'},
                       pre='fn main() !io {\n  s := 41',
                       suf='\n  print(s)\n}\n')
            assert r.returncode == 0 and r.stdout.strip(), \
                r.stdout + r.stderr
        time.sleep(2.2)  # let the abandoned slow elf finish


if __name__ == '__main__':
    test_slice4_ghost_backend()
    print('ok test_slice4_ghost_backend')
    print('ALL PASS')
