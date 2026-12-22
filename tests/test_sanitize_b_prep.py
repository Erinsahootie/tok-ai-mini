"""Round AH: sanitize option-B implementation prep, TESTS ONLY.

SANITIZE_TAB.md (round AD) priced Erin's options; B = fix
sanitize to its dead-code intent, tab -> TWO spaces, in both
Python copies + the Q2 elf, before cycle 7 / phase-2. Erin
has NOT picked B (or A/C/D), so nothing here changes any
behaviour: sanitize, the elf, and every pack are untouched,
and test_sanitize_tab.py still pins tab -> one space.

This file pre-builds the B acceptance tests so the flip, if
she picks it, is mechanical:

1. `sanitize_b` below is the exact reference implementation
   to drop into tok-ai-model/bpe.py and rust-ai-mini/bpe.py
   (tab expanded BEFORE the printable filter, dead replace
   deleted).
2. Invariants B must satisfy are asserted against the
   reference now, and against the real sanitize they assert
   the CURRENT (pre-flip) divergence -- after the flip, swap
   the marked assertions to equality and this file becomes
   the B regression test.
3. Elf flip sites are guarded by source checks: if someone
   changes one side without the others, this fails loudly.
   Elf changes needed for B (tok_ai_mini_q2.tok):
   - char_id: tab must yield TWO space ids, so bpe_encode
     needs a pre-expand pass (or chunk building that emits
     char_id(' ') twice for '\\t'); char_id alone cannot.
   - is_space: tab stays whitespace (chunking unchanged --
     a tab is part of the whitespace run either way, it just
     contributes 2 spaces to the run instead of 1).
   - comments at char_id/is_space ("tab becomes one space")
     updated in the same change.
   Then rebuild the elf and re-run tests/test_greedy_fim.py
   (its tab parity case must pass against B-Python) plus
   tests/test_sanitize_tab.py rewritten to B expectations.
4. No retrain / no pack change for current packs: training
   corpora contain zero tabs (round AD measurement), so B
   only changes inference on tabbed user files and the
   encoding of any future tabbed corpus. bpc denominators
   on tabbed held sets grow by the tab count (asserted).
"""
import importlib.util
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from bpe import BASE, BPE, sanitize  # noqa: E402


def sanitize_b(t):
    """Reference option B: tab -> two spaces (the intent),
    every other non-printable except \\n/\\x00 -> one space."""
    return "".join(
        "  " if c == "\t"
        else c if (32 <= ord(c) < 127 or c in "\n\x00")
        else " "
        for c in t)


def _rust_bpe():
    path = os.path.normpath(os.path.join(
        ROOT, '..', 'rust-ai-mini', 'bpe.py'))
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location('rust_bpe', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROBES = ['\t', 'a\tb', '\t\tret 1\n', 'fn f() {\n\tret 1\n}\n',
          'x\ty\tz', '\t\n', 'plain\n', '  indented\n']


def test_b_reference_mapping():
    assert sanitize_b('\t') == '  '
    assert sanitize_b('a\tb') == 'a  b'
    assert sanitize_b('\t\tret 1\n') == '    ret 1\n'
    # non-tab mappings identical to today
    assert sanitize_b('a\rb\x07c\x7fd') == 'a b c d'
    assert sanitize_b('keep\nthis\x00and ~!') == 'keep\nthis\x00and ~!'
    assert '\t' not in sanitize_b('x\ty\tz')


def test_b_differs_from_current_exactly_on_tabs():
    # PRE-FLIP assertions: current sanitize is NOT B wherever
    # a tab appears, and IS B everywhere else. After Erin
    # picks B and the flip lands, these become equalities.
    for s in PROBES:
        if '\t' in s:
            assert sanitize(s) != sanitize_b(s), repr(s)
        else:
            assert sanitize(s) == sanitize_b(s), repr(s)
    # length delta = tab count (bpc denominator effect)
    for s in PROBES:
        assert len(sanitize_b(s)) - len(sanitize(s)) == s.count('\t')


def test_b_idempotent_and_tab_free_identity():
    for s in PROBES:
        assert sanitize_b(sanitize_b(s)) == sanitize_b(s)
        # B output is a fixed point of CURRENT sanitize too,
        # which is why encode(sanitize_b(s)) below gives the
        # exact B ids through today's BPE unchanged.
        assert sanitize(sanitize_b(s)) == sanitize_b(s)


def test_b_ids_are_canonical_two_space_ids():
    paths = [os.path.join(ROOT, 'bpe_tok771_fim.json'),
             os.path.normpath(os.path.join(
                 ROOT, '..', 'rust-ai-mini', 'tokenizer',
                 'rust_bpe771_fim.json'))]
    checked = 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        bpe = BPE.load(path)
        # 1 tab under B == the canonical 2-space indent token
        assert bpe.encode(sanitize_b('\t')) == bpe.encode('  ')
        assert len(bpe.encode('  ')) == 1  # single merged token
        for s in PROBES:
            if '\t' in s:
                assert bpe.encode(s) != bpe.encode(sanitize_b(s)), \
                    (path, s)
            else:
                assert bpe.encode(s) == bpe.encode(sanitize_b(s))
        checked += 1
    assert checked >= 1


def test_b_ghost_output_still_tab_free():
    # BASE unchanged by B: no tab token exists either way, so
    # ghost text can never contain a tab; accept inserts
    # spaces. (Option D is the only one that changes this.)
    assert '\t' not in BASE and len(BASE) == 97


def test_flip_sites_still_pre_flip():
    """Guard: all three B flip sites still carry today's
    behaviour. If Erin picks B, update all three + this
    test together; a partial flip fails here, not silently
    in parity."""
    for rel in ('bpe.py', os.path.join('..', 'rust-ai-mini',
                                       'bpe.py')):
        path = os.path.normpath(os.path.join(ROOT, rel))
        if not os.path.isfile(path):
            continue
        src = open(path).read()
        assert '.replace("\\t", "  ")' in src, rel  # dead code
    elf_src_path = os.path.join(ROOT, 'tok_ai_mini_q2.tok')
    if os.path.isfile(elf_src_path):
        elf_src = open(elf_src_path).read()
        assert 'tab becomes one' in elf_src
    # both Python copies agree with each other today
    mod = _rust_bpe()
    if mod is not None:
        for s in PROBES:
            assert mod.sanitize(s) == sanitize(s), repr(s)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
    print('ALL PASS')
