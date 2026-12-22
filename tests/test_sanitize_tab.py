"""Round AD: pin sanitize's actual tab behaviour (analysis only).

SANITIZE_TAB.md prices Erin's options; until she picks, tab ->
ONE space in both bpe copies and the elf mirrors that. These
tests fail loudly if anyone changes the mapping without the
decision, and document that the tab->two-spaces replace is
dead code (tab is already a space before it runs).
"""
import importlib.util
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from bpe import BASE, BPE, sanitize  # noqa: E402


def _rust_bpe():
    path = os.path.normpath(os.path.join(
        ROOT, '..', 'rust-ai-mini', 'bpe.py'))
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location('rust_bpe', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tab_becomes_one_space_not_two():
    assert sanitize('\t') == ' '
    assert sanitize('a\tb') == 'a b'
    assert sanitize('\t\tret 1\n') == '  ret 1\n'
    # the intent (two spaces per tab) is NOT what happens
    assert sanitize('\t') != '  '


def test_dead_replace_and_other_mappings():
    # every non-printable except \n and \x00 becomes one space,
    # tab included -- which is why .replace("\t", "  ") is dead
    assert sanitize('a\rb\x07c\x7fd') == 'a b c d'
    assert sanitize('keep\nthis\x00and ~!') == 'keep\nthis\x00and ~!'
    assert '\t' not in sanitize('x\ty\tz')


def test_no_tab_token_exists():
    assert '\t' not in BASE
    assert BASE[0] == ' ' and len(BASE) == 97


def test_rust_copy_identical_behaviour():
    mod = _rust_bpe()
    if mod is None:
        return  # sibling checkout absent on this box
    for s in ('\t', 'a\tb', '\n\t\tfn f() {}\n', 'plain\n'):
        assert mod.sanitize(s) == sanitize(s), repr(s)
    assert mod.BASE == BASE


def test_tabbed_ids_diverge_from_intent():
    # both 771 FIM tokenizers: today's ids for a tabbed prompt
    # differ from tab->two-spaces ids on every probe, and the
    # canonical 2-space run is a real token in both
    probes = ['fn f() {\n\tret 1\n}\n', 'a\tb\tc\n', '\t\n']
    paths = [os.path.join(ROOT, 'bpe_tok771_fim.json'),
             os.path.normpath(os.path.join(
                 ROOT, '..', 'rust-ai-mini', 'tokenizer',
                 'rust_bpe771_fim.json'))]
    checked = 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        bpe = BPE.load(path)
        assert '  ' in bpe.tokens
        for s in probes:
            intent = s.replace('\t', '  ')  # no tabs left to map
            assert bpe.encode(s) != bpe.encode(intent), (path, s)
        checked += 1
    assert checked >= 1


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
    print('ALL PASS')
