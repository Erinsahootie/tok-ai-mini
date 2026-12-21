import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle3 import piece_ok, repair, scan


def test_bracket_stack():
    assert piece_ok('fn f(a:i64) { ret a ', '+ a }')
    assert piece_ok('fn f() { ', '}')              # } matches the fn brace
    assert not piece_ok('fn f() { ret (a ', '}')   # mismatched close
    assert piece_ok('fn f(a:i64) { ret (a ', ') }')
    assert not piece_ok('fn f() { ret a }', '}')   # close with empty stack


def test_string_and_junk():
    assert not piece_ok('fn f() { print("x', '\n") }')
    assert piece_ok('fn f() { print("x', '\\n") }')
    assert not piece_ok('fn f() { ', '<tok>\nfn g() {')
    assert not piece_ok('fn f() { ', '`x`')
    assert not piece_ok('fn f() { ', '\x00')


def test_operator_adjacency():
    assert not piece_ok('fn f() { ret a + ', '* b }')
    assert not piece_ok('fn f() { ret a + ', ':= 1 }')
    assert not piece_ok('fn f() { x := ', '; }')
    assert piece_ok('fn f(a:i64, b:i64) { ret a + ', '-b }')  # unary minus allowed
    assert piece_ok('fn f() { for i in 0', '..10 { } }')


def test_doubled_keyword_and_repair():
    assert not piece_ok('fn f() { ret ', 'ret 1 }')
    assert repair('fn main() !io { print("x') == 'fn main() !io { print("x")}\n'
    assert repair('fn main() !io { if true { print(1)') == 'fn main() !io { if true { print(1)}}\n'
    stack, in_str, _ = scan('fn f() { print("}") }')
    assert stack == [] and not in_str




def test_kv_parity():
    import numpy as np
    from bpe import BPE
    from cycle3 import CFG, kv_step, load_ckpt
    from model2 import forward
    bpe = BPE.load('bpe512.json')
    p = load_ckpt()
    ids = bpe.encode('<tok>\nfn add(a:i64, b:i64) -> i64 {\n  ret ')
    ref = forward(p, CFG, np.array([ids]))[0][0, -1]
    cache = [None] * CFG['layers']
    logits = None
    for pos, tok in enumerate(ids):
        logits, cache = kv_step(p, CFG, np.array([tok]), pos, cache)
    diff = float(np.abs(logits[0] - ref).max())
    assert diff < 1e-4, diff
    assert int(logits[0].argmax()) == int(ref.argmax())
    print('kv parity maxdiff', diff)




def test_identifier_whitelist():
    p = 'fn add(a:i64, b:i64) -> i64 {\n  '
    assert piece_ok(p, 'ret a + b }')
    assert not piece_ok(p, 'ret x + b }')       # x undeclared
    assert not piece_ok(p, 'ret err(a) }')      # err not a builtin
    assert piece_ok(p, 'total := a + b\n  ret total }')
    assert not piece_ok(p + 'total ', '+ a }')  # closes undeclared total
    assert piece_ok(p + 'total ', ':= a + b }')
    assert not piece_ok(p, 'fn main() !io { }')  # fn inside fn
    assert not piece_ok(p + 'if ', '== 0 { ret 0 }')
    assert not piece_ok(p + 'ret ', '}')         # empty ret


def test_repair_scaffold():
    out = repair('fn add(a:i64, b:i64) -> i64 {\n  x := a + b\n')
    assert 'ret 0' in out and 'fn main' in out
    out = repair('fn is_even(n:i64) -> bool {\n  ret n % 2 == 0\n}\n')
    assert 'ret false' not in out and 'fn main' in out


if __name__ == '__main__':
    for name, fn in sorted(list(globals().items())):
        if name.startswith('test_'):
            fn()
            print(name, 'PASS')
