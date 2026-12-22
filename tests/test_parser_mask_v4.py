import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle6 import DOC_SEP, MID, PRE, SUF
from cycle7_prep import grammar_mask_v3, load_bpe6
from parser_mask_v4 import grammar_mask_v4, valid_prefix

ADD = "fn add(a:i64, b:i64) -> i64 {\n  "


def test_valid_prefix_accepts_real_programs_and_partials():
    assert valid_prefix(ADD + "ret a + b\n}")
    assert valid_prefix(ADD + "re")            # partial keyword
    assert valid_prefix(ADD + "x :")           # partial :=
    assert valid_prefix(ADD + "x := a\n  ret x\n}")
    assert valid_prefix("fn main() !io {\n  print(\"hi")
    assert valid_prefix("struct Point { x:i64, y:i64 }\n"
                        "fn main() !io { p := Point{x:3, y:4}\n"
                        "  print(p.x) }")
    assert valid_prefix("fn f(n:i64) -> i64 {"
                        " s := 0 for i in 0..n { s += i } ret s }")
    assert valid_prefix("fn f(n:i64) -> !i64 {"
                        " if n == 0 { ret err(1) } ret ok(n) }")


def test_valid_prefix_rejects_gibberish_and_undeclared():
    assert not valid_prefix(ADD + "ret fasudwidffix\n}")
    assert not valid_prefix(ADD + "ret (a b)\n}")     # juxtaposition
    assert not valid_prefix(ADD + "if (a := 1) { ret a } }")
    assert not valid_prefix("ret 1")                  # top-level stmt
    assert not valid_prefix(ADD + "ret }")            # empty ret, value fn
    assert not valid_prefix("fn main() !io { ret 1 }")  # value in void
    assert not valid_prefix(ADD + "fn helper() { } }")  # nested decl
    assert not valid_prefix("fn main() !io { print(24 24) }")


def test_mask_v4_more_selective_than_v3_and_bans_specials():
    bpe = load_bpe6()
    # inside a call v3 passes most of the vocab; v4 does not.
    # (At statement start both allow ~570: any identifier piece is
    # a potential `name :=` declaration -- v4 then forces `:=`.)
    m4 = grammar_mask_v4("fn main() !io {\n  print(", bpe)
    m3 = grammar_mask_v3("fn main() !io {\n  print(", bpe)
    assert m4.shape == (771,) and m4.any()
    assert int(m4.sum()) < int(m3.sum()) // 2
    for special in (PRE, SUF, MID, DOC_SEP):
        assert not m4[special]
    # a piece spelling a declared-name continuation is allowed,
    # a gibberish identifier piece is not (if present in vocab)
    allowed = {bpe.tokens[i] for i in range(771) if m4[i]}
    assert "ret" not in allowed and "fn" in allowed  # closure arg


def test_mask_v4_falls_back_to_v3_on_invalid_prefix():
    bpe = load_bpe6()
    bad = "fn add(a:i64) -> i64 { ret fasudwidffix "
    assert np.array_equal(grammar_mask_v4(bad, bpe),
                          grammar_mask_v3(bad, bpe))


def test_mask_v4_bans_comment_escape_and_io_in_pure_fn():
    bpe = load_bpe6()
    m4 = grammar_mask_v4(ADD, bpe)
    assert not any("//" in bpe.tokens[i]
                   for i in range(771) if m4[i])
    # print requires !io; add() is pure
    assert not valid_prefix(ADD + "print(a) ret a }")
    assert valid_prefix("fn main() !io { print(1) }")
    assert not valid_prefix(ADD + "ret true }")   # ret type state
    assert not valid_prefix(ADD + "ret a() }")    # call of i64 param
