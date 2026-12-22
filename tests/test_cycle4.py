import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle4 import blocks_of, load_author, norm_hash, split_held, CLAUDE


def test_split_held_every_tenth():
    train, held = split_held(list(range(25)))
    assert held == [9, 19] and len(train) == 23
    assert not set(train) & set(held)


def test_norm_hash_ignores_header_and_whitespace():
    a = "<tok>\n// claude/x.tok\nfn main() !io { print(1) }\n"
    b = "<tok>\n// other/y.tok\n  fn main() !io { print(1) }  \n"
    assert norm_hash(a) == norm_hash(b)
    assert norm_hash(a) != norm_hash(a.replace("print(1)", "print(2)"))


def test_author_corpora_counts_and_no_leak():
    claude_train, claude_held, gem_train, gem_held, counts = load_author()
    assert counts["claude"] == dict(blocks=150, train=135, held=15,
                                    dropped_dup=0)
    g = counts["gemini_new"]
    assert (g["blocks"], g["train"], g["held"], g["dropped_dup"]) == \
        (165, 151, 14, 0)
    # held-out blocks are not in the training text
    for held_text, train_text in ((claude_held, claude_train),
                                  (gem_held, gem_train)):
        for b in blocks_of_text(held_text):
            assert norm_hash(b) not in {norm_hash(t)
                                        for t in blocks_of_text(train_text)}


def blocks_of_text(text):
    import re
    return [b for b in re.split(r"(?m)(?=^<tok>)", text) if b.strip()]


def test_claude_rejects_excluded():
    text = open(CLAUDE).read()
    for i in range(139, 148):  # batch2 must-rejects
        assert f"/{i}_" not in text
