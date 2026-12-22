import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from cycle4 import norm_hash
from cycle5 import AUTHORS, EXCLUDED, WEIGHTS, load_authors


def blocks_of_text(text):
    return [b for b in text.split("\x00") if b.strip()]


def test_all_authors_wired_with_weights():
    assert [a[0] for a in AUTHORS] == \
        ["claude", "gemini_new", "kimi", "deepseek", "chatgpt"]
    assert WEIGHTS["dr"] == 8 and WEIGHTS["chatgpt"] == 2
    assert "gemini_old" in EXCLUDED and "selfdistill" in EXCLUDED


def test_author_counts_and_no_leak_or_dup():
    authors, counts = load_authors()
    # cycle-4 counts preserved for claude/gemini_new
    assert (counts["claude"]["blocks"], counts["claude"]["train"],
            counts["claude"]["held"]) == (150, 135, 15)
    assert (counts["gemini_new"]["blocks"],
            counts["gemini_new"]["held"]) == (165, 14)
    assert counts["kimi"]["blocks"] == 50
    assert counts["deepseek"]["blocks"] == 267
    assert counts["chatgpt"]["blocks"] == 400
    seen = set()
    for label, _, _ in AUTHORS:
        train_text, held_text = authors[label]
        train_hashes = [norm_hash(b) for b in blocks_of_text(train_text)]
        held_hashes = {norm_hash(b) for b in blocks_of_text(held_text)}
        assert len(train_hashes) == counts[label]["train"]
        assert len(held_hashes) == counts[label]["held"]
        # no held leakage, no dup within or across authors
        assert not held_hashes & set(train_hashes)
        assert len(set(train_hashes)) == len(train_hashes)
        assert not seen & set(train_hashes)
        seen.update(train_hashes)
