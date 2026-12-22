"""Round AA: elf --greedy-fim text mode (native-wiring slice 1).

Parity claim: ghost text from --greedy-fim (BPE + build_prompt
truncation + greedy + suffix-echo trim, all inside the elf)
== finish_middle(q2_greedy_ids(build_prompt(...)))["text"],
on both real packs, psm/spm/l2r, no_repeat and cache variants,
truncation, tabs, literal FIM-special text, empty sides.
Scoped: sides <=8192 bytes (elf encode cap); above the cap the
elf windows to cursor-nearest bytes and only liveness is
asserted. Refusals exit 9 with REFUSE fim-*/args. No IDE
wiring, flag stays default-off, nothing here trains/pushes.
"""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim import (build_prompt, finish_middle, load_fim_bpe,
                     q2_greedy_fim, q2_greedy_ids)

ELF = "./tok_ai_mini_q2.elf"
TOK_PACK = "weights_medium_cycle6.int8.bin"
RUST_PACK = "../rust-ai-mini/weights_rust_phase1.int8.bin"
TOK_BPE = load_fim_bpe("bpe_tok768_stripped.json")
RUST_BPE = (load_fim_bpe("../rust-ai-mini/tokenizer/rust_bpe768.json")
            if os.path.exists(RUST_PACK) else None)

TOK_PRE = "fn main() !io {\n  let xs = [1, 2, 3];\n  "
TOK_SUF = "\n  print(total);\n}\n"
RUST_PRE = ("fn count_even(xs: &[i64]) -> usize {\n"
            "    let mut n = 0;\n    ")
RUST_SUF = "\n    n\n}\n"
LONG_PRE = "let alpha_beta_gamma = compute_value(x, y);\n" * 60
LONG_SUF = "print(alpha_beta_gamma + delta_epsilon);\n" * 60


def _parity(pack, bpe, pre, suf, fmt="psm", max_new=16,
            no_repeat=4, cache_lam=0.0):
    prompt = build_prompt(bpe, pre, suf, fmt=fmt, ctx=256,
                          max_new=max_new)
    ids = q2_greedy_ids(pack, prompt, no_repeat_ngram=no_repeat,
                        cache_lam=cache_lam)
    want = finish_middle(ids, bpe, suf)["text"]
    got = q2_greedy_fim(pack, pre, suf, fmt=fmt, max_new=max_new,
                        no_repeat_ngram=no_repeat,
                        cache_lam=cache_lam)
    assert got == want, (fmt, no_repeat, cache_lam,
                         repr(got), repr(want))
    return got


def _skip_if_no_elf():
    if not (os.path.exists(ELF) and os.path.exists(TOK_PACK)):
        print("skip greedy-fim (elf/pack absent)")
        return True
    return False


def test_fim_parity_tok_pack():
    if _skip_if_no_elf():
        return
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, TOK_SUF)               # defaults
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, TOK_SUF, fmt="spm",
            no_repeat=0)
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, TOK_SUF, fmt="l2r")
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, TOK_SUF, cache_lam=0.1)
    _parity(TOK_PACK, TOK_BPE, LONG_PRE, LONG_SUF, max_new=32)
    _parity(TOK_PACK, TOK_BPE, LONG_PRE, LONG_SUF, fmt="spm",
            max_new=32)


def test_fim_parity_edges():
    if _skip_if_no_elf():
        return
    # tab indentation: sanitize maps tab to one space, both sides
    _parity(TOK_PACK, TOK_BPE,
            "fn f() !io {\n\tlet total = 0;\n\t", "\n\tprint(total);\n}\n")
    # literal special text in user code never becomes a special id
    _parity(TOK_PACK, TOK_BPE,
            'fn f() !io {\n  print("<fim_pre>");\n  ', "\n}\n")
    # empty suffix / empty prefix are legal (one side conditions)
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, "")
    _parity(TOK_PACK, TOK_BPE, "", TOK_SUF)
    _parity(TOK_PACK, TOK_BPE, TOK_PRE, "", fmt="l2r")


def test_fim_parity_rust_pack():
    if _skip_if_no_elf() or RUST_BPE is None:
        print("skip rust pack (absent)")
        return
    _parity(RUST_PACK, RUST_BPE, RUST_PRE, RUST_SUF)
    _parity(RUST_PACK, RUST_BPE, RUST_PRE, RUST_SUF, fmt="spm",
            no_repeat=0)
    _parity(RUST_PACK, RUST_BPE, LONG_PRE, LONG_SUF, max_new=32)


def test_fim_encode_cap_liveness():
    # >8192-byte side: elf windows to cursor-nearest bytes;
    # parity is scoped out, liveness + bounded output is the claim
    if _skip_if_no_elf():
        return
    pre = "let alpha_beta_gamma = compute_value(x, y);\n" * 400
    assert len(pre) > 8192
    got = q2_greedy_fim(TOK_PACK, pre, TOK_SUF)
    assert isinstance(got, str) and len(got) < 4096


def test_fim_refusals():
    if _skip_if_no_elf():
        return
    with tempfile.TemporaryDirectory() as td:
        pre_p, suf_p = os.path.join(td, "pre"), os.path.join(td, "suf")
        open(pre_p, "w").write(TOK_PRE)
        open(suf_p, "w").write(TOK_SUF)
        empty_p = os.path.join(td, "empty")
        open(empty_p, "w").write("")
        cases = [
            ([pre_p, suf_p, "16", "xyz"], "REFUSE fim-fmt"),
            (["-", "-", "16"], "REFUSE fim-empty"),
            (["-", suf_p, "16", "l2r"], "REFUSE fim-empty"),
            ([empty_p, suf_p, "16"], "REFUSE fim-file"),
            ([os.path.join(td, "nope"), suf_p, "16"],
             "REFUSE fim-file"),
            ([pre_p, suf_p, "0"], "REFUSE args"),
            ([pre_p, suf_p, "abc"], "REFUSE args"),
            ([pre_p, suf_p, "16", "psm", "4", "1.5"], "REFUSE args"),
            ([pre_p, suf_p, "16", "psm", "4", "0", "extra"],
             "REFUSE args"),
            ([pre_p, suf_p, "999"], "REFUSE fim-ctx"),
        ]
        for args, want in cases:
            r = subprocess.run([ELF, "--greedy-fim", TOK_PACK] + args,
                               capture_output=True, text=True)
            assert r.returncode == 9, (args, r.returncode, r.stdout)
            assert want in r.stdout, (args, r.stdout)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name, flush=True)
    print("ALL PASS")
