"""Round F: IDE FIM seam (ide_fim.py) + Q2 --greedy-ids.

Prompt construction / truncation / stop rules / cache hook are
unit-tested with stub logits; the real-pack test runs greedy FIM
middles on the cycle6 Tok pack and the rust phase-1 pack through
both backends (Q2 elf KV-cache vs Python forward) and requires
exact id agreement. Quality of middles is not asserted (600-step
packs); format honesty is: PSM trained, SPM flagged untrained.
"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from ide_fim import (DOC_SEP, MID, PRE, SUF, build_prompt,
                     greedy_complete, load_fim_bpe, make_cache_hook,
                     q2_greedy_ids, trim_suffix_echo)

BPE6 = load_fim_bpe("bpe_tok768_stripped.json")


def test_prompt_formats_and_specials():
    pre, suf = "fn main() !io {\n  ", "\n}\n"
    psm = build_prompt(BPE6, pre, suf, fmt="psm")
    assert psm["ids"][0] == PRE and psm["ids"][-1] == MID
    suf_at = psm["ids"].index(SUF)
    assert psm["ids"][1:suf_at] == BPE6.encode(pre)
    assert psm["ids"][suf_at + 1:-1] == BPE6.encode(suf)
    assert psm["trained_format"] is True
    spm = build_prompt(BPE6, pre, suf, fmt="spm")
    assert spm["ids"][0] == SUF and spm["ids"][-1] == MID
    pre_at = spm["ids"].index(PRE)
    assert spm["ids"][1:pre_at] == BPE6.encode(suf)
    assert spm["ids"][pre_at + 1:-1] == BPE6.encode(pre)
    assert spm["trained_format"] is False   # untrained for cycle6
    l2r = build_prompt(BPE6, pre, suf, fmt="l2r")
    assert l2r["ids"] == BPE6.encode(pre)
    # literal special text in user code never becomes a special id
    p = build_prompt(BPE6, "print(\"<fim_pre>\");\n", "}\n")
    assert p["ids"].count(PRE) == 1 and p["ids"][0] == PRE
    for bad in (dict(fmt="xyz"),):
        try:
            build_prompt(BPE6, pre, suf, **bad)
            raise AssertionError("bad fmt accepted")
        except ValueError:
            pass
    try:
        build_prompt(BPE6, "", "")
        raise AssertionError("empty accepted")
    except ValueError:
        pass


def test_truncation_budget_guarantee():
    pre = "let alpha_beta_gamma = compute_value(x, y);\n" * 60
    suf = "print(alpha_beta_gamma + delta_epsilon);\n" * 60
    for fmt in ("psm", "spm"):
        p = build_prompt(BPE6, pre, suf, fmt=fmt, ctx=256,
                         max_new=32)
        assert len(p["ids"]) + 32 <= 256
        assert p["prompt_tokens"] == 256 - 32     # budget fully used
        assert p["prefix_truncated"] > 0
        assert p["suffix_truncated"] > 0
        # suffix capped near 40% of the 221-token budget
        assert p["suffix_tokens_kept"] <= int(221 * 0.4) + 1
        # kept prefix is the TAIL (nearest cursor), suffix the HEAD
        pre_ids, suf_ids = BPE6.encode(pre), BPE6.encode(suf)
        if fmt == "psm":
            kept_pre = p["ids"][1:p["ids"].index(SUF)]
            kept_suf = p["ids"][p["ids"].index(SUF) + 1:-1]
        else:
            kept_suf = p["ids"][1:p["ids"].index(PRE)]
            kept_pre = p["ids"][p["ids"].index(PRE) + 1:-1]
        assert kept_pre == pre_ids[-len(kept_pre):]
        assert kept_suf == suf_ids[:len(kept_suf)]
    # short suffix: slack flows to prefix
    p = build_prompt(BPE6, pre, "}\n", ctx=256, max_new=32)
    assert p["suffix_tokens_kept"] == p["suffix_tokens_total"]
    assert p["prompt_tokens"] == 256 - 32
    # tiny ctx refuses instead of degenerate prompt
    try:
        build_prompt(BPE6, pre, suf, ctx=40, max_new=32)
        raise AssertionError("tiny ctx accepted")
    except ValueError:
        pass


def _stub_logits(sequence):
    state = {"i": 0}

    def fn(ids):
        logits = np.full(771, -10.0)
        logits[sequence[min(state["i"], len(sequence) - 1)]] = 10.0
        state["i"] += 1
        return logits

    return fn


def test_stop_rules():
    prompt = build_prompt(BPE6, "fn f() {\n  ", "\n}\n", max_new=16)
    a = BPE6.encode("let x = 1;")
    b = BPE6.encode("let y = 2;")
    out = greedy_complete(prompt, BPE6,
                          _stub_logits(a + [DOC_SEP] + b),
                          suffix_text="\n}\n")
    assert out["ids"] == a and out["stop_reason"] == "stop_id_96"
    out = greedy_complete(prompt, BPE6, _stub_logits([PRE]))
    assert out["ids"] == [] and out["stop_reason"] == "stop_id_768"
    out = greedy_complete(prompt, BPE6,
                          _stub_logits(BPE6.encode("x") * 20))
    assert out["n_tokens"] == 16 and out["stop_reason"] == "max_new"
    nl = BPE6.encode("\n")[0]
    out = greedy_complete(prompt, BPE6,
                          _stub_logits(a + [nl] + b),
                          single_line=True)
    assert out["ids"] == a
    assert out["stop_reason"] == "single_line_newline"


def test_suffix_echo_trim():
    text, k = trim_suffix_echo("let x = 1;\n}\n", "\n}\n")
    assert (text, k) == ("let x = 1;\n}\n", 0)   # short: kept
    text, k = trim_suffix_echo("total = a + b;\nprint(total);",
                               "\nprint(total);\n}\n")
    assert text == "total = a + b;" and k == len("\nprint(total);")
    assert trim_suffix_echo("abc", "") == ("abc", 0)


def test_cache_hook_off_and_on():
    prompt = build_prompt(BPE6, "fn f() {\n  ", "\n}\n", max_new=4)
    # model always wants token A; cache (prefix repeats B after A
    # context...) -- construct: prefix ids end with X, cache bigram
    # X->B strong, model probs near-uniform favouring A slightly
    a = BPE6.encode("alpha")[0]
    b = BPE6.encode("beta")[0]
    x = BPE6.encode("gamma")[0]
    prefix_ids = [x, b] * 20 + [x]

    def logits_fn(ids):
        lg = np.zeros(771)
        lg[a] = 0.5
        return lg

    off = greedy_complete(prompt, BPE6, logits_fn,
                          cache_hook=make_cache_hook(prefix_ids,
                                                     lam=0.0))
    assert off["ids"][0] == a                    # identity at lam=0
    on = greedy_complete(prompt, BPE6, logits_fn,
                         cache_hook=make_cache_hook(prefix_ids,
                                                    lam=0.9))
    assert on["ids"][0] == b                     # cache wins at .9
    try:
        make_cache_hook(prefix_ids, lam=1.5)
        raise AssertionError("bad lam accepted")
    except ValueError:
        pass


def test_q2_refusals():
    elf = "./tok_ai_mini_q2.elf"
    pack = "weights_medium_cycle6.int8.bin"
    if not (os.path.exists(elf) and os.path.exists(pack)):
        print("skip q2 refusals (elf/pack absent)")
        return
    for arg, want in [("768,9999,770", "REFUSE id"),
                      ("768,abc,770", "REFUSE id"),
                      (",".join(["12"] * 250), "REFUSE ctx")]:
        r = subprocess.run([elf, "--greedy-ids", pack, arg, "32",
                            "1"], capture_output=True, text=True)
        assert r.returncode == 9, (arg[:30], r.stdout, r.stderr)
        assert want in r.stdout, (arg[:30], r.stdout)


def test_q2_long_prompt_rope_parity():
    # regression: ssn() range reduction broke RoPE past pos ~62;
    # a 150-id prompt must match Python logits (was maxdiff ~4.5)
    from ide_fim import python_logits_fn
    from int8_pack import load_int8
    pack = "../rust-ai-mini/weights_rust_phase1.int8.bin"
    if not os.path.exists(pack):
        print("skip long prompt (rust pack absent)")
        return
    p, cfg, _ = load_int8(pack)
    ids = [PRE] + BPE6.encode(
        "fn f() { let alpha = compute(beta, gamma);\n" * 12)[:140] \
        + [SUF, 10, 68, MID]
    assert len(ids) > 100
    ref = python_logits_fn(p, cfg)(ids)
    r = subprocess.run(["./tok_ai_mini_q2.elf", "--logits-ids", pack,
                        ",".join(map(str, ids))],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    tok = np.array([float(x) for x in r.stdout.split()])
    assert np.abs(tok - ref).max() < 1e-3, np.abs(tok - ref).max()
    assert tok.argmax() == ref.argmax()


def test_real_packs_greedy_parity():
    # cycle6 Tok pack + rust phase-1 pack, PSM (trained) + SPM
    # (flagged untrained): Q2 KV greedy ids == Python greedy ids
    from ide_fim import DEMO_CASES, DEMO_RUST, demo_pack
    packs = [("weights_medium_cycle6.int8.bin",
              "bpe_tok768_stripped.json", DEMO_CASES)]
    rust = "../rust-ai-mini/weights_rust_phase1.int8.bin"
    if os.path.exists(rust):
        packs.append((rust,
                      "../rust-ai-mini/tokenizer/rust_bpe768.json",
                      DEMO_RUST))
    for pack, merges, cases in packs:
        if not os.path.exists(pack):
            print("skip absent pack", pack)
            continue
        out = demo_pack(pack, pack, merges, cases)
        for row in out["rows"]:
            assert row["ids_match"], row
            assert not (set(row["q2_ids"]) &
                        {DOC_SEP, PRE, SUF, MID}), row
            assert row["trained_format"] == (row["fmt"] == "psm")


def test_early_stop_cut_rules():
    from ide_fim import early_stop_cut
    # blank line: cut before the new block, keep the first block
    ids = BPE6.encode("let x = 1;\n\nfn other() {\n  let y = 2;")
    cut = early_stop_cut(ids, BPE6, blank_line=True)
    assert cut is not None and cut[1] == "early_blank_line"
    assert BPE6.decode(ids[:cut[0]]) == "let x = 1;"
    # no blank line -> no cut; short cut ignored (min_tokens)
    assert early_stop_cut(BPE6.encode("let x = 1;\nlet y = 2;"),
                          BPE6, blank_line=True) is None
    short = BPE6.encode("x;\n\nlet y = 2;\nlet z = 3;")
    assert early_stop_cut(short, BPE6, blank_line=True) is None
    # repeated completed line cuts before its second occurrence;
    # short lines ("}") repeating do not fire
    ids = BPE6.encode("print(alpha);\nprint(beta);\n"
                      "print(alpha);\nprint(gamma);")
    cut = early_stop_cut(ids, BPE6, repeat_line=True)
    assert cut is not None and cut[1] == "early_repeat_line"
    assert BPE6.decode(ids[:cut[0]]).rstrip("\n") == \
        "print(alpha);\nprint(beta);"
    ids = BPE6.encode("if a {\n}\nif b {\n}\nret c;")
    assert early_stop_cut(ids, BPE6, repeat_line=True) is None
    # loop ngram: second occurrence onset is the cut
    a = BPE6.encode("alpha beta gamma delta ")
    ids = a + BPE6.encode("epsilon zeta ") + a
    cut = early_stop_cut(ids, BPE6, loop_ngram=len(a))
    assert cut is not None and cut[0] == len(ids) - len(a)
    assert early_stop_cut(ids, BPE6, loop_ngram=0) is None
    # earliest rule wins when several fire
    ids = BPE6.encode("print(alpha);\n\nprint(alpha);\nprint(x);")
    cut = early_stop_cut(ids, BPE6, blank_line=True,
                         repeat_line=True)
    assert cut[1] == "early_blank_line"


def test_no_repeat_ngram_blocking():
    from ide_fim import banned_ngram_tokens
    assert banned_ngram_tokens([1, 2, 3], 0) == frozenset()
    assert banned_ngram_tokens([1, 2, 3], 4) == frozenset()
    # tail (2,3) occurred at 0 followed by 4 -> 4 banned for n=3
    assert banned_ngram_tokens([2, 3, 4, 9, 2, 3], 3) == {4}
    # greedy: model wants to loop A B A B...; n=2 bans B after A
    # once A->B seen, so the loop breaks to the runner-up token
    prompt = build_prompt(BPE6, "fn f() { ", "}\n", max_new=8)
    a, b, c = (BPE6.encode(w)[0] for w in ("alpha", "beta", "gamma"))

    def logits_fn(ids):
        lg = np.full(771, -10.0)
        lg[a], lg[b], lg[c] = 3.0, 2.0, 1.0
        # alternate a/b by parity of generated count
        gen = len(ids) - len(prompt["ids"])
        lg[a if gen % 2 == 0 else b] = 10.0
        return lg

    loop = greedy_complete(prompt, BPE6, logits_fn)
    assert loop["ids"][:4] == [a, b, a, b]
    blocked = greedy_complete(prompt, BPE6, logits_fn,
                              no_repeat_ngram=2)
    assert blocked["ids"][:3] == [a, b, a]
    assert blocked["ids"][3] != b     # A->B repeat banned
    # early_stop in-loop == post-hoc truncation of the same ids
    seq = BPE6.encode("let x = 1;\n\nfn other() {") + [DOC_SEP]
    prompt32 = build_prompt(BPE6, "fn f() { ", "}\n", max_new=32)
    out = greedy_complete(prompt32, BPE6, _stub_logits(seq),
                          early_stop=dict(blank_line=True))
    assert out["stop_reason"] == "early_blank_line"
    assert out["text"] == "let x = 1;"


def test_cache_hook_suffix_and_default():
    from ide_fim import RECOMMENDED_CACHE_LAM, default_cache_hook
    # suffix counts: token only in suffix gets cache mass;
    # prefix-only hook does not know it
    a = BPE6.encode("alpha")[0]
    b = BPE6.encode("beta")[0]
    x = BPE6.encode("gamma")[0]
    uniform = np.full(771, 1.0 / 771)
    pre_only = make_cache_hook([x, a] * 5, lam=1.0)
    with_suf = make_cache_hook([x, a] * 5, lam=1.0,
                               suffix_ids=[b] * 10)
    assert with_suf([], [], uniform)[b] > \
        pre_only([], [], uniform)[b]
    # empty suffix == original hook exactly
    p1 = make_cache_hook([x, a, x], lam=0.3)([], [a], uniform)
    p2 = make_cache_hook([x, a, x], lam=0.3,
                         suffix_ids=[])([], [a], uniform)
    assert np.allclose(p1, p2)
    # no fake cursor-crossing bigram: prefix ends x, suffix starts
    # b; prev=x must not gain b from the suffix head alone beyond
    # unigram mass -- compare vs suffix with same unigrams but
    # bigrams elsewhere
    h1 = make_cache_hook([a, x], lam=1.0, suffix_ids=[b, a, b])
    h2 = make_cache_hook([a, x], lam=1.0, suffix_ids=[a, b, b])
    assert np.allclose(h1([], [], uniform), h2([], [], uniform))
    # default hook: round-G lam, prompt kept-window ids
    prompt = build_prompt(BPE6, "fn f() { let alpha = 1; ",
                          "\n  print(alpha);\n}\n")
    hook = default_cache_hook(prompt)
    assert hook.lam == RECOMMENDED_CACHE_LAM == 0.1
    probs = hook(prompt["ids"], [], uniform)
    assert abs(probs.sum() - 1.0) < 1e-9
    assert prompt["prefix_ids"] and prompt["suffix_ids"]


def test_q2_cache_no_repeat_refusals():
    # round I elf args: bad no_repeat/lam, lone cache segment,
    # malformed FIM layout under cache -- all REFUSE exit 9,
    # never silently raw
    elf = "./tok_ai_mini_q2.elf"
    pack = "weights_medium_cycle6.int8.bin"
    if not (os.path.exists(elf) and os.path.exists(pack)):
        print("skip q2 cache refusals (elf/pack absent)")
        return
    good = "768,12,20,769,40,770"
    for extra, want in [(["16", "1", "-4"], "REFUSE args"),
                        (["16", "1", "4", "1.5"], "REFUSE args"),
                        (["16", "1", "4", "-0.1"], "REFUSE args"),
                        (["16", "1", "4", "0.1", "12"],
                         "REFUSE args"),
                        (["16", "1", "4", "0.1", "9999", "40"],
                         "REFUSE id"),
                        (["16", "1", "x"], "REFUSE args")]:
        r = subprocess.run([elf, "--greedy-ids", pack, good]
                           + extra, capture_output=True, text=True)
        assert r.returncode == 9, (extra, r.stdout, r.stderr)
        assert want in r.stdout, (extra, r.stdout)
    # malformed FIM (no SUF) + cache: segment split would be a
    # guess, so REFUSE cache; same prompt raw still runs
    r = subprocess.run([elf, "--greedy-ids", pack, "768,12,770",
                        "16", "1", "4", "0.1"],
                       capture_output=True, text=True)
    assert r.returncode == 9 and "REFUSE cache" in r.stdout
    r = subprocess.run([elf, "--greedy-ids", pack, "768,12,770",
                        "16", "1", "0", "0"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    # seam-side validation raises before any subprocess
    prompt = build_prompt(BPE6, "fn f() { ", "}\n")
    for kw in (dict(no_repeat_ngram=-1), dict(cache_lam=1.5),
               dict(cache_lam=-0.1)):
        try:
            q2_greedy_ids(pack, prompt, **kw)
            raise AssertionError(f"bad {kw} accepted")
        except ValueError:
            pass


def test_q2_cache_no_repeat_parity():
    # round I: elf cache+no_repeat == Python greedy_complete
    # with make_cache_hook, exact ids, both packs, PSM+SPM.
    # lam=0.9 rows are cache-dominated, so a formula drift
    # (uni/bi weights, cursor-crossing bigram, chain pairs)
    # flips ids there even when lam=0.1 would not notice.
    from ide_fim import (DEMO_CASES, DEMO_RUST, greedy_complete,
                         make_cache_hook, python_logits_fn)
    from int8_pack import load_int8
    packs = [("weights_medium_cycle6.int8.bin",
              "bpe_tok768_stripped.json", DEMO_CASES)]
    rust = "../rust-ai-mini/weights_rust_phase1.int8.bin"
    if os.path.exists(rust):
        packs.append((rust,
                      "../rust-ai-mini/tokenizer/rust_bpe768.json",
                      DEMO_RUST))
    for pack, merges, cases in packs:
        if not os.path.exists(pack):
            print("skip absent pack", pack)
            continue
        bpe = load_fim_bpe(merges)
        p, cfg, _ = load_int8(pack)
        fn = python_logits_fn(p, cfg)
        for case in cases:
            for fmt in ("psm", "spm"):
                prompt = build_prompt(
                    bpe, case["prefix"], case["suffix"], fmt=fmt,
                    ctx=cfg["ctx"], max_new=16)
                whole_pre = (prompt["prefix_ids"] * 3
                             + prompt["suffix_ids"])
                whole_suf = prompt["suffix_ids"] * 2
                variants = [
                    # (no_repeat, lam, cache_pre, cache_suf)
                    (4, 0.0, None, None),
                    (4, 0.1, None, None),
                    (0, 0.9, None, None),
                    (4, 0.9, whole_pre, whole_suf),
                    (4, 0.1, [], whole_suf),   # empty segment
                ]
                for nr, lam, wp, ws in variants:
                    elf_ids = q2_greedy_ids(
                        pack, prompt, no_repeat_ngram=nr,
                        cache_lam=lam, cache_prefix_ids=wp,
                        cache_suffix_ids=ws)
                    hook = make_cache_hook(
                        prompt["prefix_ids"] if wp is None else wp,
                        lam=lam,
                        suffix_ids=(prompt["suffix_ids"]
                                    if ws is None else ws)) \
                        if lam else None
                    py = greedy_complete(
                        prompt, bpe, fn,
                        suffix_text=case["suffix"],
                        cache_hook=hook, no_repeat_ngram=nr)
                    assert elf_ids == py["ids"], (
                        pack, case["name"], fmt, nr, lam,
                        wp is not None, elf_ids, py["ids"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
