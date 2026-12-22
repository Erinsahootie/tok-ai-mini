"""IDE embedding seam: FIM prompt construction + greedy autocomplete
for the Q2 packs (local, 2026-12-22). Reference implementation the
Tok IDE host mirrors; nothing here trains or pushes.

The seam, end to end:
  IDE cursor -> (prefix_text, suffix_text)
    -> build_prompt()  : PSM/SPM/L2R token ids, budget-truncated
    -> backend         : Q2 elf --greedy-ids (KV-cache, Tok) OR
                         Python forward (tests / fallback)
    -> stop rules      : stop ids, max_new, single-line, suffix echo
    -> middle text     : inserted at the cursor

Why ids, not text: tok_ai_mini_q2.tok's text prompt path is
plain-text BPE and can never emit the FIM specials 768/769/770.
--greedy-ids / --logits-ids (added with this seam) take the prompt
as comma ids, stop=1 stops before doc-sep/FIM specials, and
prompt+max_new > ctx is REFUSED -- the sampler's drop-oldest-half
KV rebuild would silently destroy FIM structure, so the seam
guarantees prompt_len + max_new <= ctx by truncation up front.

Format honesty: cycle-6 (Tok) and rust phase-1 packs were trained
PSM only (PRE prefix SUF suffix MID middle). SPM (SUF suffix PRE
prefix MID middle) is the cycle-7-prep proposal -- same specials,
prefix tail adjacent to MID -- but UNTRAINED for both packs;
build_prompt flags it (trained_format=False) and the default stays
"psm" until a cycle-7/SPM-trained pack exists. L2R (prefix only)
is the no-suffix fallback.

Truncation: budget = ctx - 3 specials - max_new. Suffix gets up to
40% of budget (its head, nearest the cursor), prefix the rest
(its tail, nearest the cursor); unused suffix budget flows to
prefix and vice versa. Trained geometry was prefix/suffix >=20,
middle 12-43 at seq128; max_new defaults to 16 (round H: cap16
beat cap32 on edit-sim on both packs, middles overshoot into
garbage past ~16; hosts wanting block completion pass 32
explicitly) and tiny contexts refuse rather than emit a
degenerate prompt.

Stop rules (in order):
  1. stop id (96 doc-sep, 768/769/770) -- never emitted; this is
     the trained end-of-middle signal (middle + doc-sep in training).
  2. max_new tokens.
  3. single_line=True: stop before a token whose piece contains a
     newline (inline completion; off by default, block completion
     is the trained shape).
  4. suffix echo (post-process, trim_suffix_echo): if the generated
     text ends by repeating the start of the suffix, trim the
     overlap so insertion does not duplicate code already present.
Repetition / early-stop lever (round H, ide_fim_eval.py): greedy
on a 1M model loops and runs past the middle (baseline32 repeat-
6gram middles: Tok 10/48, Rust 37/48). Measured, pre-registered
bar (edit-sim +>=0.01 both packs, repeat rate not up, >=12 tok):
  5. early_stop=dict(blank_line=, repeat_line=, loop_ngram=):
     truncation rules (early_stop_cut); only shorten, never
     change earlier tokens, apply post-hoc to Q2 ids host-side.
     NONE cleared the bar (blank/repeat rarely fire on Rust
     loops; loop-cut kills repeats but loses content) -- off
     by default, available opt-in.
  6. no_repeat_ngram=n: ban the token completing an n-gram
     already in the middle (blocking). n=4 CLEARED the bar
     (edit-sim +0.016 Tok / +0.031 Rust at n=16/pack,
     repeat-6gram 0/16 both, length kept ~31) and is the
     default on BOTH backends since round I ported it into
     the Q2 elf; n=6 was flat on Tok. Pass 0 for raw
     trajectories (eval baselines do, explicitly).

Cache-LM hook: greedy_complete accepts cache_hook(context_ids,
generated_ids, model_probs) -> probs, interpolated as
P = (1-lam) P_model + lam P_cache. make_cache_hook builds the
current-file bigram/unigram cache from cycle6_cache_eval (uni 0.3,
bi 3.0, floor 0.01), from prefix_ids plus optional suffix_ids
(the visible file after the cursor; bigrams counted within each
segment, never across the cursor). Round G (ide_fim_eval.py)
measured it on the FIM held protocol: prefix+suffix lam=0.1
cleared the pre-registered bar on both packs (Tok middle NLL
2.0097 -> 1.9226, Rust 3.2881 -> 3.1397; prefix-only also won,
less). RECOMMENDED_CACHE_LAM / default_cache_hook(prompt) carry
that setting for scoring on the Python backend (greedy confirm
was flat-to-negative, see RECOMMENDED_CACHE_LAM); make_cache_
hook's own lam defaults to 0.0 so enabling is explicit.
Round I ported the cache into the Q2 elf (exact formula,
segments parsed from the PSM/SPM prompt, or whole-file ids via
cache_prefix_ids/cache_suffix_ids override): q2_greedy_ids
takes cache_lam, default 0.0 -- greedy cache stays opt-in
(round H: TF win did not transfer; cache+no_repeat4 was the
marginal candidate), scoring keeps RECOMMENDED_CACHE_LAM.

Usage (receipt demo, greedy on both real packs):
  python3 ide_fim.py --demo [--receipt ide_fim_receipt.json]
"""
import argparse, collections, json, os, subprocess, time

import numpy as np

from bpe import BASE, BPE

BPE_VOCAB = 768
PRE, SUF, MID = 768, 769, 770
DOC_SEP = BASE.index("\x00")            # 96
STOP_IDS = frozenset({DOC_SEP, PRE, SUF, MID})
FIM_SPECIALS = ["<fim_pre>", "<fim_suf>", "<fim_mid>"]
# packs trained PSM; SPM is cycle-7 prep, untrained for these
TRAINED_FORMATS = {"psm": True, "spm": False, "l2r": True}
# Round G (ide_fim_eval_receipt.json): prefix+suffix cache at
# lam=0.1 cleared the pre-registered TF bar on both packs (Tok
# middle NLL 2.0097->1.9226, Rust 3.2881->3.1397, argmax up on
# both) -- but round H greedy confirm (n=48/pack) showed sim
# -0.001/-0.002 and more Rust repeats, so this lam is for
# SCORING/reranking, not a greedy default. Round I: the elf
# accepts it explicitly (q2_greedy_ids cache_lam), default 0.
RECOMMENDED_CACHE_LAM = 0.1


class FimBPE(BPE):
    """768-merge BPE + FIM specials 768..770 (cycle6/rust shape).

    encode() is plain-text only: literal "<fim_pre>" in user code
    encodes as ordinary characters, never as the special id --
    specials enter only via build_prompt. decode() renders specials
    visibly so leaked specials are obvious, not silent.
    """

    def __init__(self, merges):
        super().__init__(merges)
        assert len(self.tokens) == BPE_VOCAB, len(self.tokens)
        self.tokens = self.tokens + FIM_SPECIALS

    @property
    def vocab(self):
        return len(self.tokens)


def load_fim_bpe(path):
    return FimBPE([tuple(m) for m in json.load(open(path))["merges"]])


def build_prompt(bpe, prefix_text, suffix_text, fmt="psm", ctx=256,
                 max_new=16, suffix_frac=0.4):
    """(prefix, suffix) text -> prompt dict with ids + accounting.

    Guarantees len(ids) + max_new <= ctx (Q2 --greedy-ids refuses
    otherwise). Raises ValueError on empty prefix+suffix, bad fmt,
    or a ctx too small to hold specials + max_new + any context.
    """
    if fmt not in TRAINED_FORMATS:
        raise ValueError(f"fmt {fmt!r} not in {sorted(TRAINED_FORMATS)}")
    if max_new < 1:
        raise ValueError(f"max_new {max_new} < 1")
    pre_all = bpe.encode(prefix_text)
    suf_all = [] if fmt == "l2r" else bpe.encode(suffix_text)
    if not pre_all and not suf_all:
        raise ValueError("empty prefix and suffix: nothing to "
                         "condition on")
    n_special = 0 if fmt == "l2r" else 3
    budget = ctx - n_special - max_new
    if budget < 8:
        raise ValueError(f"ctx {ctx} too small for max_new "
                         f"{max_new} + {n_special} specials "
                         f"(context budget {budget} < 8)")
    suf_cap = int(budget * suffix_frac) if suf_all else 0
    suf = suf_all[:suf_cap]
    pre = pre_all[-(budget - len(suf)):] if pre_all else []
    if len(pre) + len(suf) < budget and suf_all:
        # prefix was short: give the slack back to the suffix head
        suf = suf_all[:budget - len(pre)]
    if fmt == "psm":
        ids = [PRE] + pre + [SUF] + suf + [MID]
    elif fmt == "spm":
        ids = [SUF] + suf + [PRE] + pre + [MID]
    else:
        ids = list(pre)
    assert len(ids) + max_new <= ctx
    return dict(
        fmt=fmt, ids=ids, ctx=ctx, max_new=max_new,
        trained_format=TRAINED_FORMATS[fmt],
        prefix_tokens_total=len(pre_all), prefix_tokens_kept=len(pre),
        suffix_tokens_total=len(suf_all), suffix_tokens_kept=len(suf),
        prefix_truncated=len(pre_all) - len(pre),
        suffix_truncated=len(suf_all) - len(suf),
        prefix_ids=list(pre), suffix_ids=list(suf),
        prompt_tokens=len(ids))


def trim_suffix_echo(text, suffix_text, min_overlap=4):
    """Trim generated text that repeats the suffix's start.

    Longest k >= min_overlap with text.endswith(suffix[:k]) is cut.
    Short overlaps (<4 chars: "}", ");") are kept -- they are as
    likely real code as echo, and cutting them breaks blocks.
    Returns (text, trimmed_chars).
    """
    best = 0
    for k in range(min_overlap, min(len(text), len(suffix_text)) + 1):
        if text.endswith(suffix_text[:k]):
            best = k
    if best:
        return text[:-best], best
    return text, 0


def make_cache_hook(prefix_ids, lam=0.0, vocab=771, suffix_ids=()):
    """Current-file cache-LM hook (cycle6_cache_eval formula).

    Returns hook(context_ids, generated_ids, model_probs) -> probs.
    lam=0.0 (default) is identity: the hook is wired but off until
    FIM-middle validation clears its bar (see module docstring).
    suffix_ids adds the visible file after the cursor to the
    counts; bigrams are counted within prefix / within suffix /
    along prefix-tail+generated, never across the cursor (that
    transition does not exist in the file). Empty suffix_ids is
    exactly the original prefix-only hook.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam {lam} not in [0,1]")
    base = list(prefix_ids)
    suffix = list(suffix_ids)

    def hook(context_ids, generated_ids, model_probs):
        if lam == 0.0:
            return model_probs
        gen = list(generated_ids)
        chain = base[-1:] + gen          # cursor continuation
        seen = base + suffix + gen
        prev = chain[-1] if chain else -1
        uni = collections.Counter(seen)
        pairs = (list(zip(base, base[1:]))
                 + list(zip(suffix, suffix[1:]))
                 + list(zip(chain, chain[1:])))
        bi = collections.Counter(b for a, b in pairs if a == prev)
        pc = np.full(vocab, 0.01)
        for tok, c in uni.items():
            if tok < vocab:
                pc[tok] += 0.3 * c
        for tok, c in bi.items():
            if tok < vocab:
                pc[tok] += 3.0 * c
        pc /= pc.sum()
        return (1.0 - lam) * model_probs + lam * pc

    hook.lam = lam
    return hook


def default_cache_hook(prompt, lam=RECOMMENDED_CACHE_LAM, vocab=771):
    """Round-G measured cache for a build_prompt dict: prefix +
    suffix kept-window ids at RECOMMENDED_CACHE_LAM. The kept
    window matches the eval protocol (prefix<=50/suffix<=40).
    Whole-file cache: round J (ide_fim_eval2.py); on the elf
    path pass cache_prefix_ids/cache_suffix_ids to
    q2_greedy_ids instead of building a hook."""
    return make_cache_hook(prompt["prefix_ids"], lam=lam,
                           vocab=vocab,
                           suffix_ids=prompt["suffix_ids"])


def _tokens_before_char(out_ids, bpe, char_idx):
    """# tokens lying fully before char_idx in the decoded text.
    A token straddling char_idx is excluded (its piece is cut)."""
    n, pos = 0, 0
    for tok in out_ids:
        pos += len(bpe.tokens[tok])
        if pos > char_idx:
            break
        n += 1
    return n


def early_stop_cut(out_ids, bpe, blank_line=False, repeat_line=False,
                   loop_ngram=0, min_tokens=4):
    """Earliest truncation cut for a generated middle, or None.

    Returns (cut_len, reason): keep out_ids[:cut_len]. Rules:
      blank_line: cut before the first "\\n\\n" (block ended; the
        demo middles run on into a new function after one).
      repeat_line: cut before the second occurrence of a completed
        line whose stripped text is >=4 chars (loop signature;
        short lines like "}" repeat legitimately).
      loop_ngram=n: cut to before the first repeated n-gram's
        second occurrence (token-level loop onset).
    Cuts shorter than min_tokens are ignored (a 1-token middle is
    a refusal, not a completion) -- except the rule then simply
    does not fire on that occurrence. Pure function of the
    generated prefix, so post-hoc truncation of Q2 ids and
    in-loop stopping in greedy_complete agree exactly.
    """
    out = list(out_ids)
    cuts = []
    if blank_line or repeat_line:
        text = bpe.decode(out)
        if blank_line:
            i = text.find("\n\n")
            while i >= 0:      # all: an early cut <min must not
                cuts.append((_tokens_before_char(out, bpe, i),
                             "early_blank_line"))   # block a later one
                i = text.find("\n\n", i + 1)
        if repeat_line:
            seen, pos = {}, 0
            for line in text.split("\n")[:-1]:   # completed only
                key = line.strip()
                if len(key) >= 4:
                    if key in seen:
                        cuts.append(
                            (_tokens_before_char(out, bpe, pos),
                             "early_repeat_line"))
                    else:
                        seen[key] = pos
                pos += len(line) + 1
    if loop_ngram and loop_ngram >= 2:
        n = int(loop_ngram)
        grams = {}
        for e in range(n, len(out) + 1):
            gram = tuple(out[e - n:e])
            if gram in grams and grams[gram] <= e - 2 * n:
                cuts.append((e - n, f"early_loop_ngram{n}"))
            grams.setdefault(gram, e - n)
    cuts = [c for c in cuts if min_tokens <= c[0] < len(out)]
    return min(cuts) if cuts else None


def banned_ngram_tokens(out_ids, n):
    """Tokens that would complete an n-gram already in out_ids.

    no_repeat_ngram blocking: with generated tail = the last
    n-1 tokens, any earlier occurrence of that (n-1)-gram bans
    the token that followed it. n<2 bans nothing.
    """
    out = list(out_ids)
    if not n or n < 2 or len(out) < n:
        return frozenset()
    tail = tuple(out[-(n - 1):])
    return frozenset(out[i + n - 1] for i in range(len(out) - n + 1)
                     if tuple(out[i:i + n - 1]) == tail)


def greedy_complete(prompt, bpe, logits_fn, suffix_text="",
                    cache_hook=None, single_line=False,
                    no_repeat_ngram=4, early_stop=None):
    """Greedy middle from a build_prompt dict via logits_fn(ids).

    logits_fn(full_ids) -> 1-D logits for the next token. This is
    the Python-backend path; the Q2 elf path is q2_greedy_ids +
    finish_middle (same cache/no-repeat semantics since round I),
    with early_stop truncation applied host-side via early_stop_cut
    (identical result, since truncation never changes earlier
    tokens). early_stop is a dict of early_stop_cut kwargs or
    None (off). Returns ids/text/stop_reason accounting.
    """
    ids = list(prompt["ids"])
    out, reason = [], "max_new"
    for _ in range(prompt["max_new"]):
        logits = np.asarray(logits_fn(ids), dtype=np.float64)
        if cache_hook is not None:
            lg = logits - logits.max()
            probs = np.exp(lg) / np.exp(lg).sum()
            score = cache_hook(ids, out, probs)
        else:
            score = logits
        banned = banned_ngram_tokens(out, no_repeat_ngram)
        if banned:
            score = np.array(score, dtype=np.float64)
            score[list(banned)] = -np.inf
        nxt = int(np.argmax(score))
        if nxt in STOP_IDS:
            reason = f"stop_id_{nxt}"
            break
        if single_line and "\n" in bpe.tokens[nxt]:
            reason = "single_line_newline"
            break
        out.append(nxt)
        ids.append(nxt)
        if early_stop:
            cut = early_stop_cut(out, bpe, **early_stop)
            if cut is not None:
                out, reason = out[:cut[0]], cut[1]
                break
    return finish_middle(out, bpe, suffix_text, reason)


def finish_middle(out_ids, bpe, suffix_text="", reason="max_new"):
    """Generated ids -> insertion text (suffix-echo trim applied)."""
    text = bpe.decode(list(out_ids))
    text, trimmed = trim_suffix_echo(text, suffix_text)
    return dict(ids=list(out_ids), text=text, stop_reason=reason,
                suffix_echo_trimmed=trimmed,
                n_tokens=len(out_ids))


def q2_greedy_ids(pack_path, prompt, elf="./tok_ai_mini_q2.elf",
                  no_repeat_ngram=4, cache_lam=0.0,
                  cache_prefix_ids=None, cache_suffix_ids=None):
    """Q2 backend: elf --greedy-ids with FIM stop ids on.

    Round I port: no_repeat_ngram (default 4, matching
    greedy_complete; pass 0 for the raw baseline trajectory)
    and cache_lam (default 0.0 -- cache is scoring-only /
    greedy opt-in, round H) run inside the elf with
    make_cache_hook's exact formula. Cache segments default
    to the prompt's own prefix/suffix (elf parses PSM/SPM);
    cache_prefix_ids/cache_suffix_ids override them (e.g.
    whole-file ids beyond the kept window; either may be []
    for an empty segment). Returns generated middle ids
    (stop id never included). Raises RuntimeError with the
    elf's REFUSE line on refusal -- the seam never silently
    falls back to a text prompt.
    """
    if no_repeat_ngram < 0:
        raise ValueError(f"no_repeat_ngram {no_repeat_ngram} < 0")
    if not 0.0 <= cache_lam <= 1.0:
        raise ValueError(f"cache_lam {cache_lam} not in [0,1]")
    arg = ",".join(str(i) for i in prompt["ids"])
    cmd = [elf, "--greedy-ids", pack_path, arg,
           str(prompt["max_new"]), "1", str(int(no_repeat_ngram)),
           f"{cache_lam:.6g}"]
    if cache_prefix_ids is not None or cache_suffix_ids is not None:
        for seg in (cache_prefix_ids, cache_suffix_ids):
            cmd.append(",".join(str(i) for i in seg) if seg else "-")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"q2 refused ({r.returncode}): "
            f"{(r.stdout + r.stderr).strip()}")
    return [int(x) for x in r.stdout.split()]


def q2_greedy_fim(pack_path, prefix_text, suffix_text, fmt="psm",
                  max_new=16, elf="./tok_ai_mini_q2.elf",
                  no_repeat_ngram=4, cache_lam=0.0):
    """Q2 text backend (round AA, native-wiring slice 1): elf
    --greedy-fim does BPE + build_prompt truncation + greedy +
    suffix-echo trim inside the elf and prints only ghost text,
    so a host with no BPE (tok-native-ide) writes prefix/suffix
    temp files and reads the ghost. Defaults are the host
    defaults (psm/cap16/no_repeat4/cache0), matching the elf's.
    Returns the ghost text exactly as printed (no trailing
    newline added by the elf). Parity claim, tested in
    tests/test_greedy_fim.py: == finish_middle(q2_greedy_ids(
    build_prompt(...)), bpe, suffix_text)["text"] for ASCII
    sides <=8192 bytes (the elf's encode cap; above it the elf
    windows to the bytes nearest the cursor, and non-ASCII is
    per-byte in the elf vs per-character in sanitize -- parity
    is scoped out in both cases).
    Raises RuntimeError with the elf's REFUSE line on refusal.
    """
    if fmt not in TRAINED_FORMATS:
        raise ValueError(f"fmt {fmt!r} not in {sorted(TRAINED_FORMATS)}")
    if max_new < 1:
        raise ValueError(f"max_new {max_new} < 1")
    if no_repeat_ngram < 0:
        raise ValueError(f"no_repeat_ngram {no_repeat_ngram} < 0")
    if not 0.0 <= cache_lam <= 1.0:
        raise ValueError(f"cache_lam {cache_lam} not in [0,1]")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="tok-fim-") as td:
        pre_p = os.path.join(td, "prefix.txt")
        suf_p = os.path.join(td, "suffix.txt")
        with open(pre_p, "w", encoding="utf-8") as f:
            f.write(prefix_text)
        with open(suf_p, "w", encoding="utf-8") as f:
            f.write(suffix_text)
        # "-" = empty side (elf tryreadfile cannot tell an empty
        # file from a missing one; empty files refuse fim-file)
        cmd = [elf, "--greedy-fim", pack_path,
               pre_p if prefix_text else "-",
               suf_p if suffix_text else "-",
               str(int(max_new)), fmt, str(int(no_repeat_ngram)),
               f"{cache_lam:.6g}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"q2 fim refused ({r.returncode}): "
            f"{(r.stdout + r.stderr).strip()}")
    return r.stdout


def python_logits_fn(p, cfg):
    from model2 import forward

    def fn(ids):
        return forward(p, cfg, np.array([ids[-cfg["ctx"]:]]))[0][0, -1]

    return fn


# --- demo / receipt ---------------------------------------------------

DEMO_CASES = [
    dict(name="tok_fn_body",
         prefix="fn main() !io {\n  let xs = [1, 2, 3];\n  ",
         suffix="\n  print(total);\n}\n"),
    dict(name="tok_if_block",
         prefix="fn abs(x: i64) -> i64 {\n  if x < 0 {\n    ",
         suffix="\n  }\n  ret x;\n}\n"),
]
DEMO_RUST = [
    dict(name="rust_fn_body",
         prefix="fn count_even(xs: &[i64]) -> usize {\n"
                "    let mut n = 0;\n    ",
         suffix="\n    n\n}\n"),
    dict(name="rust_match_arm",
         prefix="fn label(r: Result<i64, String>) -> String {\n"
                "    match r {\n        Ok(value) => ",
         suffix=",\n        Err(e) => e,\n    }\n}\n"),
]


def demo_pack(name, pack, merges_path, cases, max_new=32):
    """Greedy FIM middles via Q2 elf AND Python forward; ids must
    match exactly (KV-cache parity through the seam)."""
    from int8_pack import load_int8
    bpe = load_fim_bpe(merges_path)
    p, cfg, _ = load_int8(pack)
    rows = []
    for case in cases:
        for fmt in ("psm", "spm"):
            prompt = build_prompt(bpe, case["prefix"], case["suffix"],
                                  fmt=fmt, ctx=cfg["ctx"],
                                  max_new=max_new)
            # no_repeat_ngram=0 both sides: demo is raw Q2/Python
            # id parity (round-I parity incl. blocking/cache is
            # tests/test_ide_fim.py::test_q2_cache_no_repeat_parity)
            q2_ids = q2_greedy_ids(pack, prompt, no_repeat_ngram=0)
            py = greedy_complete(prompt, bpe, python_logits_fn(p, cfg),
                                 suffix_text=case["suffix"],
                                 no_repeat_ngram=0)
            # Q2 stops at stop-id/max_new only; Python stop_reason
            # says which. Ids must agree token for token.
            rows.append(dict(
                case=case["name"], fmt=fmt,
                trained_format=prompt["trained_format"],
                prompt_tokens=prompt["prompt_tokens"],
                q2_ids=q2_ids, python_ids=py["ids"],
                ids_match=q2_ids == py["ids"],
                stop_reason=py["stop_reason"],
                middle_text=py["text"],
                suffix_echo_trimmed=py["suffix_echo_trimmed"]))
            print(name, case["name"], fmt,
                  "match" if q2_ids == py["ids"] else "MISMATCH",
                  py["stop_reason"], repr(py["text"][:80]), flush=True)
    return dict(pack=pack, cfg=cfg, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--receipt", default="ide_fim_receipt.json")
    args = ap.parse_args()
    if not args.demo:
        ap.error("--demo is the only mode (seam is a library)")
    t0 = time.time()
    packs = [demo_pack("cycle6", "weights_medium_cycle6.int8.bin",
                       "bpe_tok768_stripped.json", DEMO_CASES)]
    rust_pack = "../rust-ai-mini/weights_rust_phase1.int8.bin"
    if os.path.exists(rust_pack):
        packs.append(demo_pack(
            "rust", rust_pack,
            "../rust-ai-mini/tokenizer/rust_bpe768.json", DEMO_RUST))
    receipt = dict(
        kind="ide_fim_seam_demo", local_only=True,
        note="greedy FIM middles through build_prompt -> Q2 "
             "--greedy-ids (stop=1) vs Python forward; ids_match is "
             "the claim, middle quality is NOT (600-step packs, "
             "PSM trained, SPM untrained-format rows flagged)",
        packs=packs,
        all_ids_match=all(r["ids_match"] for pk in packs
                          for r in pk["rows"]),
        seconds=round(time.time() - t0, 2),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps({k: receipt[k] for k in
                      ("kind", "all_ids_match", "seconds")}))
    print(f"VERDICT ide fim seam demo: all_ids_match="
          f"{receipt['all_ids_match']} packs={len(packs)} "
          f"rows={sum(len(pk['rows']) for pk in packs)}")


if __name__ == "__main__":
    main()
