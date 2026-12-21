"""Cycle 3: compile-constrained decoding + Dr-upweight fine-tune A/B.

Two bounded experiments on the cycle-2 winner (medium, exactly
1,024,000 params, checkpoints/cycle2_B_r2_plus_expanded.npz), which
scored primary held-out 2.042 bpc but compile 0/16:

1. Constrained decoding (OPTIMIZATION.md tier-3 #13, biggest compile
   lever after data): a token mask over BPE pieces simulated against
   the decoded prefix -- bracket-stack matching, no newline in a
   string, no doc tags / junk chars, no operator-after-operator or
   stray separator starts, depth cap, no doubled keywords. Arms on
   the same 8 prompts x 2 seeds, temp 0.8 (ladder_train protocol):
     A unconstrained (baseline replication)
     B mask only, fixed 80 tokens, truncate at next doc
     C mask + stop when the prompt's braces balance + scaffold
       repair (close brackets/string, default ret if a value fn
       has none, stub main if none -- tokc requires main and the
       fn prompts have none; labelled scaffold, not model skill)
   Mask v2 adds an identifier whitelist (declared names, keywords,
   types, builtins; err/ok are NOT Tok builtins), top-level-only
   fn/struct/enum, no operator/comma after if/ret, no empty ret,
   no comma outside parens. Generation uses a KV-cache stepper
   (parity vs full forward unit-tested, maxdiff ~3e-6) because
   sandbox reference BLAS is ~0.8 GFLOPS.
   Then a rejection-sampling harvest (self-distillation prep, tier-2
   #10): extra seeds under arm C, every candidate compiled with
   tokc, unique compiles written to corpus-tok-selfdistill/ for a
   future retrain. Nothing harvested is trained on in this cycle.

2. Dr-upweight fine-tune A/B: cycle 2 regressed Dr Useful held-out
   2.090 -> 2.193. From the same cycle-2 B checkpoint, fresh
   optimizer, half LR, WSD, equal steps/positions:
     control: cycle-2 pool B (syn5/dr5/exp_old1/expanded2)
     dr10:    syn5/dr10/exp_old1/expanded2
   Held-out bpc on all five splits decides; this is a fine-tune
   probe, not a from-scratch claim.

Usage:
  python3 cycle3.py --decode-only
  python3 cycle3.py --dr-steps 60
Writes cycle3_receipt.json (+ corpus-tok-selfdistill/ if harvest > 0,
weights_medium_cycle3.bin only if dr10 wins primary).
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time

import numpy as np

from bpe import BPE, sanitize
from cycle2 import CFG, SEED, TARGET, eval_arm, load_expanded
from ladder_train import COMPILE_PROMPTS, load_expansion
from model2 import backward, export2, forward
from opt_cycle import is_hidden, newton_schulz, wsd_lr
from stream_train import atomic_json
from train3 import load_synthetic
from train5 import load_dr

CKPT = "checkpoints/cycle2_B_r2_plus_expanded.npz"
TOKC = "../tok-lang/tokc.py"
JUNK = set("\x00`$@")
KEYWORDS = ("fn", "if", "else", "for", "while", "ret", "struct",
            "enum", "match", "in", "mut", "const")
OPEN = {"(": ")", "[": "]", "{": "}"}
_JUNK_PIECES = set()  # filled by _init_pieces() once BPE is loaded


def _init_pieces(bpe, vocab):
    for i in range(vocab):
        piece = bpe.decode([i])
        if any(c in JUNK for c in piece) or re.search(
                r"<(tok|tui|instruction|response|python|js|rust|c|"
                r"asm|html|css|sh|md|sql|json|yaml|text)>", piece):
            _JUNK_PIECES.add(piece)
CLOSE = {v: k for k, v in OPEN.items()}


def scan(text):
    """(stack, in_string, in_comment) for decoded Tok text."""
    stack, in_str, in_com, esc, i = [], False, False, False, 0
    while i < len(text):
        c = text[i]
        if in_com:
            if c == "\n":
                in_com = False
        elif in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"' :
            in_str = True
        elif c == "/" and text[i:i + 2] == "//":
            in_com = True
            i += 1
        elif c in OPEN:
            stack.append(c)
        elif c in CLOSE:
            if stack and stack[-1] == CLOSE[c]:
                stack.pop()
            else:
                stack.append("!" + c)  # unbalanced marker
        i += 1
    return stack, in_str, in_com


_META = {}


def _piece_meta(piece):
    meta = _META.get(piece)
    if meta is None:
        cand = piece.lstrip()
        word = ""
        for c in cand:
            if c.isalnum() or c == "_":
                word += c
            else:
                break
        meta = (cand, cand[:1], word,
                cand.startswith((":=", "==", "->", "..", "+=", "-=")))
        _META[piece] = meta
    return meta


BASE_NAMES = set(KEYWORDS) | {
    "i64", "u8", "u64", "i32", "bool", "f64", "true", "false",
    "print", "len", "alloc", "io", "main", "err", "ok",
    "sqrt", "fabs", "floor", "ceil", "exp", "log", "pow",
}
# NOTE err/ok removed below: they are not Tok builtins (model habit
# from Rust); keeping them whitelisted produced uncompilable code.
BASE_NAMES -= {"err", "ok"}


def allowed_names(prefix):
    names = set(BASE_NAMES)
    names |= set(re.findall(r"\bfn\s+([A-Za-z_]\w*)", prefix))
    names |= set(re.findall(r"\bstruct\s+([A-Za-z_]\w*)", prefix))
    names |= set(re.findall(r"\benum\s+([A-Za-z_]\w*)", prefix))
    names |= set(re.findall(r"([A-Za-z_]\w*)\s*:=", prefix))
    names |= set(re.findall(r"\bfor\s+([A-Za-z_]\w*)\s+in\b", prefix))
    # params and struct fields: name:type inside parens/braces
    names |= set(re.findall(r"[(,]\s*([A-Za-z_]\w*)\s*:", prefix))
    names |= set(re.findall(r"[{,]\s*([A-Za-z_]\w*)\s*:", prefix))
    return names


def prefix_state(prefix):
    stack, in_str, in_com = scan(prefix)
    prev = prefix.rstrip()
    word = ""
    for c in reversed(prev):
        if c.isalnum() or c == "_":
            word = c + word
        else:
            break
    return stack, in_str, in_com, prev[-1:], word, allowed_names(prefix)


def piece_ok(prefix, piece, state=None):
    """True if appending piece keeps prefix plausibly-valid Tok."""
    if piece in _JUNK_PIECES or (not _JUNK_PIECES and (
            any(c in JUNK for c in piece) or re.search(
                r"<(tok|tui|instruction|response)>", piece))):
        return False
    if state is None:
        state = prefix_state(prefix)
    stack, in_str, in_com, pc, prev_word, allowed = state
    if any(s.startswith("!") for s in stack):
        return True  # already broken (prompt); don't freeze decoding
    # simulate piece char by char
    st, s_str, s_com, esc, i = list(stack), in_str, in_com, False, 0
    while i < len(piece):
        c = piece[i]
        if s_com:
            if c == "\n":
                s_com = False
        elif s_str:
            if c == "\n":
                return False
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                s_str = False
        elif c == '"':
            s_str = True
        elif c == "/" and piece[i:i + 2] == "//":
            s_com = True
            i += 1
        elif c in OPEN:
            st.append(c)
            if len(st) > 6:
                return False
        elif c in CLOSE:
            if not st or st[-1] != CLOSE[c]:
                return False
            st.pop()
        i += 1
    if in_str or in_com:
        return True
    cand, cc, cand_word, cand_op = _piece_meta(piece)
    if not pc or not cand:
        return True
    # operator / separator cannot follow operator, opener, separator
    if pc in "+-*/%<>=!&|,:;({[" :
        if cc in "*/%<>=&|;,.":
            # closers )]} are governed by the bracket simulation above
            # (empty blocks {} must stay legal)
            return False
        if cand_op:
            return False
        if cc == "+" :
            return False
    # junk chars outside strings: char literals / escapes are rare
    # in corpus and mostly model noise
    if "'" in piece or "\\" in piece:
        return False
    # declaration keywords only at top level
    if cand_word in ("fn", "struct", "enum") and stack:
        return False
    # binary operator / comma cannot start a condition or return
    if prev_word in ("if", "while", "ret", "match", "else") and \
            (cc in "+*/%<>=&|," or cand_op):
        return False
    # empty ret: } or ; right after ret
    if prev_word == "ret" and cc in "};":
        return False
    # comma outside any paren (struct decl line exempt)
    if cc == "," and "(" not in stack:
        line = prefix.rsplit("\n", 1)[-1]
        if "struct" not in line:
            return False
    # keyword as field/method name
    if pc == "." and cand_word in KEYWORDS:
        return False
    # identifier whitelist: completed identifiers must be declared,
    # keywords, types, or builtins; partials must prefix one of
    # those or be a plausible declaration (closed later by := / : /
    # for..in, enforced when the closing piece arrives).
    if prev_word and not prev_word[0].isdigit():
        if cc and (cc.isalnum() or cc == "_"):
            combined = prev_word + cand_word
            if combined not in allowed and not any(
                    a.startswith(combined) for a in allowed):
                # could still be a declaration name being spelled
                if prev_word in allowed:
                    return False
        elif prev_word not in allowed:
            # piece closes an undeclared identifier: only declaration
            # closers may do that
            if not (cand.startswith(":=") or cand.startswith(":")
                    or cand_word == "in"):
                return False
    if prev_word and prev_word[0].isdigit() and cc.isalpha():
        return False  # 0x.., 29abc
    # identifier runs inside the piece (outside string/comment):
    # a run followed by a non-word char inside the piece is complete
    # and must be allowed or a declaration (run := / run: / for run)
    if not in_str and not in_com:
        body = re.sub(r'"[^"]*"', '""', piece)
        body = body.split("//")[0]
        local = set(allowed)
        for m in re.finditer(r"[A-Za-z_]\w*", body):
            run, end = m.group(0), m.end()
            if m.start() == 0 and prev_word:
                continue  # continuation, handled above
            if end == len(body):
                continue  # partial, may continue next piece
            after = body[end:end + 3].lstrip()
            before = body[:m.start()].rstrip()
            if after.startswith(":=") or before.endswith("fn") or \
                    before.endswith("struct") or before.endswith("for"):
                local.add(run)
                continue
            if run in local or after.startswith(":"):
                continue
            return False
    # doubled keyword: "ret ret", "if if"
    if prev_word in KEYWORDS and cand_word == prev_word:
        return False
    return True


def repair(text):
    """Scaffold repair: close string/comment/brackets, insert a
    default ret if a value-returning fn has none, append a stub
    main if the program has none (tokc requires main; prompts like
    fn add have none, so even a perfect body cannot compile).
    Labelled scaffold, not model skill."""
    stack, in_str, in_com = scan(text)
    out = text
    if in_str:
        out += '"'
    if in_com:
        out += "\n"
    closers = "".join(OPEN[o] for o in reversed(stack)
                      if not o.startswith("!"))
    m = re.search(r"fn\s+\w+\s*\([^)]*\)\s*->\s*(\w+)", out)
    if m and not re.search(r"\bret\b", out[m.end():]):
        default = {"bool": "false", "f64": "0.0"}.get(m.group(1), "0")
        out += f"\n  ret {default}\n"
    out += closers + "\n"
    if not re.search(r"\bfn\s+main\b", out):
        out += 'fn main() !io { print(0); print("\\n") }\n'
    return out


def generate(p, cfg, bpe, prompt, n=80, temp=0.8, seed=1,
             constrained=False, stop_balanced=False):
    """generate2 sampling (topk40/topp.95/rep1.15) + optional mask."""
    rng = np.random.default_rng(seed)
    ids = bpe.encode(prompt)
    pieces = [bpe.decode([i]) for i in range(cfg["vocab"])]
    body0 = prompt[len("<tok>\n"):] if prompt.startswith("<tok>\n") else prompt
    out, masked_fallbacks = [], 0
    for _ in range(n):
        ctx = np.array([ids[-cfg["ctx"]:]])
        logits = forward(p, cfg, ctx)[0][0, -1].copy()
        for t in set(ids[-64:]):
            logits[t] = logits[t] / 1.15 if logits[t] > 0 else logits[t] * 1.15
        if constrained:
            prefix = body0 + bpe.decode(out)
            state = prefix_state(prefix)
            ok = np.array([piece_ok(prefix, pieces[i], state)
                           for i in range(cfg["vocab"])])
            if ok.any():
                logits = np.where(ok, logits, -1e30)
            else:
                masked_fallbacks += 1
        z = logits / max(temp, 1e-6)
        order_ = np.argsort(-z)
        z[order_[40:]] = -1e30
        z = z - z.max()
        e = np.exp(z)
        pr = e / e.sum()
        sp = np.sort(pr)[::-1]
        cum = np.cumsum(sp)
        keep = set(np.argsort(-pr)[:max(1, int((cum < 0.95).sum()) + 1)].tolist())
        pr = np.array([pr[i] if i in keep else 0.0 for i in range(len(pr))])
        pr /= pr.sum()
        nxt = int(rng.choice(len(pr), p=pr))
        ids.append(nxt)
        out.append(nxt)
        if stop_balanced:
            stack, in_str, _ = scan(body0 + bpe.decode(out))
            if not stack and not in_str and "}" in bpe.decode(out):
                break
    return prompt + bpe.decode(out), masked_fallbacks


def compile_prog(prog):
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "cand.tok")
        open(path, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, TOKC, path, "--target",
                                "x86_64", "-o", os.path.join(td, "o.s")],
                               capture_output=True, text=True, timeout=60)
            return r.returncode == 0, (r.stderr or r.stdout)[-300:]
        except subprocess.TimeoutExpired:
            return False, "tokc timeout"



def kv_step(p, cfg, tok, pos, cache):
    """One-token forward with KV cache (flags=0 arch: learned pos,
    untied head, ReLU, LayerNorm). tok: (B,) ids at position pos.
    cache: list per layer of [K, V] (B,H,T,hd) or None. Returns
    (logits (B,V), cache). Parity vs model2.forward is unit-tested;
    this exists because sandbox reference BLAS makes full-forward
    generation ~1.4s/token-batch."""
    assert not (cfg["rope"] or cfg["tied"] or cfg["rms"]
                or cfg["act"] != "relu")
    from model2 import norm_fwd
    B, d, H = len(tok), cfg["d"], cfg["heads"]
    hd = d // H
    x = p["tok_emb"][tok] + p["pos_emb"][pos]
    for i in range(cfg["layers"]):
        q = f"l{i}."
        h, _ = norm_fwd(x, p[q + "ln1_g"], p[q + "ln1_b"], 0)
        qkv = h @ p[q + "wqkv"] + p[q + "bqkv"]
        Q, K, Vv = [a.reshape(B, H, 1, hd)
                    for a in np.split(qkv, 3, axis=-1)]
        if cache[i] is None:
            cache[i] = [K, Vv]
        else:
            cache[i][0] = np.concatenate([cache[i][0], K], axis=2)
            cache[i][1] = np.concatenate([cache[i][1], Vv], axis=2)
        att = (Q @ cache[i][0].transpose(0, 1, 3, 2)) / np.sqrt(hd)
        att = att - att.max(-1, keepdims=True)
        e = np.exp(att)
        pr = e / e.sum(-1, keepdims=True)
        ao = (pr @ cache[i][1]).transpose(0, 2, 1, 3).reshape(B, d)
        x = x + ao @ p[q + "wo"] + p[q + "bo"]
        h2, _ = norm_fwd(x, p[q + "ln2_g"], p[q + "ln2_b"], 0)
        act = np.maximum(h2 @ p[q + "w1"] + p[q + "b1"], 0)
        x = x + act @ p[q + "w2"] + p[q + "b2"]
    xf, _ = norm_fwd(x, p["lnf_g"], p["lnf_b"], 0)
    return xf @ p["head"] + p["head_b"], cache


def generate_batch(p, cfg, bpe, jobs, arm, n=80, temp=0.8):
    """Batched arm generation: jobs = [(prompt, seed)]; float32 params.

    Same sampling as generate2 (temp/topk40/topp.95/rep1.15); batching
    is purely a speed change (16 rows share each forward)."""
    if len({prompt for prompt, _ in jobs}) > 1:
        # group by prompt so rows share exact length/positions (no pad)
        out = [None] * len(jobs)
        groups = {}
        for i, (prompt, seed) in enumerate(jobs):
            groups.setdefault(prompt, []).append((i, seed))
        for prompt, members in groups.items():
            sub = generate_batch(p, cfg, bpe,
                                 [(prompt, seed) for _, seed in members],
                                 arm, n, temp)
            for (i, _), r in zip(members, sub):
                out[i] = r
        return out
    _init_pieces(bpe, cfg["vocab"])
    pieces = [bpe.decode([i]) for i in range(cfg["vocab"])]
    rows = []
    for prompt, seed in jobs:
        rows.append(dict(prompt=prompt, seed=seed,
                         ids=bpe.encode(prompt), out=[],
                         rng=np.random.default_rng(seed), done=False,
                         fallbacks=0,
                         body0=prompt[len("<tok>\n"):]))
    cache = [None] * cfg["layers"]
    logits = None
    for pos in range(len(rows[0]["ids"])):  # prefill prompt
        logits, cache = kv_step(
            p, cfg, np.array([r["ids"][pos] for r in rows]), pos, cache)
    pos = len(rows[0]["ids"])
    for _ in range(n):
        if all(r["done"] for r in rows):
            break
        step_logits = logits.astype(np.float64)
        nxts = []
        for i, r in enumerate(rows):
            if r["done"]:
                nxts.append(r["ids"][-1])
                continue
            lg = step_logits[i].copy()
            for t in set(r["ids"][-64:]):
                lg[t] = lg[t] / 1.15 if lg[t] > 0 else lg[t] * 1.15
            if arm in "BC":
                prefix = r["body0"] + bpe.decode(r["out"])
                state = prefix_state(prefix)
                ok = np.array([piece_ok(prefix, pieces[j], state)
                               for j in range(cfg["vocab"])])
                if ok.any():
                    lg = np.where(ok, lg, -1e30)
                else:
                    r["fallbacks"] += 1
            z = lg / max(temp, 1e-6)
            order_ = np.argsort(-z)
            z[order_[40:]] = -1e30
            z = z - z.max()
            e = np.exp(z)
            pr = e / e.sum()
            sp = np.sort(pr)[::-1]
            cum = np.cumsum(sp)
            keep = set(np.argsort(-pr)[:max(
                1, int((cum < 0.95).sum()) + 1)].tolist())
            pr = np.array([pr[j] if j in keep else 0.0
                           for j in range(len(pr))])
            pr /= pr.sum()
            nxt = int(np.searchsorted(np.cumsum(pr), r["rng"].random()))
            nxt = min(nxt, cfg["vocab"] - 1)
            nxts.append(nxt)
            r["ids"].append(nxt)
            r["out"].append(nxt)
            if arm == "C":
                text = bpe.decode(r["out"])
                stack, in_str, _ = scan(r["body0"] + text)
                if not stack and not in_str and "}" in text:
                    r["done"] = True
        for i, r in enumerate(rows):
            if r["done"] and len(r["ids"]) < pos + 1:
                r["ids"].append(r["ids"][-1])
        logits, cache = kv_step(p, cfg, np.array(nxts), pos, cache)
        pos += 1
    results = []
    for r in rows:
        prog = r["body0"] + bpe.decode(r["out"])
        prog = prog.split("\x00")[0].split("<tok>")[0] \
                   .split("<instruction>")[0]
        if arm == "C":
            prog = repair(prog)
        ok, err = compile_prog(prog)
        results.append(dict(prompt=r["prompt"], seed=r["seed"],
                            compiled=ok, program=prog,
                            err_tail="" if ok else err,
                            masked_fallbacks=r["fallbacks"]))
    return results


def decode_eval(p, cfg, bpe, harvest_per_prompt=8):
    arms = {}
    jobs = [(prompt, 100 + pi * 10 + s)
            for pi, prompt in enumerate(COMPILE_PROMPTS) for s in range(2)]
    for arm in "ABC":
        t0 = time.time()
        results = generate_batch(p, cfg, bpe, jobs, arm)
        arms[arm] = dict(
            compile_rate=sum(r["compiled"] for r in results) / len(results),
            compiled=sum(r["compiled"] for r in results), n=len(results),
            seconds=round(time.time() - t0, 1),
            masked_fallbacks=sum(r["masked_fallbacks"] for r in results),
            samples=[{k: r[k] for k in ("prompt", "seed", "compiled",
                                         "program")} for r in results[:4]],
            all_programs=[r["program"] for r in results])
        print(f"arm {arm} compile {arms[arm]['compiled']}/{len(results)} "
              f"{arms[arm]['seconds']}s", flush=True)
    harvest, tried, t0, seen = [], 0, time.time(), set()
    hjobs = [(prompt, 1000 + pi * 100 + s)
             for pi, prompt in enumerate(COMPILE_PROMPTS)
             for s in range(harvest_per_prompt)]
    for i in range(0, len(hjobs), 16):
        for r in generate_batch(p, cfg, bpe, hjobs[i:i + 16], "C"):
            tried += 1
            key = re.sub(r"\s+", " ", r["program"]).strip()
            if r["compiled"] and key not in seen:
                seen.add(key)
                harvest.append(r)
    print(f"harvest {len(harvest)} unique compiles / {tried} tried "
          f"{time.time()-t0:.0f}s", flush=True)
    if harvest:
        os.makedirs("corpus-tok-selfdistill", exist_ok=True)
        with open("corpus-tok-selfdistill/corpus_tok_selfdistill.txt",
                  "w") as f:
            for r in harvest:
                f.write("<tok>\n// selfdistill cycle3 seed "
                        f"{r['seed']} prompt {r['prompt']!r}\n"
                        + r["program"].strip() + "\n\n")
        with open("corpus-tok-selfdistill/README.md", "w") as f:
            f.write("# corpus-tok-selfdistill\n\nRejection-sampled "
                    "programs from the cycle-2 medium checkpoint under "
                    "constrained decoding + bracket repair (cycle3.py), "
                    "each compile-verified with tokc x86_64. "
                    "Self-distillation prep only: NOT trained on yet. "
                    "Dedup against existing corpora before any retrain "
                    "(prompt skeletons overlap training templates).\n")
    return arms, dict(tried=tried, unique_compiles=len(harvest),
                      seconds=round(time.time() - t0, 1),
                      programs=[r["program"] for r in harvest])


def load_ckpt():
    z = np.load(CKPT)
    p = {k[2:]: z[k].astype(np.float32) for k in z.files
         if k.startswith("p:")}
    assert sum(x.size for x in p.values()) == TARGET
    return p


def dr_pools(bpe):
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    from train4 import load_gemini
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, _ = load_expanded()
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = dict(syn=enc(syn_tok + syn_inst), dr=enc(dr_tok + dr_inst),
                 exp_old=enc(exp_train), expanded=enc(expanded_train))
    control = np.concatenate([parts["syn"]] * 5 + [parts["dr"]] * 5 +
                             [parts["exp_old"]] +
                             [parts["expanded"]] * 2)
    dr10 = np.concatenate([parts["syn"]] * 5 + [parts["dr"]] * 10 +
                          [parts["exp_old"]] + [parts["expanded"]] * 2)
    held = {}
    for label, text in (("tok_synthetic", syn_held),
                        ("dr_useful", dr_held), ("gemini", gem_held),
                        ("expansion", exp_held),
                        ("expanded", expanded_held)):
        held[label] = (enc(text), len(sanitize(text)))
    return control, dr10, held


def finetune(pool, steps, batch=8, seq=128, lr_base=1e-3, muon_lr=0.01):
    """Cycle-2 winner recipe at half LR, fresh optimizer, from CKPT."""
    p = load_ckpt()
    rng_data = np.random.default_rng(SEED)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        starts = (rng_data.random(batch) * (len(pool) - seq - 1)).astype(int)
        idx = np.stack([pool[s:s + seq] for s in starts])
        tgt = np.stack([pool[s + 1:s + seq + 1] for s in starts])
        loss, cache = forward(p, CFG, idx, tgt)
        g = backward(p, CFG, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = wsd_lr(step, steps, lr_base)
        mlr = muon_lr * (lr / lr_base)
        for k in p:
            if is_hidden(k):
                m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                upd = newton_schulz(g[k] + 0.95 * m[k])
                scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                p[k] -= mlr * scale * upd
                p[k] -= (mlr * 0.1 * p[k]).astype(np.float32)
            else:
                gg = g[k].astype(np.float32)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.95 * v[k] + 0.05 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.95 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                if p[k].ndim == 2:
                    p[k] -= (lr * 0.1 * p[k]).astype(np.float32)
        losses.append(float(loss))
        if step % 10 == 0 or step == steps:
            print(f"  step {step}/{steps} loss "
                  f"{np.mean(losses[-10:]):.3f} {time.time()-t0:.0f}s",
                  flush=True)
    return p, losses, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-only", action="store_true")
    ap.add_argument("--dr-steps", type=int, default=60)
    ap.add_argument("--harvest-per-prompt", type=int, default=8)
    args = ap.parse_args()
    t_start = time.time()
    bpe = BPE.load("bpe512.json")
    arms, harvest = decode_eval(load_ckpt(), CFG, bpe, args.harvest_per_prompt)
    receipt = dict(
        cycle=3, base_checkpoint=CKPT, params=TARGET, cfg=CFG,
        decode=dict(protocol="8 prompts x 2 seeds, temp 0.8, 80 tokens, "
                    "tokc x86_64; A unconstrained, B mask, "
                    "C mask+stop-balanced+bracket repair",
                    arms=arms, harvest=harvest),
        command="python3 cycle3.py" + (" --decode-only" if args.decode_only
                                       else f" --dr-steps {args.dr_steps}"))
    if not args.decode_only:
        control_pool, dr10_pool, held = dr_pools(bpe)
        base_ev = eval_arm(load_ckpt(), held)
        print("base held", base_ev, flush=True)
        dr = dict(base_held_bpc=base_ev, steps=args.dr_steps, batch=8,
                  seq=128, lr_base=1e-3, muon_lr=0.01,
                  note="fine-tune probe from cycle2 B, fresh optimizer, "
                       "half LR; not from scratch")
        trained = {}
        for label, pool in (("control", control_pool), ("dr10", dr10_pool)):
            print(f"finetune {label} pool {len(pool)}", flush=True)
            p, losses, secs = finetune(pool, args.dr_steps)
            trained[label] = p
            ev = eval_arm(p, held)
            dr[label] = dict(pool_tokens=int(len(pool)),
                             loss_first10=round(float(np.mean(losses[:10])), 4),
                             loss_last10=round(float(np.mean(losses[-10:])), 4),
                             train_seconds=round(secs, 1), held_bpc=ev)
            print(label, ev, flush=True)
        c, d = dr["control"]["held_bpc"], dr["dr10"]["held_bpc"]
        dr["delta_primary_dr10_minus_control"] = round(
            d["primary"] - c["primary"], 4)
        dr["delta_dr_useful"] = round(d["dr_useful"] - c["dr_useful"], 4)
        dr["verdict"] = ("KEEP dr upweight" if d["primary"] < c["primary"]
                         else "REVERT dr upweight")
        # export only if it also beats the base checkpoint: cycle 3
        # dr10 beat control but not base, and must not ship as winner
        if d["primary"] < c["primary"] and \
                d["primary"] < base_ev["primary"]:
            export2({k: x.astype(np.float64)
                     for k, x in trained["dr10"].items()}, CFG, bpe,
                    "weights_medium_cycle3.bin")
            dr["weights"] = "weights_medium_cycle3.bin"
            dr["weights_sha256"] = hashlib.sha256(
                open(dr["weights"], "rb").read()).hexdigest()
        receipt["dr_upweight"] = dr
        print("DR VERDICT", dr["verdict"], dr["delta_primary_dr10_minus_control"])
    receipt["total_seconds"] = round(time.time() - t_start, 1)
    receipt["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_json("cycle3_receipt.json", receipt)
    print(f"decode A {arms['A']['compiled']}/16 B {arms['B']['compiled']}/16 "
          f"C {arms['C']['compiled']}/16 harvest "
          f"{harvest['unique_compiles']}/{harvest['tried']} "
          f"total {receipt['total_seconds']}s")


if __name__ == "__main__":
    main()
