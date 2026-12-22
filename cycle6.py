"""Cycle 6: Tok-aware BPE tokenizer + fill-in-the-middle (FIM).

Erin 2026-12-22 tapped "Train cycle 6 tokenizer + fill-in-middle"
(the cycle-6 queue items 2 + 4 in OPTIMIZATION.md, bundled into one
retrain as the prep recommended; attribution is therefore vs the
cycle-5 checkpoint, not a single-variable delta).

Changes vs cycle 5, all documented as one bundle:
1. Tokenizer: BPE retrained on cycle-5 *training* text only
   (held-outs excluded), header-stripped (see 4), vocab 768 merges
   + 3 FIM special tokens (<fim_pre>/<fim_suf>/<fim_mid>) = 771.
   The prep candidate was bpe_tok771 (2.058 chars/token unstripped,
   2.010 stripped); 768+3 keeps the exact-1M config below unchanged
   while reserving the FIM specials inside the same vocab budget.
2. Architecture: tied embeddings + RoPE reallocation, vocab771
   L2 d224 heads7 mlp496 ctx256, act=relu rms=0 (same activation/
   norm as cycle 5 so the bundle stays tokenizer+FIM+tying/RoPE),
   exactly 1,024,000 params asserted. Cycle 5 was vocab512 d204
   heads6 mlp520 untied + learned positions (25.6% of params in
   emb/head/pos); cycle 6 spends those on width (d204->224).
3. FIM training: half of every batch is PSM fill-in-the-middle
   (<fim_pre> prefix <fim_suf> suffix <fim_mid> middle \\x00),
   half is ordinary left-to-right windows. Source spans are
   125 tokens drawn from the same weighted pool (resampled to
   avoid crossing a \\x00 doc boundary), middle 12-43 tokens,
   prefix/suffix >= 20 tokens each. Loss on all positions
   (standard FIM), seq 128, batch 8, 600 steps = 614,400 token
   positions, identical to cycle 5. Same seed 20261219, same
   Muon+AdamW(beta2=0.95, WD=0.1)+WSD recipe, from scratch.
4. Header stripping: `// author/path.tok` lines and `</tok>`
   closers removed from the *training* pool (11% of train chars,
   never occur in IDE code; prep item 2). This is a bundled
   confound, knowingly sacrificed attribution. Held-out bpc is
   reported BOTH ways for honesty: on the identical original
   held-out text (comparable to cycle 2/4/5 receipts; cycle 6 is
   penalised there because it never trained on headers) and on
   header-stripped held-out text (the IDE-relevant surface; cycle 5
   checkpoint re-scored on stripped text for the apples-to-apples
   comparison). Bits-per-character throughout, so the tokenizer
   change is comparable, not per-token.

Corpus wiring identical to cycle 5 (Claude/Gemini-new/Kimi/
DeepSeek/ChatGPT + synthetic/Dr/expansion/expanded, same weights
syn5/dr8/exp_old1/expanded2/claude4/gemini4/kimi4/deepseek2/
chatgpt2, same every-10th held-outs, same dedup via load_authors).

Eval: held bpc (original + stripped), FIM held-out (teacher-forced
middle NLL/argmax-accuracy with suffix vs left-to-right-only, for
cycle 6 and cycle 5; greedy completion exact-match + edit
similarity on a deterministic subset), compile unconstrained
(same 8 prompts x 2 seeds protocol; constrained arm C is NOT run:
the cycle-3 mask hardcodes vocab512/cycle-2 CFG and porting it is
grammar-mask-v3 work, queued separately), current-file cache-LM
sweep on the new checkpoint (cycle-6 prep item 1, inference-only).

Verdict rule (fixed before training): KEEP cycle 6 as the IDE
autocomplete candidate iff stripped mean_all10 bpc beats cycle 5
stripped AND FIM middle NLL beats cycle-6 left-to-right middle
NLL (suffix actually helps). Otherwise REVERT to cycle 5 as the
breadth candidate. Ship/push decision remains Erin's; nothing
pushed, weights gitignored, checkout reconcile with pushed
1e9e637 still owed before any push.

Usage:
  python3 cycle6.py --steps 600 --batch 8 --seq 128 [--resume]
Writes cycle6_receipt.json + weights_medium_cycle6.bin (gitignored)
+ checkpoints/cycle6_tok_bpe_fim.npz (gitignored) +
bpe_tok768_stripped.json + bpe_tok771_fim.json (tokenizer).
Progress pickle checkpoints/cycle6_progress.pkl every 50 steps so
a runtime restart can --resume instead of losing the run.
"""
import argparse, collections, difflib, hashlib, json, os, pickle, re
import time

import numpy as np

from bpe import BASE, BPE, sanitize, train_bpe
from cycle2 import CFG as CFG5, SEED, TARGET, load_expanded
from cycle5 import AUTHORS, EXCLUDED, WEIGHTS, load_authors, load_ckpt
from ladder_train import compile_rate, load_expansion
from model2 import backward, export2, forward, init_params
from opt_cycle import is_hidden, newton_schulz, wsd_lr
from fasttrain import (BatchPrefetcher, lr_scale_for_batch,
                       thread_env_guidance, validate_batch)
from stream_train import atomic_json
from train3 import eval_bpc_tokens, load_synthetic
from train4 import load_gemini
from train5 import load_dr

CFG = dict(vocab=771, d=224, layers=2, heads=7, ctx=256, mlp=496,
           rope=1, tied=1, act="relu", rms=0)
LR_BASE, MUON_LR, WD = 2e-3, 0.02, 0.1
FIM_SPECIALS = ["<fim_pre>", "<fim_suf>", "<fim_mid>"]
BPE_VOCAB = 768                       # + 3 specials = 771 = CFG vocab
PRE, SUF, MID = BPE_VOCAB, BPE_VOCAB + 1, BPE_VOCAB + 2
DOC_SEP = BASE.index("\x00")          # 96, end-of-middle marker
FIM_SPAN = 125                        # + 3 specials + doc-sep = 129
PROGRESS = "checkpoints/cycle6_progress.pkl"

strip_headers = lambda t: re.sub(
    r"(?m)^</tok>\n", "", re.sub(r"(?m)^// [^\n]*\.tok\n", "", t))


class FimBPE(BPE):
    """BPE (768) + 3 FIM specials appended at ids 768..770.

    encode() is plain-text only (specials are inserted as ids by
    the FIM code, never parsed from text); decode() renders the
    specials as their literal strings so generated output that
    emits one is visible (and fails compilation, as it should).
    """

    def __init__(self, merges):
        super().__init__(merges)
        assert len(self.tokens) == BPE_VOCAB, len(self.tokens)
        self.tokens = self.tokens + FIM_SPECIALS

    @property
    def vocab(self):
        return len(self.tokens)

    def save_fim(self, path):
        json.dump(dict(merges=self.merges, specials=FIM_SPECIALS),
                  open(path, "w"))


def load_texts():
    """Cycle-5 wiring, raw texts (train stripped, held both ways)."""
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    gem_train, gem_held = load_gemini()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, expanded_counts = load_expanded()
    authors, author_counts = load_authors()
    train_texts = dict(
        syn=syn_tok + syn_inst, dr=dr_tok + dr_inst,
        exp_old=exp_train, gem_old=gem_train,
        expanded=expanded_train,
        **{label: authors[label][0] for label, _, _ in AUTHORS})
    held_texts = dict(
        tok_synthetic=syn_held, dr_useful=dr_held,
        gemini_old=gem_held, expansion=exp_held,
        expanded=expanded_held,
        **{label: authors[label][1] for label, _, _ in AUTHORS})
    return train_texts, held_texts, expanded_counts, author_counts


def build_tokenizer(train_texts):
    """BPE on stripped cycle-5 train text (prep recipe, vocab 768)."""
    # same concatenation order as cycle6_prep.train_and_held_text
    text = strip_headers(
        train_texts["syn"] + train_texts["dr"] + train_texts["exp_old"]
        + train_texts["expanded"]
        + "".join(train_texts[label] for label, _, _ in AUTHORS))
    base = train_bpe(text, BPE_VOCAB)
    base.save("bpe_tok768_stripped.json")
    bpe = FimBPE(base.merges)
    bpe.save_fim("bpe_tok771_fim.json")
    return bpe


def pools_and_held(bpe, train_texts, held_texts, steps, batch, seq):
    enc = lambda t: np.array(bpe.encode(t), dtype=np.int64)
    parts = {k: enc(strip_headers(v)) for k, v in train_texts.items()}
    pool = np.concatenate([parts[k] for k in WEIGHTS
                           for _ in range(WEIGHTS[k])])
    held_orig = {label: (enc(text), len(sanitize(text)))
                 for label, text in held_texts.items()}
    held_strip = {label: (enc(strip_headers(text)),
                          len(sanitize(strip_headers(text))))
                  for label, text in held_texts.items()}
    positions = steps * batch * seq
    shares = {k: round(WEIGHTS[k] * len(parts[k]) / len(pool), 4)
              for k in WEIGHTS}
    epochs = {k: round(positions * shares[k] / len(parts[k]), 2)
              for k in WEIGHTS}
    counts = dict(
        unique_tokens={k: int(len(v)) for k, v in parts.items()},
        unique_train_tokens=int(sum(len(parts[k]) for k in WEIGHTS)),
        pool_tokens=int(len(pool)),
        pool_hash=hashlib.sha256(pool.tobytes()).hexdigest()[:16],
        weights=WEIGHTS, shares=shares,
        est_epochs_at_positions=epochs,
        held_tokens_orig={k: int(len(v[0]))
                          for k, v in held_orig.items()},
        held_tokens_stripped={k: int(len(v[0]))
                              for k, v in held_strip.items()},
        held_chars_orig={k: int(v[1]) for k, v in held_orig.items()},
        held_chars_stripped={k: int(v[1])
                             for k, v in held_strip.items()})
    print(json.dumps(counts, indent=1), flush=True)
    return pool, held_orig, held_strip, counts


def fim_sequence(span, rng):
    """PSM transform of a 125-token span -> 129 ids (input+target)."""
    assert len(span) == FIM_SPAN
    mid_len = int(rng.integers(12, 44))
    pre_len = int(rng.integers(20, FIM_SPAN - mid_len - 20 + 1))
    prefix = span[:pre_len]
    middle = span[pre_len:pre_len + mid_len]
    suffix = span[pre_len + mid_len:]
    return np.concatenate([[PRE], prefix, [SUF], suffix, [MID],
                           middle, [DOC_SEP]]).astype(np.int64)


def make_batch(pool, rng, batch, seq):
    """Half L2R windows, half FIM rows; returns idx, tgt (seq each)."""
    assert seq == FIM_SPAN + 3  # 128: span + 3 specials, doc-sep target
    rows = []
    for i in range(batch):
        if i < batch // 2:
            s = int(rng.random() * (len(pool) - seq - 1))
            rows.append(pool[s:s + seq + 1])
        else:
            for _try in range(20):
                s = int(rng.random() * (len(pool) - FIM_SPAN - 1))
                span = pool[s:s + FIM_SPAN]
                if not (span == DOC_SEP).any():
                    break
            rows.append(fim_sequence(span, rng))
    rows = np.stack(rows)
    return rows[:, :-1], rows[:, 1:]


def train_arm(pool, steps, batch, seq, resume=False,
              lr_scale_mode="sqrt", log_every=25, ckpt_every=50,
              prefetch=2):
    """Cycle-2/5 winner recipe, CFG6, FIM batch mix, progress saves."""
    validate_batch(batch, seq)
    lr_scale = lr_scale_for_batch(batch, mode=lr_scale_mode)
    print(f"batch {batch} seq {seq} lr_scale {lr_scale:.3f} "
          f"({lr_scale_mode}) log_every {log_every} "
          f"ckpt_every {ckpt_every} prefetch {prefetch}", flush=True)
    print("threads:", thread_env_guidance(), flush=True)
    rng_init = np.random.default_rng(SEED)
    p = {k: x.astype(np.float32)
         for k, x in init_params(CFG, rng_init).items()}
    params = sum(x.size for x in p.values())
    assert params == TARGET, (params, TARGET)
    rng_data = np.random.default_rng(SEED)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    losses, start_step = [], 0
    if resume and os.path.exists(PROGRESS):
        saved = pickle.load(open(PROGRESS, "rb"))
        p, m, v = saved["p"], saved["m"], saved["v"]
        losses, start_step = saved["losses"], saved["step"]
        rng_data.bit_generator.state = saved["rng_state"]
        print(f"resumed at step {start_step}", flush=True)
    t0 = time.time()
    prefetcher = BatchPrefetcher(
        lambda: make_batch(pool, rng_data, batch, seq), depth=prefetch)
    for step in range(start_step + 1, steps + 1):
        idx, tgt = prefetcher.next()
        loss, cache = forward(p, CFG, idx, tgt)
        g = backward(p, CFG, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = wsd_lr(step, steps, LR_BASE * lr_scale)
        mlr = MUON_LR * lr_scale * (lr / (LR_BASE * lr_scale))
        for k in p:
            if is_hidden(k):
                m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                upd = newton_schulz(g[k] + 0.95 * m[k])
                scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                p[k] -= mlr * scale * upd
                p[k] -= (mlr * WD * p[k]).astype(np.float32)
            else:
                gg = g[k].astype(np.float32)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.95 * v[k] + 0.05 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.95 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                if p[k].ndim == 2:
                    p[k] -= (lr * WD * p[k]).astype(np.float32)
        losses.append(float(loss))
        if step % log_every == 0 or step == steps:
            print(f"arm cycle6 step {step}/{steps} "
                  f"loss {np.mean(losses[-log_every:]):.3f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % ckpt_every == 0 or step == steps:
            os.makedirs("checkpoints", exist_ok=True)
            with open(PROGRESS + ".tmp", "wb") as f:
                pickle.dump(dict(p=p, m=m, v=v, losses=losses, step=step,
                                 rng_state=rng_data.bit_generator.state), f)
            os.replace(PROGRESS + ".tmp", PROGRESS)
    prefetcher.close()
    return p, losses, time.time() - t0


def eval_all(p, cfg, held):
    p64 = {k: x.astype(np.float64) for k, x in p.items()}
    out = {}
    for name, (toks, chars) in held.items():
        bpc, _ = eval_bpc_tokens(p64, cfg, toks, chars)
        out[name] = round(float(bpc), 4)
    out["primary"] = round((out["tok_synthetic"] + out["dr_useful"]) / 2, 4)
    out["author_mean"] = round(float(np.mean(
        [out[label] for label, _, _ in AUTHORS])), 4)
    out["mean_all10"] = round(float(np.mean([out[k] for k in held])), 4)
    return out


def greedy(p32, cfg, prompt_ids, max_new, stop_ids):
    ids = list(prompt_ids)
    out = []
    for _ in range(max_new):
        ctx = np.array([ids[-cfg["ctx"]:]], dtype=np.int64)
        logits = forward(p32, cfg, ctx)[0][0, -1]
        nxt = int(np.argmax(logits))
        if nxt in stop_ids:
            break
        ids.append(nxt)
        out.append(nxt)
    return out


def fim_eval(p6, bpe6, held_texts):
    """Held-out author blocks: middle completion with vs without suffix."""
    p6_32 = {k: x.astype(np.float32) for k, x in p6.items()}
    p5 = load_ckpt("checkpoints/cycle5_all_corpora.npz")
    p5_32 = {k: x.astype(np.float32) for k, x in p5.items()}
    bpe5 = BPE.load("bpe512.json")
    blocks = []
    for label, _, _ in AUTHORS:
        blocks += [strip_headers(b) for b in
                   held_texts[label].split("\x00") if b.strip()]
    # teacher-forced middle NLL/accuracy, all eligible blocks
    stats = {k: [0.0, 0, 0] for k in
             ("cycle6_fim", "cycle6_l2r", "cycle5_l2r")}
    greedy_rows, eligible = [], 0
    for text in blocks:
        ids6 = bpe6.encode(text)
        if len(ids6) < 60:
            continue
        eligible += 1
        pre_len = min(50, int(len(ids6) * 0.45))
        mid_len = min(24, max(8, int(len(ids6) * 0.2)))
        prefix, middle = ids6[:pre_len], ids6[pre_len:pre_len + mid_len]
        suffix = ids6[pre_len + mid_len:pre_len + mid_len + 40]  # cap: FIM seq <=118, inside trained seq128
        mid_text = bpe6.decode(middle)
        # cycle6 FIM: PRE prefix SUF suffix MID middle DOC_SEP
        seq = [PRE] + prefix + [SUF] + suffix + [MID] + middle + [DOC_SEP]
        logits = forward(p6_32, CFG, np.array([seq]))[0][0]
        start = 1 + len(prefix) + 1 + len(suffix) + 1  # first middle pos
        for j, tok in enumerate(middle):
            lg = logits[start + j - 1].astype(np.float64)
            lg = lg - lg.max()
            prob = np.exp(lg) / np.exp(lg).sum()
            s = stats["cycle6_fim"]
            s[0] += -np.log(max(prob[tok], 1e-12)); s[1] += 1
            s[2] += int(np.argmax(lg) == tok)
        # cycle6 L2R: prefix + middle only
        seq = prefix + middle
        logits = forward(p6_32, CFG, np.array([seq]))[0][0]
        for j, tok in enumerate(middle):
            lg = logits[len(prefix) + j - 1].astype(np.float64)
            lg = lg - lg.max()
            prob = np.exp(lg) / np.exp(lg).sum()
            s = stats["cycle6_l2r"]
            s[0] += -np.log(max(prob[tok], 1e-12)); s[1] += 1
            s[2] += int(np.argmax(lg) == tok)
        # cycle5 L2R on the same text split (its own tokenizer):
        # prefix text = decode(prefix), middle text as above
        pre_text = bpe6.decode(prefix)
        ids5_pre, ids5_mid = bpe5.encode(pre_text), bpe5.encode(mid_text)
        if ids5_pre and ids5_mid:
            seq = (ids5_pre + ids5_mid)[-CFG5["ctx"]:]
            off = len(seq) - len(ids5_mid)
            logits = forward(p5_32, CFG5, np.array([seq]))[0][0]
            for j, tok in enumerate(ids5_mid):
                if off + j - 1 < 0:
                    continue
                lg = logits[off + j - 1].astype(np.float64)
                lg = lg - lg.max()
                prob = np.exp(lg) / np.exp(lg).sum()
                s = stats["cycle5_l2r"]
                s[0] += -np.log(max(prob[tok], 1e-12)); s[1] += 1
                s[2] += int(np.argmax(lg) == tok)
        # greedy completion, deterministic subset
        if len(greedy_rows) < 48:
            prompt = [PRE] + prefix + [SUF] + suffix + [MID]
            gen6 = greedy(p6_32, CFG, prompt, mid_len + 8,
                          {DOC_SEP, PRE, SUF, MID})
            text6 = bpe6.decode(gen6)
            gen5 = greedy(p5_32, CFG5, ids5_pre,
                          int(len(mid_text) / 1.5) + 8, {DOC_SEP})
            text5 = bpe5.decode(gen5)
            greedy_rows.append(dict(
                middle=mid_text[:120],
                cycle6_fim=dict(
                    text=text6[:120], exact=text6 == mid_text,
                    edit_sim=round(difflib.SequenceMatcher(
                        None, text6, mid_text).ratio(), 4)),
                cycle5_l2r=dict(
                    text=text5[:120], exact=text5 == mid_text,
                    edit_sim=round(difflib.SequenceMatcher(
                        None, text5, mid_text).ratio(), 4))))
    out = dict(eligible_blocks=eligible, teacher_forced={})
    for k, (nll, n, correct) in stats.items():
        out["teacher_forced"][k] = dict(
            middle_nll_per_token=round(nll / n, 4), n_tokens=n,
            argmax_accuracy=round(correct / n, 4))
    for k in ("cycle6_fim", "cycle5_l2r"):
        out[f"greedy_{k}"] = dict(
            n=len(greedy_rows),
            exact=sum(r[k]["exact"] for r in greedy_rows),
            mean_edit_sim=round(float(np.mean(
                [r[k]["edit_sim"] for r in greedy_rows])), 4))
    out["greedy_samples"] = greedy_rows[:4]
    print("fim_eval", json.dumps(
        {k: v for k, v in out.items() if k != "greedy_samples"}),
        flush=True)
    return out


def cache_eval(p6, bpe6, held_texts):
    """Current-file cache-LM sweep on cycle-6 checkpoint (prep item 1)."""
    p32 = {k: x.astype(np.float32) for k, x in p6.items()}
    blocks = []
    for label, _, _ in AUTHORS:
        blocks += [strip_headers(b) for b in
                   held_texts[label].split("\x00") if b.strip()]
    lams = [0.0, 0.05, 0.1, 0.2, 0.3]
    tot = {lam: [0.0, 0] for lam in lams}
    suffix_chars = 0
    for text in blocks:
        ids = bpe6.encode(text)[-CFG["ctx"]:]
        if len(ids) < 40:
            continue
        split = len(ids) // 2
        prefix, suffix = ids[:split], ids[split:]
        logits = forward(p32, CFG, np.array([ids]))[0][0]
        uni = collections.Counter(prefix)
        bi = collections.defaultdict(collections.Counter)
        for a, b in zip(prefix, prefix[1:]):
            bi[a][b] += 1
        uni_total = len(prefix)
        for j, tok in enumerate(suffix):
            pos = split + j - 1
            lg = logits[pos].astype(np.float64)
            lg = lg - lg.max()
            pm = np.exp(lg) / np.exp(lg).sum()
            prev = ids[pos]
            z = CFG["vocab"] * 0.01 + 0.3 * uni_total \
                + 3.0 * sum(bi[prev].values())
            pc = (0.01 + 0.3 * uni[tok] + 3.0 * bi[prev][tok]) / z
            for lam in lams:
                prob = (1 - lam) * pm[tok] + lam * pc
                tot[lam][0] += -np.log(max(prob, 1e-12))
                tot[lam][1] += 1
            suffix_chars += len(bpe6.tokens[tok])
            # cache grows with actual suffix (as in cycle6_cache_eval:
            # cache text at step j is prefix + suffix[:j])
            bi[prev][tok] += 1
            uni[tok] += 1
            uni_total += 1
    out = {str(lam): dict(
        nll_per_token=round(v[0] / v[1], 4), n=v[1],
        bits_per_char=round(v[0] / np.log(2) / suffix_chars, 4))
        for lam, v in tot.items()}
    print("cache_eval", json.dumps(out), flush=True)
    return dict(blocks=len(blocks), suffix_chars=suffix_chars, results=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--receipt", default="cycle6_receipt.json")
    ap.add_argument("--weights", default="weights_medium_cycle6.bin")
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lr-scale", default="sqrt",
                    choices=["sqrt", "linear", "none"])
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--prefetch", type=int, default=2)
    args = ap.parse_args()
    t_start = time.time()
    train_texts, held_texts, expanded_counts, author_counts = load_texts()
    bpe = build_tokenizer(train_texts)
    print(f"tokenizer vocab {bpe.vocab} (768 merges + 3 FIM specials)",
          flush=True)
    pool, held_orig, held_strip, counts = pools_and_held(
        bpe, train_texts, held_texts, args.steps, args.batch, args.seq)
    counts["expanded"] = expanded_counts
    counts["author"] = author_counts
    counts["excluded"] = EXCLUDED
    if args.data_only:
        print("data-only: pool", len(pool))
        return
    # cycle-5 checkpoint on stripped held-outs (apples-to-apples);
    # original-text cycle 2/4/5 numbers come from cycle5_receipt.json
    bpe5 = BPE.load("bpe512.json")
    held5_strip = {}
    for label, text in held_texts.items():
        stripped = strip_headers(text)
        held5_strip[label] = (np.array(bpe5.encode(stripped),
                                       dtype=np.int64),
                              len(sanitize(stripped)))
    ev5_strip = eval_all(load_ckpt("checkpoints/cycle5_all_corpora.npz"),
                         CFG5, held5_strip)
    print("cycle5 stripped held_bpc", json.dumps(ev5_strip), flush=True)
    cycle5_receipt = json.load(open("cycle5_receipt.json"))
    ev5_orig = cycle5_receipt["arm"]["held_bpc"]

    p, losses, secs = train_arm(pool, args.steps, args.batch, args.seq,
                                resume=args.resume,
                                lr_scale_mode=args.lr_scale,
                                log_every=args.log_every,
                                ckpt_every=args.ckpt_every,
                                prefetch=args.prefetch)
    ev_orig = eval_all(p, CFG, held_orig)
    ev_strip = eval_all(p, CFG, held_strip)
    print("cycle6 original held_bpc", json.dumps(ev_orig), flush=True)
    print("cycle6 stripped held_bpc", json.dumps(ev_strip), flush=True)
    rec = dict(pool_tokens=int(len(pool)),
               loss_first10=round(float(np.mean(losses[:10])), 4),
               loss_last10=round(float(np.mean(losses[-10:])), 4),
               train_seconds=round(secs, 1),
               held_bpc_original=ev_orig, held_bpc_stripped=ev_strip)
    rec["fim"] = fim_eval(p, bpe, held_texts)
    rec["cache_lm"] = cache_eval(p, bpe, held_texts)
    if not args.skip_compile:
        rate, results = compile_rate(p, CFG, bpe)
        rec["compile_rate"] = rate
        rec["compile_n"] = len(results)
        rec["compile_compiled"] = sum(r["compiled"] for r in results)
        rec["compile_samples"] = results[:4]
        print(f"compile unconstrained {rec['compile_compiled']}/"
              f"{len(results)}", flush=True)
    rec["compile_constrained"] = (
        "not run: cycle-3 mask hardcodes vocab512/cycle-2 CFG; "
        "porting is grammar-mask-v3 work (queue item 3)")
    os.makedirs("checkpoints", exist_ok=True)
    np.savez("checkpoints/cycle6_tok_bpe_fim.npz",
             **{("p:" + k): x for k, x in p.items()})
    export2({k: x.astype(np.float64) for k, x in p.items()}, CFG, bpe,
            args.weights)
    # load-verify exported weights: param count + cfg round-trip
    from model2 import load2
    p_back, cfg_back, _bpe_back = load2(args.weights)
    params_back = sum(x.size for x in p_back.values())
    assert params_back == TARGET and cfg_back == CFG, \
        (params_back, cfg_back)
    fim_tf = rec["fim"]["teacher_forced"]
    keep = (ev_strip["mean_all10"] < ev5_strip["mean_all10"]
            and fim_tf["cycle6_fim"]["middle_nll_per_token"]
            < fim_tf["cycle6_l2r"]["middle_nll_per_token"])
    verdict = ("KEEP cycle 6 as IDE autocomplete candidate"
               if keep else
               "REVERT: cycle 5 stays breadth candidate")
    receipt = dict(
        cycle=6,
        question="Tok-aware BPE (768+3 FIM specials=771) + tied/RoPE "
                 "reallocation + 50% fill-in-the-middle + header "
                 "stripping, bundled?",
        seed=SEED, params=TARGET, cfg=CFG,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd, "
               "no ema; batch half L2R / half PSM FIM",
        mix="syn5/dr8/exp_old1/gem_old0 + expanded x2 + claude x4 + "
            "gemini_new x4 + kimi x4 + deepseek x2 + chatgpt x2 "
            "(identical wiring/weights/held-outs to cycle 5)",
        steps=args.steps, batch=args.batch, seq=args.seq,
        token_positions=args.steps * args.batch * args.seq,
        tokenizer=dict(
            file="bpe_tok771_fim.json", base_merges_file=
            "bpe_tok768_stripped.json", vocab=bpe.vocab,
            specials=FIM_SPECIALS,
            trained_on="stripped cycle-5 train text only",
            note="prep candidate bpe_tok771 was 771 merges; 768+3 "
                 "keeps exact-1M config with FIM specials inside "
                 "the vocab budget"),
        confounds="bundled: tokenizer + tied/RoPE arch + FIM + "
                  "header stripping; attribution vs cycle-5 "
                  "checkpoint only, not single-variable",
        data=counts,
        bases=dict(
            cycle5_original=dict(
                checkpoint="checkpoints/cycle5_all_corpora.npz",
                held_bpc=ev5_orig, source="cycle5_receipt.json"),
            cycle5_stripped=dict(
                checkpoint="checkpoints/cycle5_all_corpora.npz",
                held_bpc=ev5_strip),
            cycle2_primary=cycle5_receipt["bases"]["cycle2_B"]
            ["held_bpc"]["primary"],
            cycle4_primary=cycle5_receipt["bases"]["cycle4"]
            ["held_bpc"]["primary"]),
        arm=rec,
        delta_bpc=dict(
            vs_cycle5_original={k: round(ev_orig[k] - ev5_orig[k], 4)
                                for k in ev_orig},
            vs_cycle5_stripped={k: round(ev_strip[k] - ev5_strip[k], 4)
                                for k in ev_strip}),
        verdict=verdict,
        verdict_rule="keep iff stripped mean_all10 < cycle5 stripped "
                     "AND FIM middle NLL < cycle6 L2R middle NLL",
        weights=args.weights, weights_bytes=os.path.getsize(args.weights),
        weights_sha256=hashlib.sha256(
            open(args.weights, "rb").read()).hexdigest(),
        weights_load_verified_params=params_back,
        command=(f"python3 cycle6.py --steps {args.steps} "
                 f"--batch {args.batch} --seq {args.seq}"),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_json(args.receipt, receipt)
    print(f"VERDICT {verdict}: stripped mean_all10 cycle5 "
          f"{ev5_strip['mean_all10']} -> cycle6 {ev_strip['mean_all10']}; "
          f"original mean_all10 cycle5 {ev5_orig['mean_all10']} -> "
          f"cycle6 {ev_orig['mean_all10']}; primary orig "
          f"{ev5_orig['primary']} -> {ev_orig['primary']}; "
          f"author_mean orig {ev5_orig['author_mean']} -> "
          f"{ev_orig['author_mean']}; FIM middle NLL "
          f"{fim_tf['cycle6_fim']['middle_nll_per_token']} vs L2R "
          f"{fim_tf['cycle6_l2r']['middle_nll_per_token']}")


if __name__ == "__main__":
    main()
