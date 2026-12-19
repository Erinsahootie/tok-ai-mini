"""Eval harness: held-out bpc, coding-task compile rate, repetition,
retrieval-augmented prompts, speculative n-gram decoding, pruning,
early-exit. Run: python3 eval2.py [weights2.bin]"""
import numpy as np, ast, re, sys, time, collections
from model2 import load2, forward, generate2
from train2 import prep, eval_bpc

PROMPTS = [
    "<python>\ndef add(a, b):\n    return ",
    "<python>\ndef fib(n):\n    if n < 2:\n        return ",
    "<python>\ndef square(x):\n    return ",
    "<python>\nfor i in range(10):\n    print(",
    "<python>\ndef is_even(n):\n    return ",
    "<python>\nclass Counter:\n    def __init__(self):\n        self.n = ",
    "<instruction>\nWrite a Python function to add two numbers.\n<response>\n```python\ndef add(a, b):\n    return ",
    "<instruction>\nWrite a Python function to reverse a string.\n<response>\n```python\ndef reverse(s):\n    return ",
]

def compile_rate(p, cfg, bpe, prefix=""):
    ok, reps = 0, []
    for prompt in PROMPTS:
        out = generate2(p, cfg, bpe, prefix + prompt, 40, 0.7, seed=7)
        body = out[len(prefix):]
        code = body.split("<python>\n", 1)[-1].split("```")[-1] if "<python>" in body else body
        code = code.split("<instruction>")[0]
        try:
            ast.parse(code); ok += 1
        except Exception:
            pass
        toks = body.split()
        reps.append(1 - len(set(toks)) / max(1, len(toks)))
    return ok, len(PROMPTS), float(np.mean(reps))

def retrieve(query, corpus, k=1, width=220):
    """Keyword-overlap retrieval over corpus windows (poor-man's RAG)."""
    words = set(re.findall(r"[a-z_]+", query.lower()))
    best = []
    for i in range(0, len(corpus) - width, width // 2):
        chunk = corpus[i:i+width]
        score = len(words & set(re.findall(r"[a-z_]+", chunk.lower())))
        best.append((score, chunk))
    best.sort(key=lambda x: -x[0])
    return "\n".join(c for _, c in best[:k])

def speculative(p, cfg, bpe, data, prompt, n=60, draft_k=4):
    """N-gram draft from training tokens + model verify (batched forward).
    Returns tokens per model forward vs 1.0 for plain decoding."""
    ids = bpe.encode(prompt)
    train = np.concatenate([data["code"], data["inst"]])
    # trigram -> most common next token
    table = {}
    for i in range(len(train) - 3):
        key = (int(train[i]), int(train[i+1]), int(train[i+2]))
        table.setdefault(key, collections.Counter())[int(train[i+3])] += 1
    table = {k: v.most_common(1)[0][0] for k, v in table.items()}
    forwards, produced, accepted = 0, 0, 0
    while produced < n:
        draft, ctx = [], list(ids)
        for _ in range(draft_k):
            nxt = table.get(tuple(ctx[-3:]))
            if nxt is None: break
            draft.append(nxt); ctx.append(nxt)
        if not draft:
            logits = forward(p, cfg, np.array([ids[-cfg["ctx"]:]]))[0][0, -1]
            ids.append(int(logits.argmax())); forwards += 1; produced += 1; continue
        seq = ids[-cfg["ctx"] + len(draft):] + draft if len(ids) > cfg["ctx"] else ids + draft
        logits = forward(p, cfg, np.array([seq]))[0][0]
        forwards += 1
        # verify draft positions greedily
        base = len(seq) - len(draft)
        took = 0
        for j, d in enumerate(draft):
            pred = int(logits[base + j - 1].argmax()) if base + j - 1 >= 0 else d
            if pred == d:
                took += 1
            else:
                ids.append(pred); produced += 1; break
        else:
            ids.extend(draft); produced += len(draft); accepted += len(draft)
            continue
        ids.extend(draft[:took]); produced += took; accepted += took
    return produced / forwards, accepted, produced

def prune_eval(p, cfg, data, frac):
    import copy
    q = {k: v.copy() for k, v in p.items()}
    for k in q:
        if q[k].ndim == 2 and "emb" not in k:
            thr = np.quantile(np.abs(q[k]), frac)
            q[k][np.abs(q[k]) < thr] = 0
    return eval_bpc(q, cfg, data)[0]

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "weights2.bin"
    p, cfg, bpe = load2(path)
    _, data = prep(bpe.vocab)
    bpc, nll = eval_bpc(p, cfg, data)
    print(f"heldout bpc {bpc:.3f} nll/tok {nll:.3f}")
    ok, tot, rep = compile_rate(p, cfg, bpe)
    print(f"coding compile {ok}/{tot} repetition {rep:.2f}")
    corpus = open("corpus.txt", errors="ignore").read()
    prefix = retrieve("python function return add numbers", corpus) + "\n"
    ok2, _, rep2 = compile_rate(p, cfg, bpe, prefix=prefix)
    print(f"with retrieval prefix: compile {ok2}/{tot} repetition {rep2:.2f}")
    tpf, acc, prod = speculative(p, cfg, bpe, data, "<python>\ndef add(a, b):\n    return ")
    print(f"speculative ngram: {tpf:.2f} tokens/forward, accepted {acc}/{prod}")
    for frac in (0.3, 0.5, 0.7):
        print(f"prune {frac:.0%} matrix weights: bpc {prune_eval(p, cfg, data, frac):.3f}")
    # early exit: drop last layer
    import copy
    cfg_ee = dict(cfg, layers=cfg["layers"] - 1)
    print(f"early-exit ({cfg_ee['layers']} layers): bpc {eval_bpc(p, cfg_ee, data)[0]:.3f}")

if __name__ == "__main__":
    main()
