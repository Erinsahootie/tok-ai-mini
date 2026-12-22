"""Cycle-6 prep (separable, no training): Tok-aware tokenizer experiment.

Current bpe512 was trained on the original multi-language corpus:
its longest tokens include 'g_font[', 'var(--', '[rip+__', 'instruction',
'background:' and Tok keywords fragment ('match' -> m+atch, '!io' ->
!+i+o, '+=' -> three tokens). Fertility on Tok corpora is ~1.58
chars/token, so a 128-token training window sees only ~200 chars.

This script retrains BPE on the cycle-5 *training* text only (held-out
blocks excluded, same loaders/weights as cycle5.py) at vocab sizes
that admit exact-1,024,000 tied+RoPE configs (see OPTIMIZATION.md
round 6): 507 (L2 d216 mlp620) and 771 (L2 d224 mlp496), plus a
Tok-aware pre-tokenizer variant (identifiers / numbers / multi-char
operators as chunks instead of whole non-whitespace runs).

Measures, on held-out text only: chars/token (fertility), tokens for
Tok keywords/operators, and round-trip losslessness. Writes
cycle6_tokenizer_receipt.json + bpe_tok507.json / bpe_tok771.json /
bpe_tok771_op.json (candidate tokenizers, not yet trained on).

Usage: python3 cycle6_prep.py
"""
import json, re

from bpe import BASE, BPE, sanitize, train_bpe
from cycle5 import pools_and_held  # noqa: F401  (loaders reused below)
from cycle2 import load_expanded
from cycle5 import load_authors
from ladder_train import load_expansion
from train3 import load_synthetic
from train5 import load_dr

OP_CHUNK = re.compile(
    r"\s+|[A-Za-z_][A-Za-z0-9_]*|[0-9][0-9A-Za-z._]*"
    r"|:=|\+=|-=|\*=|/=|%=|==|!=|<=|>=|&&|\|\||->|=>|\.\.|<<|>>"
    r"|[^\sA-Za-z0-9_]")
KEYWORDS = ["fn ", "ret ", "match", "enum", "struct", "else", "false",
            "!io", " += ", " := ", "->", "print(", "alloc(", "i64",
            "for ", "if ", "len(", "sub(", "addr(", "break", "continue"]


class OpBPE(BPE):
    """BPE with Tok-aware pre-tokenization (lossless partition)."""

    def encode(self, text):
        out = []
        for chunk in OP_CHUNK.findall(sanitize(text)):
            out.extend(self.encode_chunk(chunk))
        return out


def train_op_bpe(text, vocab_size):
    import collections
    text = sanitize(text)
    freq = collections.Counter(OP_CHUNK.findall(text))
    stoi = {c: i for i, c in enumerate(BASE)}
    words = {w: ([stoi.get(c, stoi[" "]) for c in w], n)
             for w, n in freq.items()}
    merges, target = [], vocab_size - len(BASE)
    for step in range(target):
        pairs = collections.Counter()
        for ids, n in words.values():
            for i in range(len(ids) - 1):
                pairs[(ids[i], ids[i + 1])] += n
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < 8:
            break
        new = len(BASE) + step
        merges.append((a, b))
        for w, (ids, n) in list(words.items()):
            if len(ids) < 2:
                continue
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            words[w] = (out, n)
    return OpBPE(merges)


def train_and_held_text():
    syn_tok, syn_inst, syn_held = load_synthetic()
    dr_tok, dr_inst, dr_held = load_dr()
    exp_train, exp_held = load_expansion()
    expanded_train, expanded_held, _ = load_expanded()
    authors, _ = load_authors()
    train = (syn_tok + syn_inst + dr_tok + dr_inst + exp_train
             + expanded_train
             + "".join(authors[k][0] for k in authors))
    held = (syn_held + dr_held + exp_held + expanded_held
            + "".join(authors[k][1] for k in authors))
    return train, held


def measure(bpe, held):
    ids = bpe.encode(held)
    return dict(vocab=bpe.vocab, held_chars=len(sanitize(held)),
                held_tokens=len(ids),
                chars_per_token=round(len(sanitize(held)) / len(ids), 3),
                round_trip_ok=bpe.decode(ids).replace("\n", "\x00")
                == sanitize(held).replace("\n", "\x00")
                or bpe.decode(ids) == sanitize(held).replace("\x00", "\n"),
                keyword_tokens={w: [bpe.tokens[i] for i in bpe.encode(w)]
                                for w in KEYWORDS},
                longest=sorted(bpe.tokens, key=len, reverse=True)[:15])


def main():
    train, held = train_and_held_text()
    print(f"train chars {len(train)} held chars {len(held)}")
    cands = {}
    old = BPE.load("bpe512.json")
    cands["bpe512_current"] = measure(old, held)
    for vocab in (507, 771):
        b = train_bpe(train, vocab)
        b.save(f"bpe_tok{vocab}.json")
        cands[f"bpe_tok{vocab}"] = measure(b, held)
        print(vocab, cands[f"bpe_tok{vocab}"]["chars_per_token"],
              cands[f"bpe_tok{vocab}"]["longest"][:8])
    strip = lambda t: re.sub(r"(?m)^</tok>\n", "",
                             re.sub(r"(?m)^// [^\n]*\.tok\n", "", t))
    for vocab in (507, 771):
        b = train_bpe(strip(train), vocab)
        b.save(f"bpe_tok{vocab}_stripped.json")
        cands[f"bpe_tok{vocab}_stripped"] = measure(b, strip(held))
    cands["bpe512_current_on_stripped"] = measure(old, strip(held))
    b = train_op_bpe(train, 771)
    b.save("bpe_tok771_op.json")
    cands["bpe_tok771_op"] = measure(b, held)
    print("771_op", cands["bpe_tok771_op"]["chars_per_token"],
          cands["bpe_tok771_op"]["longest"][:8])
    receipt = dict(
        experiment="Tok-aware BPE retrain on cycle5 train text only",
        train_chars=len(train), held_chars=len(held), candidates=cands,
        exact_1m_tied_rope_configs=dict(
            vocab507="L2 d216 mlp620 heads6/8 (216=6*36)",
            vocab771="L2 d224 mlp496 heads7/8 (224=7*32)",
            vocab789="L3 d176 mlp480 heads8 (176=8*22)"),
        current_arch_waste="d204 vocab512 untied+pos: emb 104448 + "
                           "head 104960 + pos 52224 = 261632 (25.6%) "
                           "of 1024000 params outside transformer blocks")
    json.dump(receipt, open("cycle6_tokenizer_receipt.json", "w"),
              indent=1)
    for name, c in cands.items():
        print(name, "vocab", c["vocab"], "chars/token",
              c["chars_per_token"], "held_tokens", c["held_tokens"],
              "round_trip", c["round_trip_ok"])


if __name__ == "__main__":
    main()
