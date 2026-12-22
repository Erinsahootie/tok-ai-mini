"""Cycle-6 prep (separable): compile-verified augmentation prototype.

Identifier renaming (locals introduced by `:=` / `for x in`) and integer
constant mutation, applied outside strings/comments, each mutant
compile-verified with tokc x86_64. Mutants are valid Tok syntax even
when semantics change, so expected-output headers must be stripped
before training on them (see cycle6_prep header note).

Prototype only: measures compile pass rate on a sample of author
train blocks. Writes cycle6_augment_receipt.json. No training.

Usage: python3 cycle6_augment.py --sample 60
"""
import argparse, json, os, random, re, subprocess, sys, tempfile

from cycle5 import load_authors

KEYWORDS = {"fn", "ret", "if", "else", "for", "in", "match", "struct",
            "enum", "true", "false", "break", "continue", "use",
            "extern", "export", "i64", "i32", "u8", "f64", "f32",
            "bool", "print", "len", "alloc", "sub", "addr", "ok", "err"}


def mask(text):
    """Blank strings/comments, preserving length/offsets."""
    out, i = list(text), 0
    while i < len(text):
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = len(text) if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            for k in range(i, min(j + 1, len(text))):
                if out[k] != "\n":
                    out[k] = " "
            i = j + 1
        elif text[i] == "'":
            j = text.find("'", i + 1)
            if 0 < j - i <= 4:
                for k in range(i, j + 1):
                    out[k] = " "
                i = j + 1
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


def rename_locals(src, rng):
    masked = mask(src)
    names = []
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*:=", masked):
        if m.group(1) not in KEYWORDS and m.group(1) not in names:
            names.append(m.group(1))
    for m in re.finditer(r"\bfor\s+([a-z_][a-z0-9_]*)\s+in\b", masked):
        if m.group(1) not in KEYWORDS and m.group(1) not in names:
            names.append(m.group(1))
    # skip names that are also field accesses (.name) or fn calls name(
    names = [n for n in names
             if not re.search(r"\." + n + r"\b", masked)
             and not re.search(r"\b" + n + r"\s*\(", masked)]
    if not names:
        return src, 0
    mapping = {n: f"v{i}_{rng.randint(0, 999)}"
               for i, n in enumerate(names)}
    # apply on masked offsets, rebuild from original segments
    pat = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
    out, last = [], 0
    for m in pat.finditer(masked):
        out.append(src[last:m.start()])
        out.append(mapping[m.group(1)])
        last = m.end()
    out.append(src[last:])
    return "".join(out), len(names)


def mutate_constants(src, rng):
    masked = mask(src)
    lits = [m for m in re.finditer(r"(?<![\w.])(\d+)(?![\w.])", masked)
            if int(m.group(1)) > 1]
    if not lits:
        return src, 0
    chosen = rng.sample(lits, min(len(lits), rng.randint(1, 3)))
    out, last = [], 0
    for m in sorted(chosen, key=lambda m: m.start()):
        v = int(m.group(1))
        nv = v + rng.choice([1, 2, 7]) if rng.random() < 0.7 else v * 2
        out.append(src[last:m.start()])
        out.append(str(nv))
        last = m.end()
    out.append(src[last:])
    return "".join(out), len(chosen)


def compiles(src):
    src = re.sub(r"(?m)^<tok>\n", "", src)
    src = re.sub(r"(?m)^</tok>\n", "", src)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "cand.tok")
        open(path, "w").write(src)
        r = subprocess.run([sys.executable, "../tok-lang/tokc.py", path,
                            "--target", "x86_64", "-o",
                            os.path.join(td, "o.s")],
                           capture_output=True, text=True, timeout=60)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=60)
    args = ap.parse_args()
    authors, _ = load_authors()
    blocks = []
    for label in ("kimi", "claude", "chatgpt", "deepseek"):
        text = authors[label][0]
        blocks += [b for b in text.split("\x00") if b.strip()]
    rng = random.Random(20261221)
    sample = rng.sample(blocks, min(args.sample, len(blocks)))
    stats = dict(sample=len(sample), original=0, renamed=0,
                 renamed_names=0, mutated=0, mutated_lits=0, both=0)
    for b in sample:
        stats["original"] += compiles(b)
        r, n = rename_locals(b, rng)
        stats["renamed_names"] += n
        stats["renamed"] += compiles(r)
        m, k = mutate_constants(b, rng)
        stats["mutated_lits"] += k
        stats["mutated"] += compiles(m)
        both, _ = mutate_constants(r, rng)
        stats["both"] += compiles(both)
    print(json.dumps(stats, indent=1))
    json.dump(stats, open("cycle6_augment_receipt.json", "w"), indent=1)


if __name__ == "__main__":
    main()
