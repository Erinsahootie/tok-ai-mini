"""Generate + compile-verify a synthetic Tok expansion corpus.

12 families x 20 variants = 240 programs.  Variants differ in names,
constants, operators and structure choices (seeded, reproducible).
Every program is compiled with tokc.py; only verified programs are
written to corpus-tok-expansion/corpus_tok_expansion.txt in the same
<tok> block format as the other Tok corpora.  Every 10th block is
the held-out split used by ladder_train.py (never trained on).

Usage: python3 gen_tok_expansion.py [--tokc ../tok-lang/tokc.py]
"""
import argparse, os, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

NAMES = ["alpha", "beta", "gamma", "delta", "omega", "nova", "echo",
         "flux", "orbit", "pixel", "quartz", "raven", "solar", "tango",
         "umbra", "velvet", "willow", "xenon", "yonder", "zephyr"]


def fam_arith(r, n):
    a, b, c = r.randint(2, 90), r.randint(2, 40), r.randint(2, 12)
    op = r.choice(["+", "-", "*"])
    return f"""fn calc_{n}(x:i64) -> i64 {{
  y := x {op} {a}
  if y > {b} {{ y = y - {c} }}
  ret y * {c} + {a}
}}
fn main() !io {{
  for i in 0..5 {{ print(calc_{n}(i)); print(" ") }}
  print("\\n")
}}
"""


def fam_loop(r, n):
    lim, step = r.randint(5, 30), r.randint(2, 7)
    return f"""fn total_{n}(limit:i64) -> i64 {{
  sum := 0
  i := 0
  for i < limit {{
    if i % {step} == 0 {{ sum += i }}
    i += 1
  }}
  ret sum
}}
fn main() !io {{ print(total_{n}({lim})); print("\\n") }}
"""


def fam_slice(r, n):
    vals = ", ".join(str(r.randint(1, 99)) for _ in range(6))
    return f"""fn biggest_{n}(xs:[]i64) -> i64 {{
  best := xs[0]
  for x in xs {{ if x > best {{ best = x }} }}
  ret best
}}
fn main() !io {{
  data := [{vals}]
  print(biggest_{n}(data)); print(" ")
  print(len(data)); print("\\n")
}}
"""


def fam_string(r, n):
    word = r.choice(["tok", "gist", "pluto", "violet", "turquoise",
                     "bright", "cool", "kernel", "browser", "token"])
    return f"""fn shout_{n}(s:[]u8) !io {{
  for i in 0..len(s) {{
    c := s[i]
    if c >= 97 && c <= 122 {{ c = c - 32 }}
    print(c)
  }}
  print("\\n")
}}
fn main() !io {{ shout_{n}("{word}") }}
"""


def fam_struct(r, n):
    w, h = r.randint(10, 900), r.randint(10, 900)
    return f"""struct Box_{n} {{ w:i64, h:i64, depth:i64 }}
fn volume_{n}(b:Box_{n}) -> i64 {{ ret b.w * b.h * b.depth }}
fn fits_{n}(b:Box_{n}, limit:i64) -> bool {{ ret volume_{n}(b) <= limit }}
fn main() !io {{
  box := Box_{n}{{w:{w}, h:{h}, depth:{r.randint(2, 9)}}}
  print(volume_{n}(box)); print(" ")
  print(fits_{n}(box, {w * h * 20})); print("\\n")
}}
"""


def fam_enum(r, n):
    states = ["Idle", "Loading", "Ready", "Failed"]
    r.shuffle(states)
    arms = ",\n    ".join(
        f'{s} => "{s.lower()}"' for s in states)
    return f"""enum Phase_{n} {{ {", ".join(states)} }}
fn label_{n}(p:Phase_{n}) -> []u8 {{
  ret match p {{
    {arms}
  }}
}}
fn main() !io {{
  for p in [Phase_{n}.{states[0]}, Phase_{n}.{states[2]}] {{
    print(label_{n}(p)); print(" ")
  }}
  print("\\n")
}}
"""


def fam_error(r, n):
    num, den = r.randint(10, 500), r.choice([0, 2, 3, 5, 7])
    return f"""fn divide_{n}(a:i64, b:i64) -> !i64 {{
  if b == 0 {{ ret err(1) }}
  ret ok(a / b)
}}
fn main() !io {{
  print(match divide_{n}({num}, {den}) {{ Ok(v) => v, Err(e) => 0 - e }})
  print("\\n")
}}
"""


def fam_recursion(r, n):
    k = r.randint(5, 15)
    return f"""fn fib_{n}(x:i64) -> i64 {{
  if x < 2 {{ ret x }}
  ret fib_{n}(x - 1) + fib_{n}(x - 2)
}}
fn main() !io {{
  for i in 0..{k} {{ print(fib_{n}(i)); print(" ") }}
  print("\\n")
}}
"""


def fam_float(r, n):
    a = r.randint(2, 60)
    return f"""fn area_{n}(radius:f64) -> f64 {{
  ret 3.14159 * radius * radius
}}
fn main() !io {{
  print(area_{n}({a}.5)); print("\\n")
}}
"""


def fam_arena(r, n):
    count = r.randint(3, 9)
    return f"""fn main() !io {{
  xs := alloc(i64, {count})
  for i in 0..{count} {{ xs[i] = (i + 1) * (i + 1) }}
  total := 0
  for i in 0..{count} {{ total += xs[i] }}
  print(total); print("\\n")
}}
"""


def fam_search(r, n):
    vals = sorted(r.sample(range(1, 200), 7))
    target = r.choice(vals + [r.randint(200, 300)])
    return f"""fn find_{n}(xs:[]i64, target:i64) -> i64 {{
  lo := 0
  hi := len(xs) - 1
  for lo <= hi {{
    mid := (lo + hi) / 2
    if xs[mid] == target {{ ret mid }}
    if xs[mid] < target {{ lo = mid + 1 }} else {{ hi = mid - 1 }}
  }}
  ret 0 - 1
}}
fn main() !io {{
  data := [{", ".join(map(str, vals))}]
  print(find_{n}(data, {target})); print("\\n")
}}
"""


def fam_grid(r, n):
    rows, cols = r.randint(2, 6), r.randint(2, 9)
    return f"""fn main() !io {{
  for row in 0..{rows} {{
    for col in 0..{cols} {{
      if (row + col) % 2 == 0 {{ print("#") }} else {{ print(".") }}
    }}
    print("\\n")
  }}
}}
"""


FAMILIES = [fam_arith, fam_loop, fam_slice, fam_string, fam_struct,
            fam_enum, fam_error, fam_recursion, fam_float, fam_arena,
            fam_search, fam_grid]


def generate():
    programs = []
    for fi, fam in enumerate(FAMILIES):
        for vi in range(20):
            r = random.Random(20261219 + fi * 1000 + vi)
            programs.append((f"{fam.__name__[4:]}_{NAMES[vi]}",
                             fam(r, NAMES[vi])))
    return programs


def compile_one(args):
    tokc, name, src = args
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, name + ".tok")
        open(path, "w").write(src)
        r = subprocess.run([sys.executable, tokc, path, "--target",
                            "x86_64", "-o", os.path.join(td, "out.s")],
                           capture_output=True, text=True, timeout=60)
        return name, r.returncode == 0, (r.stderr or r.stdout)[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokc", default="../tok-lang/tokc.py")
    args = ap.parse_args()
    programs = generate()
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(compile_one,
                              [(args.tokc, n, s) for n, s in programs]))
    ok = {n for n, good, _ in results if good}
    failed = [(n, e) for n, good, e in results if not good]
    for n, e in failed:
        print("FAIL", n, e)
    os.makedirs("corpus-tok-expansion", exist_ok=True)
    blocks = [f"<tok>\n// expansion/{name}.tok\n{src}"
              for name, src in programs if name in ok]
    open("corpus-tok-expansion/corpus_tok_expansion.txt", "w").write(
        "".join(blocks))
    chars = sum(len(b) for b in blocks)
    print(f"expansion: {len(blocks)}/{len(programs)} compile-verified, "
          f"{chars} chars, held-out every 10th = {len(blocks)//10} blocks")
    open("corpus-tok-expansion/README.md", "w").write(f"""# Tok expansion corpus

Generated by `gen_tok_expansion.py` (seeded, reproducible):
12 families (arith, loop, slice, string, struct, enum, error,
recursion, float, arena, search, grid) x 20 variants differing in
names/constants/operators/structure. Every program compile-verified
with tokc.py x86_64 before inclusion: **{len(blocks)}/{len(programs)} passed**,
{chars} chars total. Every 10th block is held out by
`ladder_train.py` and never trained on.

Honest limit: template families, so held-out bpc on this corpus is
shape-fit, like the Gemini corpus. It expands Tok idiom coverage;
it is not 240 independent human programs.
""")


if __name__ == "__main__":
    main()
