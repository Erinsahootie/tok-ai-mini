#!/usr/bin/env python3
"""Generate corpus-tok-expanded: diverse compile-verified Tok programs
+ instruct pairs + tok-ui (.tui) apps with paired Tok logic, for
tok-ai-mini medium (1,024,000 params). Token-lean idiomatic Tok:
short clear names, no boilerplate. Seeded, reproducible.

Every .tok is compiled with tokc.py x86_64 (export samples --lib),
every .tui validated with tokui --check, a sample of .tok programs
is also assembled+run. Normalized dedup against all existing Tok
corpora (synthetic/dr-useful/gemini/expansion) and within itself:
numbers/strings/chars/comments normalized away before comparing.

Usage: python3 gen_expanded.py [--tokc PATH] [--tokui PATH]
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORDS = ["tok", "gist", "pluto", "violet", "turquoise", "bright", "cool",
         "kernel", "browser", "token", "arena", "pixel", "orbit", "raven",
         "solar", "velvet", "willow", "quartz", "ember", "harbor"]
NAMES = ["erin", "joel", "nova", "echo", "flux", "iris", "onyx", "sage",
         "wren", "alto", "mira", "cleo", "dune", "fern", "glen", "haze"]


def vals(r, n, lo=1, hi=99):
    return ", ".join(str(r.randint(lo, hi)) for _ in range(n))


def norm(code, template=False):
    code = re.sub(r"//[^\n]*", "", code)
    if template:
        code = re.sub(r'"(?:[^"\\]|\\.)*"', "S", code)
    code = re.sub(r"'(?:[^'\\]|\\.)'", "C", code)
    code = re.sub(r"\b\d[\d_]*(?:\.\d+)?\b", "N", code)
    code = re.sub(r"0x[0-9a-fA-F]+", "N", code)
    if template:
        keep = set("fn ret if else for in struct enum match true false "
                   "i64 u8 f64 bool io ok err Ok Err alloc len sub print "
                   "eprint exit nargs arg readfile writefile addr arena_mark "
                   "arena_reset extern export use main".split())
        code = re.sub(r"[A-Za-z_]\w*",
                      lambda m: m.group(0) if m.group(0) in keep else "I",
                      code)
    return re.sub(r"\s+", " ", code).strip()


def tokens(code):
    return len(re.findall(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)\'|'
                           r"[A-Za-z_]\w*|\d[\d_]*(?:\.\d+)?|==|!=|<=|>=|"
                           r"&&|\|\||\+=|-=|\*=|/=|%=|<<|>>|->|:=|\.\.|.", code))


# ---------------- basics ----------------
def f_clamp(r, v):
    dom, unit = r.choice([("vol", "volume"), ("bright", "brightness"),
                          ("speed", "speed"), ("zoom", "zoom"),
                          ("temp", "temperature"), ("gain", "gain")])
    hi = r.choice([10, 50, 100, 255, 1000])
    a, b = hi + r.randint(1, 90), r.randint(1, 40)
    body = r.choice([
        f"  if x < 0 {{ ret 0 }}\n  if x > {hi} {{ ret {hi} }}\n  ret x",
        f"  y := x\n  if y < 0 {{ y = 0 }}\n  if y > {hi} {{ y = {hi} }}\n  ret y"])
    return f"""// clamp {unit} to 0..{hi}
fn {dom}(x:i64) -> i64 {{
{body}
}}
fn main() !io {{
  print({dom}({a})); print(" "); print({dom}(0 - {b})); print("\\n")
}}
"""


def f_bands(r, v):
    dom, labels = r.choice([
        ("grade", ["A", "B", "C", "D", "F"]),
        ("tier", ["gold", "silver", "bronze", "basic", "none"]),
        ("risk", ["low", "mild", "high", "severe", "critical"]),
        ("size", ["xl", "large", "med", "small", "tiny"])])
    cuts = sorted(r.sample(range(30, 98), 4), reverse=True)
    arms = "\n".join(f'  if x >= {c} {{ ret "{l}" }}'
                     for c, l in zip(cuts, labels))
    x = r.randint(20, 100)
    return f"""// {dom} band from a score
fn {dom}(x:i64) -> []u8 {{
{arms}
  ret "{labels[4]}"
}}
fn main() !io {{ print({dom}({x})); print("\\n") }}
"""


def f_collatz(r, v):
    n = r.choice([7, 9, 11, 13, 19, 27, 31, 47, 63, 97])
    what = r.choice(["steps", "peak", "odd_steps"])
    if what == "peak":
        body = f"""  top := n
  for n != 1 {{
    if n % 2 == 0 {{ n = n / 2 }} else {{ n = 3 * n + 1 }}
    if n > top {{ top = n }}
  }}
  ret top"""
    elif what == "odd_steps":
        body = """  c := 0
  for n != 1 {
    if n % 2 == 1 { c += 1; n = 3 * n + 1 } else { n = n / 2 }
  }
  ret c"""
    else:
        body = """  c := 0
  for n != 1 {
    if n % 2 == 0 { n = n / 2 } else { n = 3 * n + 1 }
    c += 1
  }
  ret c"""
    return f"""// collatz {what}
fn {what}(n:i64) -> i64 {{
{body}
}}
fn main() !io {{ print({what}({n})); print("\\n") }}
"""


def f_digits(r, v):
    n = r.randint(1000, 999999)
    what = r.choice(["dsum", "dcount", "drev", "dmax", "dprod"])
    bodies = {
        "dsum": "  s := 0\n  for n > 0 { s += n % 10; n = n / 10 }\n  ret s",
        "dcount": "  c := 0\n  for n > 0 { c += 1; n = n / 10 }\n  ret c",
        "drev": "  s := 0\n  for n > 0 { s = s * 10 + n % 10; n = n / 10 }\n  ret s",
        "dmax": "  m := 0\n  for n > 0 { if n % 10 > m { m = n % 10 }; n = n / 10 }\n  ret m",
        "dprod": "  p := 1\n  for n > 0 { p *= n % 10; n = n / 10 }\n  ret p"}
    return f"""// digit {what[1:]}
fn {what}(n:i64) -> i64 {{
{bodies[what]}
}}
fn main() !io {{ print({what}({n})); print("\\n") }}
"""


def f_price(r, v):
    dom = r.choice(["ship", "ticket", "rent", "fee", "tax"])
    base, per, free = r.randint(2, 20), r.randint(1, 9), r.randint(30, 90)
    n = r.randint(1, 60)
    style = r.choice(["flat", "tier", "cap"])
    if style == "flat":
        body = f"  ret {base} + n * {per}"
    elif style == "tier":
        body = (f"  if n >= {free} {{ ret {base} }}\n"
                f"  ret {base} + n * {per}")
    else:
        body = (f"  c := {base} + n * {per}\n"
                f"  if c > {free} {{ ret {free} }}\n  ret c")
    return f"""// {dom} cost
fn {dom}(n:i64) -> i64 {{
{body}
}}
fn main() !io {{ print({dom}({n})); print("\\n") }}
"""


def f_time(r, v):
    what = r.choice(["to_min", "to_sec", "split", "add_min"])
    h, m = r.randint(0, 23), r.randint(0, 59)
    if what == "to_min":
        return f"""// hours+mins to minutes
fn to_min(h:i64, m:i64) -> i64 {{ ret h * 60 + m }}
fn main() !io {{ print(to_min({h}, {m})); print("\\n") }}
"""
    if what == "to_sec":
        return f"""// h:m:s to seconds
fn to_sec(h:i64, m:i64, s:i64) -> i64 {{ ret h * 3600 + m * 60 + s }}
fn main() !io {{ print(to_sec({h}, {m}, {r.randint(0,59)})); print("\\n") }}
"""
    if what == "split":
        t = r.randint(60, 5000)
        return f"""// minutes to h:m
fn main() !io {{
  t := {t}
  print(t / 60); print(":"); print(t % 60); print("\\n")
}}
"""
    add = r.randint(15, 300)
    return f"""// add minutes, wrap at midnight
fn add_min(h:i64, m:i64, add:i64) -> i64 {{
  t := (h * 60 + m + add) % 1440
  ret t
}}
fn main() !io {{
  t := add_min({h}, {m}, {add})
  print(t / 60); print(":"); print(t % 60); print("\\n")
}}
"""


def f_fizz(r, v):
    a, b = r.choice([(3, 5), (2, 7), (3, 7), (4, 6), (5, 9)])
    wa, wb = r.sample(WORDS, 2)
    n = r.choice([15, 20, 30])
    return f"""// fizzbuzz variant {a}/{b}
fn main() !io {{
  for i in 1..{n + 1} {{
    if i % {a * b} == 0 {{ print("{wa}{wb}") }}
    else if i % {a} == 0 {{ print("{wa}") }}
    else if i % {b} == 0 {{ print("{wb}") }}
    else {{ print(i) }}
    print("\\n")
  }}
}}
"""


def f_seq(r, v):
    what = r.choice(["tri", "sq_sum", "odd_sum", "pow2_sum", "fact_sum"])
    n = r.randint(5, 30)
    bodies = {
        "tri": "  s := 0\n  for i in 1..n + 1 { s += i }\n  ret s",
        "sq_sum": "  s := 0\n  for i in 1..n + 1 { s += i * i }\n  ret s",
        "odd_sum": "  s := 0\n  for i in 0..n { s += 2 * i + 1 }\n  ret s",
        "pow2_sum": "  s := 0\n  p := 1\n  for i in 0..n { s += p; p *= 2 }\n  ret s",
        "fact_sum": "  s := 0\n  p := 1\n  for i in 1..n + 1 { p *= i; s += p }\n  ret s"}
    return f"""// sequence sum
fn {what}(n:i64) -> i64 {{
{bodies[what]}
}}
fn main() !io {{ print({what}({n})); print("\\n") }}
"""


def f_leap(r, v):
    ys = ", ".join(str(r.randint(1800, 2400)) for _ in range(4))
    style = r.choice(["nested", "flat"])
    if style == "nested":
        body = ("  if y % 400 == 0 { ret true }\n"
                "  if y % 100 == 0 { ret false }\n"
                "  ret y % 4 == 0")
    else:
        body = "  ret y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)"
    return f"""// leap year
fn leap(y:i64) -> bool {{
{body}
}}
fn main() !io {{
  for y in [{ys}] {{ print(y); print(" "); print(leap(y)); print("\\n") }}
}}
"""


def f_triangle(r, v):
    a, b, c = r.randint(2, 12), r.randint(2, 12), r.randint(2, 12)
    what = r.choice(["kind", "valid", "perim"])
    if what == "kind":
        return f"""// triangle kind
fn kind(a:i64, b:i64, c:i64) -> []u8 {{
  if a == b && b == c {{ ret "equilateral" }}
  if a == b || b == c || a == c {{ ret "isosceles" }}
  ret "scalene"
}}
fn main() !io {{ print(kind({a}, {b}, {c})); print("\\n") }}
"""
    if what == "valid":
        return f"""// triangle inequality
fn valid(a:i64, b:i64, c:i64) -> bool {{
  ret a + b > c && b + c > a && a + c > b
}}
fn main() !io {{ print(valid({a}, {b}, {c})); print("\\n") }}
"""
    return f"""// triangle perimeter and area-ish
fn main() !io {{
  a := {a}; b := {b}; c := {c}
  print(a + b + c); print(" "); print(a * b / 2); print("\\n")
}}
"""


# ---------------- algorithms ----------------
def f_search(r, v):
    xs = sorted(r.sample(range(1, 200), 8))
    want = r.choice(xs + [r.randint(200, 300)])
    what = r.choice(["bin", "lin", "count", "last"])
    head = f"  xs := [{', '.join(map(str, xs))}]\n"
    if what == "bin":
        return f"""// binary search
fn find(xs:[]i64, want:i64) -> i64 {{
  lo := 0
  hi := len(xs) - 1
  for lo <= hi {{
    mid := (lo + hi) / 2
    if xs[mid] == want {{ ret mid }}
    if xs[mid] < want {{ lo = mid + 1 }} else {{ hi = mid - 1 }}
  }}
  ret 0 - 1
}}
fn main() !io {{
{head}  print(find(xs, {want})); print("\\n")
}}
"""
    if what == "lin":
        return f"""// linear search
fn find(xs:[]i64, want:i64) -> i64 {{
  for i in 0..len(xs) {{ if xs[i] == want {{ ret i }} }}
  ret 0 - 1
}}
fn main() !io {{
{head}  print(find(xs, {want})); print("\\n")
}}
"""
    if what == "count":
        return f"""// count matches
fn count(xs:[]i64, want:i64) -> i64 {{
  n := 0
  for x in xs {{ if x == want {{ n += 1 }} }}
  ret n
}}
fn main() !io {{
  xs := [{vals(r, 9, 1, 5)}]
  print(count(xs, {r.randint(1,5)})); print("\\n")
}}
"""
    return f"""// last index of value
fn last(xs:[]i64, want:i64) -> i64 {{
  at := 0 - 1
  for i in 0..len(xs) {{ if xs[i] == want {{ at = i }} }}
  ret at
}}
fn main() !io {{
  xs := [{vals(r, 9, 1, 6)}]
  print(last(xs, {r.randint(1,6)})); print("\\n")
}}
"""


def f_sort(r, v):
    what = r.choice(["bubble", "insert", "select", "desc"])
    data = vals(r, 7)
    if what == "bubble":
        body = """  for i in 0..len(xs) {
    for j in 0..len(xs) - 1 - i {
      if xs[j] > xs[j + 1] { t := xs[j]; xs[j] = xs[j + 1]; xs[j + 1] = t }
    }
  }"""
    elif what == "insert":
        body = """  for i in 1..len(xs) {
    key := xs[i]
    j := i - 1
    for j >= 0 && xs[j] > key { xs[j + 1] = xs[j]; j -= 1 }
    xs[j + 1] = key
  }"""
    elif what == "select":
        body = """  for i in 0..len(xs) {
    m := i
    for j in i + 1..len(xs) { if xs[j] < xs[m] { m = j } }
    t := xs[i]; xs[i] = xs[m]; xs[m] = t
  }"""
    else:
        body = """  for i in 0..len(xs) {
    for j in 0..len(xs) - 1 - i {
      if xs[j] < xs[j + 1] { t := xs[j]; xs[j] = xs[j + 1]; xs[j + 1] = t }
    }
  }"""
    return f"""// {what} sort in place
fn sort(xs:[]i64) {{
{body}
}}
fn main() !io {{
  xs := [{data}]
  sort(xs)
  for x in xs {{ print(x); print(" ") }}
  print("\\n")
}}
"""


def f_slice_ops(r, v):
    what = r.choice(["rev", "rotate", "prefix", "window", "dedup", "freq"])
    data = vals(r, 8, 1, 30)
    if what == "rev":
        return f"""// reverse in place
fn rev(xs:[]i64) {{
  i := 0
  j := len(xs) - 1
  for i < j {{ t := xs[i]; xs[i] = xs[j]; xs[j] = t; i += 1; j -= 1 }}
}}
fn main() !io {{
  xs := [{data}]
  rev(xs)
  for x in xs {{ print(x); print(" ") }}
  print("\\n")
}}
"""
    if what == "rotate":
        k = r.randint(1, 5)
        return f"""// rotate left by {k}
fn main() !io {{
  xs := [{data}]
  n := len(xs)
  for i in 0..n {{ print(xs[(i + {k}) % n]); print(" ") }}
  print("\\n")
}}
"""
    if what == "prefix":
        return f"""// prefix sums
fn main() !io {{
  xs := [{data}]
  s := 0
  for x in xs {{ s += x; print(s); print(" ") }}
  print("\\n")
}}
"""
    if what == "window":
        k = r.randint(2, 4)
        return f"""// sliding window sums, width {k}
fn main() !io {{
  xs := [{data}]
  for i in 0..len(xs) - {k - 1} {{
    s := 0
    for j in 0..{k} {{ s += xs[i + j] }}
    print(s); print(" ")
  }}
  print("\\n")
}}
"""
    if what == "dedup":
        return f"""// count distinct (small values)
fn main() !io {{
  xs := [{vals(r, 10, 0, 9)}]
  seen := alloc(i64, 10)
  n := 0
  for x in xs {{
    if seen[x] == 0 {{ seen[x] = 1; n += 1 }}
  }}
  print(n); print("\\n")
}}
"""
    return f"""// frequency table (small values)
fn main() !io {{
  xs := [{vals(r, 12, 0, 5)}]
  freq := alloc(i64, 6)
  for x in xs {{ freq[x] += 1 }}
  for i in 0..6 {{ print(i); print(":"); print(freq[i]); print(" ") }}
  print("\\n")
}}
"""


def f_stats(r, v):
    what = r.choice(["minmax", "avg", "above", "range", "median3"])
    data = vals(r, 8)
    if what == "minmax":
        return f"""// min and max
fn main() !io {{
  xs := [{data}]
  lo := xs[0]; hi := xs[0]
  for x in xs {{
    if x < lo {{ lo = x }}
    if x > hi {{ hi = x }}
  }}
  print(lo); print(" "); print(hi); print("\\n")
}}
"""
    if what == "avg":
        return f"""// integer average
fn avg(xs:[]i64) -> i64 {{
  s := 0
  for x in xs {{ s += x }}
  ret s / len(xs)
}}
fn main() !io {{ print(avg([{data}])); print("\\n") }}
"""
    if what == "above":
        return f"""// count above average
fn main() !io {{
  xs := [{data}]
  s := 0
  for x in xs {{ s += x }}
  avg := s / len(xs)
  n := 0
  for x in xs {{ if x > avg {{ n += 1 }} }}
  print(n); print("\\n")
}}
"""
    if what == "range":
        return f"""// range and spread
fn main() !io {{
  xs := [{data}]
  lo := xs[0]; hi := xs[0]
  for x in xs {{ if x < lo {{ lo = x }}; if x > hi {{ hi = x }} }}
  print(hi - lo); print("\\n")
}}
"""
    a, b, c = r.randint(1, 99), r.randint(1, 99), r.randint(1, 99)
    return f"""// median of three
fn med(a:i64, b:i64, c:i64) -> i64 {{
  if a > b {{ t := a; a = b; b = t }}
  if b > c {{ t := b; b = c; c = t }}
  if a > b {{ t := a; a = b; b = t }}
  ret b
}}
fn main() !io {{ print(med({a}, {b}, {c})); print("\\n") }}
"""


def f_number(r, v):
    what = r.choice(["prime", "sieve", "gcd", "fib", "pow", "sqrt"])
    if what == "prime":
        n = r.choice([17, 29, 91, 97, 121, 143, 199, 221])
        return f"""// primality by trial division
fn prime(n:i64) -> bool {{
  if n < 2 {{ ret false }}
  d := 2
  for d * d <= n {{
    if n % d == 0 {{ ret false }}
    d += 1
  }}
  ret true
}}
fn main() !io {{ print(prime({n})); print("\\n") }}
"""
    if what == "sieve":
        n = r.choice([30, 50, 80, 100])
        return f"""// sieve of eratosthenes
fn main() !io {{
  n := {n}
  bad := alloc(i64, n + 1)
  for i in 2..n + 1 {{
    if bad[i] == 0 {{
      print(i); print(" ")
      j := i * i
      for j <= n {{ bad[j] = 1; j += i }}
    }}
  }}
  print("\\n")
}}
"""
    if what == "gcd":
        a, b = r.randint(20, 900), r.randint(20, 900)
        fn = r.choice(["gcd", "lcm"])
        extra = "\n  ret a / g * b" if fn == "lcm" else ""
        name = "gcd" if fn == "gcd" else "lcm"
        body = ("fn gcd(a:i64, b:i64) -> i64 {\n"
                "  for b != 0 { t := b; b = a % b; a = t }\n  ret a\n}")
        if fn == "lcm":
            body += ("\nfn lcm(a:i64, b:i64) -> i64 {\n"
                     "  ret a / gcd(a, b) * b\n}")
        return f"""// {name}
{body}
fn main() !io {{ print({name}({a}, {b})); print("\\n") }}
"""
    if what == "fib":
        n = r.randint(8, 25)
        style = r.choice(["iter", "rec", "table"])
        if style == "rec":
            return f"""// recursive fib
fn fib(n:i64) -> i64 {{
  if n < 2 {{ ret n }}
  ret fib(n - 1) + fib(n - 2)
}}
fn main() !io {{ print(fib({min(n, 20)})); print("\\n") }}
"""
        if style == "table":
            return f"""// fib table
fn main() !io {{
  n := {n}
  f := alloc(i64, n + 1)
  f[1] = 1
  for i in 2..n + 1 {{ f[i] = f[i - 1] + f[i - 2] }}
  print(f[n]); print("\\n")
}}
"""
        return f"""// iterative fib
fn fib(n:i64) -> i64 {{
  a := 0; b := 1
  for i in 0..n {{ t := a + b; a = b; b = t }}
  ret a
}}
fn main() !io {{ print(fib({n})); print("\\n") }}
"""
    if what == "pow":
        a, b = r.randint(2, 9), r.randint(3, 12)
        return f"""// fast power
fn pow(a:i64, b:i64) -> i64 {{
  r := 1
  for b > 0 {{
    if b % 2 == 1 {{ r *= a }}
    a *= a
    b = b / 2
  }}
  ret r
}}
fn main() !io {{ print(pow({a}, {b})); print("\\n") }}
"""
    n = r.randint(10, 10000)
    return f"""// integer sqrt
fn isqrt(n:i64) -> i64 {{
  x := n
  y := (x + 1) / 2
  for y < x {{
    x = y
    y = (x + n / x) / 2
  }}
  ret x
}}
fn main() !io {{ print(isqrt({n})); print("\\n") }}
"""


def f_ds(r, v):
    what = r.choice(["stack", "queue", "ring", "hash", "rle", "merge"])
    if what == "stack":
        cap = r.choice([8, 16, 32])
        pushes = "\n".join(f"  push(s, {r.randint(1,99)})"
                           for _ in range(4))
        return f"""// stack on a slice
struct Stack {{ xs:[]i64, n:i64 }}
fn push(s:Stack, x:i64) -> Stack {{ s.xs[s.n] = x; s.n += 1; ret s }}
fn main() !io {{
  s := Stack{{xs:alloc(i64, {cap}), n:0}}
{pushes.replace('push(s,', 's = push(s,')}
  for s.n > 0 {{ s.n -= 1; print(s.xs[s.n]); print(" ") }}
  print("\\n")
}}
"""
    if what == "queue":
        return f"""// queue with head index
fn main() !io {{
  q := alloc(i64, 16)
  head := 0; tail := 0
  for x in [{vals(r, 5)}] {{ q[tail] = x; tail += 1 }}
  for head < tail {{ print(q[head]); print(" "); head += 1 }}
  print("\\n")
}}
"""
    if what == "ring":
        cap = r.choice([4, 5, 8])
        return f"""// ring log, newest {cap} kept
fn main() !io {{
  log := alloc(i64, {cap})
  at := 0
  for i in 1..{cap + r.randint(3, 9)} {{
    log[at % {cap}] = i * {r.randint(2, 9)}
    at += 1
  }}
  for i in 0..{cap} {{ print(log[(at + i) % {cap}]); print(" ") }}
  print("\\n")
}}
"""
    if what == "hash":
        w = r.choice(WORDS)
        return f"""// fnv-1a hash
fn hash(s:[]u8) -> i64 {{
  h := 1469598103934665603
  for c in s {{
    h ^= i64(c)
    h *= 1099511628211
  }}
  ret h & 0xffffff
}}
fn main() !io {{ print(hash("{w}")); print("\\n") }}
"""
    if what == "rle":
        return f"""// run-length encode counts
fn main() !io {{
  xs := [{", ".join(str(x) for x in
          [r.randint(1,3)] * 3 + [r.randint(4,6)] * 2 + [r.randint(7,9)] * 4)}]
  run := 1
  for i in 1..len(xs) {{
    if xs[i] == xs[i - 1] {{ run += 1 }}
    else {{ print(xs[i - 1]); print("x"); print(run); print(" "); run = 1 }}
  }}
  print(xs[len(xs) - 1]); print("x"); print(run); print("\\n")
}}
"""
    a = sorted(r.sample(range(1, 60), 4))
    b = sorted(r.sample(range(1, 60), 4))
    return f"""// merge two sorted slices
fn main() !io {{
  a := [{", ".join(map(str, a))}]
  b := [{", ".join(map(str, b))}]
  i := 0; j := 0
  for i < len(a) && j < len(b) {{
    if a[i] <= b[j] {{ print(a[i]); i += 1 }}
    else {{ print(b[j]); j += 1 }}
    print(" ")
  }}
  for i < len(a) {{ print(a[i]); print(" "); i += 1 }}
  for j < len(b) {{ print(b[j]); print(" "); j += 1 }}
  print("\\n")
}}
"""


def f_grid(r, v):
    what = r.choice(["diag", "border", "checker", "wave", "tri"])
    n = r.choice([5, 6, 8, 10])
    if what == "diag":
        cond = "x == y || x + y == n - 1"
        chars = ("#", ".")
    elif what == "border":
        cond = "x == 0 || y == 0 || x == n - 1 || y == n - 1"
        chars = ("*", " ")
    elif what == "checker":
        cond = "(x + y) % 2 == 0"
        chars = ("#", ".")
    elif what == "wave":
        cond = "y == (x * x) % n"
        chars = ("~", " ")
    else:
        cond = "x <= y"
        chars = ("+", ".")
    return f"""// {what} pattern
fn main() !io {{
  n := {n}
  for y in 0..n {{
    for x in 0..n {{
      if {cond} {{ print("{chars[0]}") }} else {{ print("{chars[1]}") }}
    }}
    print("\\n")
  }}
}}
"""


# ---------------- strings ----------------
def f_str_case(r, v):
    what = r.choice(["upper", "lower", "title", "swap"])
    w = r.choice(["tok ui", "bright cool", "gist browser", "hello nurse",
                  "violet hour", "kernel panic", "quiet orbit"])
    if what == "upper":
        cond, delta = "c >= 'a' && c <= 'z'", "c -= 32"
    elif what == "lower":
        cond, delta = "c >= 'A' && c <= 'Z'", "c += 32"
        w = w.upper()
    elif what == "swap":
        return f"""// swap case
fn swap(s:[]u8) -> []u8 {{
  out := alloc(u8, len(s))
  for i in 0..len(s) {{
    c := s[i]
    if c >= 'a' && c <= 'z' {{ c -= 32 }}
    else if c >= 'A' && c <= 'Z' {{ c += 32 }}
    out[i] = c
  }}
  ret out
}}
fn main() !io {{ print(swap("{w.title()}")); print("\\n") }}
"""
    else:
        return f"""// title case
fn title(s:[]u8) -> []u8 {{
  out := alloc(u8, len(s))
  up := true
  for i in 0..len(s) {{
    c := s[i]
    if up && c >= 'a' && c <= 'z' {{ c -= 32 }}
    up = c == ' '
    out[i] = c
  }}
  ret out
}}
fn main() !io {{ print(title("{w}")); print("\\n") }}
"""
    return f"""// to {what}
fn {what}(s:[]u8) -> []u8 {{
  out := alloc(u8, len(s))
  for i in 0..len(s) {{
    c := s[i]
    if {cond} {{ {delta} }}
    out[i] = c
  }}
  ret out
}}
fn main() !io {{ print({what}("{w}")); print("\\n") }}
"""


def f_str_scan(r, v):
    what = r.choice(["vowels", "words", "longest", "digits", "spaces"])
    s = r.choice(["as light as possible", "the quick brown fox",
                  "tok saves tokens", "bright and cool",
                  "measure twice cut once", "small model big dreams"])
    if what == "vowels":
        return f"""// count vowels
fn vowels(s:[]u8) -> i64 {{
  n := 0
  for c in s {{
    if c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' {{ n += 1 }}
  }}
  ret n
}}
fn main() !io {{ print(vowels("{s}")); print("\\n") }}
"""
    if what == "words":
        return f"""// count words
fn words(s:[]u8) -> i64 {{
  n := 0
  inside := false
  for c in s {{
    if c == ' ' {{ inside = false }}
    else if !inside {{ inside = true; n += 1 }}
  }}
  ret n
}}
fn main() !io {{ print(words("{s}")); print("\\n") }}
"""
    if what == "longest":
        return f"""// longest word length
fn longest(s:[]u8) -> i64 {{
  best := 0; cur := 0
  for c in s {{
    if c == ' ' {{ cur = 0 }} else {{ cur += 1 }}
    if cur > best {{ best = cur }}
  }}
  ret best
}}
fn main() !io {{ print(longest("{s}")); print("\\n") }}
"""
    if what == "digits":
        s = f"room {r.randint(10,999)} floor {r.randint(1,9)}"
        return f"""// count digits
fn digits(s:[]u8) -> i64 {{
  n := 0
  for c in s {{ if c >= '0' && c <= '9' {{ n += 1 }} }}
  ret n
}}
fn main() !io {{ print(digits("{s}")); print("\\n") }}
"""
    return f"""// squeeze spaces
fn squeeze(s:[]u8) -> []u8 {{
  out := alloc(u8, len(s))
  n := 0
  prev := 'x'
  for c in s {{
    if c != ' ' || prev != ' ' {{ out[n] = c; n += 1 }}
    prev = c
  }}
  ret sub(out, 0, n)
}}
fn main() !io {{ print(squeeze("{s.replace(' ', '  ')}")); print("\\n") }}
"""


def f_str_match(r, v):
    what = r.choice(["starts", "ends", "contains", "eq", "pal"])
    w, p = r.choice([("tok-ui", "tok"), ("pluto", "plu"), ("gist", "ist"),
                     ("kernel", "nel"), ("browser", "row"),
                     ("racecar", "race"), ("level", "lev")])
    if what == "pal":
        return f"""// palindrome check
fn pal(s:[]u8) -> bool {{
  i := 0; j := len(s) - 1
  for i < j {{
    if s[i] != s[j] {{ ret false }}
    i += 1; j -= 1
  }}
  ret true
}}
fn main() !io {{ print(pal("{w}")); print("\\n") }}
"""
    if what == "eq":
        return f"""// string equal
fn eq(a:[]u8, b:[]u8) -> bool {{
  if len(a) != len(b) {{ ret false }}
  for i in 0..len(a) {{ if a[i] != b[i] {{ ret false }} }}
  ret true
}}
fn main() !io {{ print(eq("{w}", "{p}")); print("\\n") }}
"""
    if what == "contains":
        return f"""// substring search
fn has(s:[]u8, needle:[]u8) -> bool {{
  for i in 0..len(s) - len(needle) + 1 {{
    ok := true
    for j in 0..len(needle) {{
      if s[i + j] != needle[j] {{ ok = false }}
    }}
    if ok {{ ret true }}
  }}
  ret false
}}
fn main() !io {{ print(has("{w}", "{p}")); print("\\n") }}
"""
    off = "0" if what == "starts" else "len(s) - len(p)"
    guard = (f"  if len(p) > len(s) {{ ret false }}\n")
    return f"""// {what} with prefix/suffix
fn {what}(s:[]u8, p:[]u8) -> bool {{
{guard}  off := {off}
  for i in 0..len(p) {{ if s[off + i] != p[i] {{ ret false }} }}
  ret true
}}
fn main() !io {{ print({what}("{w}", "{p}")); print("\\n") }}
"""


def f_str_codec(r, v):
    what = r.choice(["caesar", "hex", "rev", "cat", "repeat", "replace"])
    w = r.choice(WORDS)
    if what == "caesar":
        k = r.randint(1, 25)
        return f"""// caesar shift {k}
fn shift(s:[]u8, k:i64) -> []u8 {{
  out := alloc(u8, len(s))
  for i in 0..len(s) {{
    c := s[i]
    if c >= 'a' && c <= 'z' {{
      out[i] = u8(i64('a') + (i64(c - 'a') + k) % 26)
    }} else {{ out[i] = c }}
  }}
  ret out
}}
fn main() !io {{ print(shift("{w}", {k})); print("\\n") }}
"""
    if what == "hex":
        return f"""// hex encode
fn hex(s:[]u8) -> []u8 {{
  digits := "0123456789abcdef"
  out := alloc(u8, len(s) * 2)
  for i in 0..len(s) {{
    out[i * 2] = digits[i64(s[i]) >> 4]
    out[i * 2 + 1] = digits[i64(s[i]) & 15]
  }}
  ret out
}}
fn main() !io {{ print(hex("{w}")); print("\\n") }}
"""
    if what == "rev":
        return f"""// reverse string
fn rev(s:[]u8) -> []u8 {{
  out := alloc(u8, len(s))
  for i in 0..len(s) {{ out[i] = s[len(s) - 1 - i] }}
  ret out
}}
fn main() !io {{ print(rev("{w}")); print("\\n") }}
"""
    if what == "cat":
        w2 = r.choice(WORDS)
        return f"""// concat
fn cat(a:[]u8, b:[]u8) -> []u8 {{
  out := alloc(u8, len(a) + len(b))
  for i in 0..len(a) {{ out[i] = a[i] }}
  for i in 0..len(b) {{ out[len(a) + i] = b[i] }}
  ret out
}}
fn main() !io {{ print(cat("{w}", "-{w2}")); print("\\n") }}
"""
    if what == "repeat":
        n = r.randint(2, 6)
        return f"""// repeat string
fn rep(s:[]u8, n:i64) -> []u8 {{
  out := alloc(u8, len(s) * n)
  for i in 0..n {{
    for j in 0..len(s) {{ out[i * len(s) + j] = s[j] }}
  }}
  ret out
}}
fn main() !io {{ print(rep("{w}", {n})); print("\\n") }}
"""
    return f"""// replace char
fn swap(s:[]u8, from:u8, to:u8) -> []u8 {{
  out := alloc(u8, len(s))
  for i in 0..len(s) {{
    if s[i] == from {{ out[i] = to }} else {{ out[i] = s[i] }}
  }}
  ret out
}}
fn main() !io {{ print(swap("{w}-{w}", '-', '_')); print("\\n") }}
"""


def f_str_num(r, v):
    what = r.choice(["parse", "fmt", "parse_hex", "sum_digits_str"])
    if what == "parse":
        n = r.randint(100, 99999)
        return f"""// parse int, error on junk
fn parse(s:[]u8) -> !i64 {{
  if len(s) == 0 {{ ret err(1) }}
  n := 0
  for c in s {{
    if c < '0' || c > '9' {{ ret err(2) }}
    n = n * 10 + i64(c - '0')
  }}
  ret ok(n)
}}
fn main() !io {{
  print(match parse("{n}") {{ Ok(n) => n, Err(e) => 0 - e }})
  print("\\n")
}}
"""
    if what == "fmt":
        n = r.randint(100, 999999)
        return f"""// int to string
fn fmt(n:i64) -> []u8 {{
  if n == 0 {{ ret "0" }}
  buf := alloc(u8, 20)
  i := 20
  for n > 0 {{
    i -= 1
    buf[i] = u8(i64('0') + n % 10)
    n = n / 10
  }}
  ret sub(buf, i, 20)
}}
fn main() !io {{ print(fmt({n})); print("\\n") }}
"""
    if what == "parse_hex":
        hx = "".join(r.choice("0123456789abcdef") for _ in range(4))
        return f"""// parse hex
fn hexval(c:u8) -> i64 {{
  if c >= '0' && c <= '9' {{ ret i64(c - '0') }}
  ret i64(c - 'a') + 10
}}
fn parse(s:[]u8) -> i64 {{
  n := 0
  for c in s {{ n = n * 16 + hexval(c) }}
  ret n
}}
fn main() !io {{ print(parse("{hx}")); print("\\n") }}
"""
    s = str(r.randint(10000, 9999999))
    return f"""// sum digits in a string
fn main() !io {{
  s := "{s}"
  total := 0
  for c in s {{ total += i64(c - '0') }}
  print(total); print("\\n")
}}
"""


# ---------------- structs / enums ----------------
def f_struct(r, v):
    what = r.choice(["point", "rect", "money", "player", "item", "window",
                     "budget", "date", "color", "temp"])
    if what == "point":
        x, y = r.randint(0, 20), r.randint(0, 20)
        return f"""// point distance squared
struct Pt {{ x:i64, y:i64 }}
fn dist2(a:Pt, b:Pt) -> i64 {{
  dx := a.x - b.x; dy := a.y - b.y
  ret dx * dx + dy * dy
}}
fn main() !io {{
  print(dist2(Pt{{x:0, y:0}}, Pt{{x:{x}, y:{y}}})); print("\\n")
}}
"""
    if what == "rect":
        w, h = r.randint(10, 900), r.randint(10, 900)
        return f"""// rect area/perimeter
struct Rect {{ w:i64, h:i64 }}
fn area(r:Rect) -> i64 {{ ret r.w * r.h }}
fn perim(r:Rect) -> i64 {{ ret 2 * (r.w + r.h) }}
fn main() !io {{
  r := Rect{{w:{w}, h:{h}}}
  print(area(r)); print(" "); print(perim(r)); print("\\n")
}}
"""
    if what == "money":
        a, b = r.randint(50, 900), r.randint(50, 900)
        return f"""// money in cents
struct Money {{ cents:i64 }}
fn add(a:Money, b:Money) -> Money {{ ret Money{{cents:a.cents + b.cents}} }}
fn show(m:Money) !io {{
  print(m.cents / 100); print(".")
  c := m.cents % 100
  if c < 10 {{ print("0") }}
  print(c); print("\\n")
}}
fn main() !io {{ show(add(Money{{cents:{a}}}, Money{{cents:{b}}})) }}
"""
    if what == "player":
        n1, n2 = r.sample(NAMES, 2)
        s1, s2 = r.randint(0, 99), r.randint(0, 99)
        return f"""// higher score wins
struct Player {{ name:[]u8, score:i64 }}
fn winner(a:Player, b:Player) -> []u8 {{
  if a.score >= b.score {{ ret a.name }}
  ret b.name
}}
fn main() !io {{
  print(winner(Player{{name:"{n1}", score:{s1}}},
               Player{{name:"{n2}", score:{s2}}}))
  print("\\n")
}}
"""
    if what == "item":
        price, qty = r.randint(2, 99), r.randint(1, 40)
        return f"""// inventory line total
struct Item {{ name:[]u8, price:i64, qty:i64 }}
fn total(it:Item) -> i64 {{ ret it.price * it.qty }}
fn main() !io {{
  it := Item{{name:"{r.choice(WORDS)}", price:{price}, qty:{qty}}}
  print(it.name); print(" "); print(total(it)); print("\\n")
}}
"""
    if what == "window":
        w, h = r.choice([640, 800, 1024, 1280]), r.choice([480, 600, 768])
        return f"""// nested struct window
struct Size {{ w:i64, h:i64 }}
struct Win {{ title:[]u8, size:Size, open:bool }}
fn pixels(w:Win) -> i64 {{ ret w.size.w * w.size.h }}
fn main() !io {{
  win := Win{{title:"{r.choice(WORDS)}", size:Size{{w:{w}, h:{h}}}, open:true}}
  print(win.title); print(" "); print(pixels(win)); print("\\n")
}}
"""
    if what == "budget":
        total = r.choice([600, 1200, 2400])
        a, b = r.randint(10, 300), r.randint(10, 300)
        return f"""// token budget
struct Budget {{ total:i64, spent:i64 }}
fn left(b:Budget) -> i64 {{ ret b.total - b.spent }}
fn spend(b:Budget, cost:i64) -> Budget {{ b.spent += cost; ret b }}
fn main() !io {{
  b := Budget{{total:{total}, spent:0}}
  b = spend(b, {a})
  b = spend(b, {b})
  print(left(b)); print("\\n")
}}
"""
    if what == "date":
        y, m, d = r.randint(2020, 2030), r.randint(1, 12), r.randint(1, 28)
        return f"""// date compare
struct Date {{ y:i64, m:i64, d:i64 }}
fn before(a:Date, b:Date) -> bool {{
  if a.y != b.y {{ ret a.y < b.y }}
  if a.m != b.m {{ ret a.m < b.m }}
  ret a.d < b.d
}}
fn main() !io {{
  print(before(Date{{y:{y}, m:{m}, d:{d}}}, Date{{y:{y}, m:{m}, d:{d + 1}}}))
  print("\\n")
}}
"""
    if what == "color":
        cr, cg, cb = r.randint(0, 255), r.randint(0, 255), r.randint(0, 255)
        return f"""// rgb luminance
struct Color {{ r:u8, g:u8, b:u8 }}
fn lum(c:Color) -> i64 {{
  ret (i64(c.r) * 3 + i64(c.g) * 6 + i64(c.b)) / 10
}}
fn main() !io {{
  print(lum(Color{{r:{cr}, g:{cg}, b:{cb}}})); print("\\n")
}}
"""
    c = r.randint(0, 40)
    return f"""// temperature struct
struct Temp {{ c:i64 }}
fn to_f(t:Temp) -> i64 {{ ret t.c * 9 / 5 + 32 }}
fn main() !io {{ print(to_f(Temp{{c:{c}}})); print("\\n") }}
"""


def f_enum(r, v):
    what = r.choice(["state", "shape", "dir", "http", "kind", "prio", "cmd"])
    if what == "state":
        states = r.choice([["Idle", "Loading", "Ready", "Failed"],
                           ["Off", "Booting", "Running", "Sleep"],
                           ["Open", "Reading", "Writing", "Closed"]])
        arms = ",\n    ".join(f'{s} => "{s.lower()}"' for s in states)
        nxt = ",\n    ".join(
            f"{s} => State.{states[(i + 1) % len(states)]}"
            for i, s in enumerate(states))
        return f"""// state machine
enum State {{ {", ".join(states)} }}
fn next(s:State) -> State {{
  ret match s {{
    {nxt}
  }}
}}
fn label(s:State) -> []u8 {{
  ret match s {{
    {arms}
  }}
}}
fn main() !io {{
  s := State.{states[0]}
  for i in 0..3 {{ s = next(s); print(label(s)); print(" ") }}
  print("\\n")
}}
"""
    if what == "shape":
        a, b = r.randint(2, 12), r.randint(2, 12)
        return f"""// shape area, payload enum
enum Shape {{ Circle(i64), Square(i64), Empty }}
fn area(s:Shape) -> i64 {{
  ret match s {{
    Circle(r) => 3 * r * r,
    Square(side) => side * side,
    Empty => 0
  }}
}}
fn main() !io {{
  total := 0
  for s in [Shape.Circle({a}), Shape.Square({b}), Shape.Empty] {{
    total += area(s)
  }}
  print(total); print("\\n")
}}
"""
    if what == "dir":
        d = r.choice(["North", "South", "East", "West"])
        return f"""// compass direction
enum Dir {{ North, South, East, West }}
fn opp(d:Dir) -> Dir {{
  ret match d {{
    North => Dir.South, South => Dir.North,
    East => Dir.West, West => Dir.East
  }}
}}
fn name(d:Dir) -> []u8 {{
  ret match d {{
    North => "north", South => "south",
    East => "east", West => "west"
  }}
}}
fn main() !io {{ print(name(opp(Dir.{d}))); print("\\n") }}
"""
    if what == "http":
        s = r.choice(["Ok", "Moved", "NotFound", "ServerError"])
        return f"""// http status code
enum Status {{ Ok, Moved, NotFound, ServerError }}
fn code(s:Status) -> i64 {{
  ret match s {{
    Ok => 200, Moved => 301, NotFound => 404, ServerError => 500
  }}
}}
fn main() !io {{ print(code(Status.{s})); print("\\n") }}
"""
    if what == "kind":
        return """// token kinds
enum Kind { Ident, Number, Plus, Eof }
fn describe(k:Kind) -> []u8 {
  ret match k {
    Ident => "identifier", Number => "number",
    Plus => "plus", Eof => "end"
  }
}
fn main() !io {
  for k in [Kind.Ident, Kind.Plus, Kind.Number, Kind.Eof] {
    print(describe(k)); print(" ")
  }
  print("\\n")
}
"""
    if what == "prio":
        return """// priority weight
enum Prio { Low, Normal, High, Urgent }
fn weight(p:Prio) -> i64 {
  ret match p { Low => 1, Normal => 2, High => 4, Urgent => 8 }
}
fn main() !io {
  total := 0
  for p in [Prio.Low, Prio.High, Prio.Urgent] { total += weight(p) }
  print(total); print("\\n")
}
"""
    return """// command dispatch
enum Cmd { Quit, Save, Load, Help }
fn run(c:Cmd) -> []u8 {
  ret match c {
    Quit => "bye", Save => "saved",
    Load => "loaded", Help => "commands"
  }
}
fn main() !io { print(run(Cmd.Save)); print("\\n") }
"""


def f_linked(r, v):
    what = r.choice(["list", "tree", "arena_objs"])
    n = r.choice([4, 5, 6])
    if what == "list":
        step = r.randint(2, 15)
        return f"""// linked list in an arena
struct Node {{ value:i64, next:i64 }}
fn main() !io {{
  nodes := alloc(Node, {n})
  for i in 0..{n} {{
    nodes[i].value = (i + 1) * {step}
    nodes[i].next = i + 1
  }}
  nodes[{n - 1}].next = 0 - 1
  at := 0
  for at >= 0 {{
    print(nodes[at].value); print(" ")
    at = nodes[at].next
  }}
  print("\\n")
}}
"""
    if what == "tree":
        return f"""// binary tree in an arena, inorder
struct Node {{ value:i64, left:i64, right:i64 }}
fn walk(nodes:[]Node, at:i64) !io {{
  if at < 0 {{ ret }}
  walk(nodes, nodes[at].left)
  print(nodes[at].value); print(" ")
  walk(nodes, nodes[at].right)
}}
fn main() !io {{
  nodes := alloc(Node, 3)
  nodes[0] = Node{{value:{r.randint(5,9)}, left:1, right:2}}
  nodes[1] = Node{{value:{r.randint(1,4)}, left:0 - 1, right:0 - 1}}
  nodes[2] = Node{{value:{r.randint(10,15)}, left:0 - 1, right:0 - 1}}
  walk(nodes, 0)
  print("\\n")
}}
"""
    return f"""// array of structs
struct Task {{ name:[]u8, done:bool }}
fn main() !io {{
  tasks := alloc(Task, {n})
  for i in 0..{n} {{ tasks[i] = Task{{name:"job", done:i % 2 == 0}} }}
  open := 0
  for t in tasks {{ if !t.done {{ open += 1 }} }}
  print(open); print(" open\\n")
}}
"""


# ---------------- errors / floats ----------------
def f_error(r, v):
    what = r.choice(["div", "index", "port", "percent", "age", "chain",
                     "unwrap", "sqrt"])
    if what == "div":
        a, b = r.randint(10, 200), r.choice([0, 2, 4, 5, 8])
        return f"""// checked division
fn div(a:i64, b:i64) -> !i64 {{
  if b == 0 {{ ret err(1) }}
  ret ok(a / b)
}}
fn main() !io {{
  print(match div({a}, {b}) {{ Ok(v) => v, Err(e) => 0 - e }})
  print("\\n")
}}
"""
    if what == "index":
        i = r.randint(0, 9)
        return f"""// checked index
fn get(xs:[]i64, i:i64) -> !i64 {{
  if i < 0 || i >= len(xs) {{ ret err(2) }}
  ret ok(xs[i])
}}
fn main() !io {{
  xs := [{vals(r, 5)}]
  print(match get(xs, {i}) {{ Ok(v) => v, Err(e) => 0 - e }})
  print("\\n")
}}
"""
    dom, lo, hi = {"port": ("port", 1, 65535), "percent": ("percent", 0, 100),
                   "age": ("age", 0, 150)}[what] if what in (
                       "port", "percent", "age") else (None, 0, 0)
    if dom:
        x = r.choice([lo - 5, (lo + hi) // 2, hi + 50])
        return f"""// validate {dom}
fn check_{dom}(x:i64) -> !i64 {{
  if x < {lo} || x > {hi} {{ ret err(3) }}
  ret ok(x)
}}
fn main() !io {{
  print(match check_{dom}({x}) {{ Ok(v) => v, Err(e) => 0 - e }})
  print("\\n")
}}
"""
    if what == "chain":
        return """// propagate with ?
fn digit(c:u8) -> !i64 {
  if c < '0' || c > '9' { ret err(2) }
  ret ok(i64(c - '0'))
}
fn two(a:u8, b:u8) -> !i64 {
  x := digit(a)?
  y := digit(b)?
  ret ok(x * 10 + y)
}
fn main() !io {
  print(match two('4', '2') { Ok(n) => n, Err(e) => 0 - e })
  print("\\n")
}
"""
    if what == "unwrap":
        return """// unwrap or default
fn find(xs:[]i64, want:i64) -> !i64 {
  for i in 0..len(xs) { if xs[i] == want { ret ok(i) } }
  ret err(4)
}
fn main() !io {
  xs := [3, 7, 11, 18]
  at := match find(xs, 99) { Ok(i) => i, Err(e) => 0 - 1 }
  print(at); print("\\n")
}
"""
    n = r.choice([16, 25, 50, 81, 144, 200])
    return f"""// checked sqrt
fn sqrt(n:i64) -> !i64 {{
  if n < 0 {{ ret err(5) }}
  x := 0
  for x * x <= n {{ x += 1 }}
  ret ok(x - 1)
}}
fn main() !io {{
  print(match sqrt({n}) {{ Ok(v) => v, Err(e) => 0 - e }})
  print("\\n")
}}
"""


def f_float(r, v):
    what = r.choice(["lerp", "avg", "dot", "interest", "circle", "fall",
                     "ease", "clampf", "norm", "weighted"])
    if what == "lerp":
        a, b = r.randint(0, 50), r.randint(60, 200)
        return f"""// linear interpolation
fn lerp(a:f64, b:f64, t:f64) -> f64 {{ ret a + (b - a) * t }}
fn main() !io {{
  for i in 0..5 {{
    print(lerp({a}.0, {b}.0, f64(i) / 4.0)); print(" ")
  }}
  print("\\n")
}}
"""
    if what == "avg":
        xs = ", ".join(f"{r.randint(1,99)}.5" for _ in range(5))
        return f"""// float average
fn avg(xs:[]f64) -> f64 {{
  s := 0.0
  for x in xs {{ s += x }}
  ret s / f64(len(xs))
}}
fn main() !io {{ print(avg([{xs}])); print("\\n") }}
"""
    if what == "dot":
        return f"""// dot product
struct Vec {{ x:f64, y:f64 }}
fn dot(a:Vec, b:Vec) -> f64 {{ ret a.x * b.x + a.y * b.y }}
fn main() !io {{
  a := Vec{{x:{r.randint(1,9)}.0, y:{r.randint(1,9)}.0}}
  b := Vec{{x:{r.randint(1,9)}.0, y:{r.randint(1,9)}.0}}
  print(dot(a, b)); print("\\n")
}}
"""
    if what == "interest":
        p, rate, yrs = r.choice([100, 500, 1000]), r.choice([3, 5, 7]), r.randint(2, 10)
        return f"""// compound interest
fn grow(p:f64, rate:f64, years:i64) -> f64 {{
  for i in 0..years {{ p *= 1.0 + rate }}
  ret p
}}
fn main() !io {{ print(grow({p}.0, 0.0{rate}, {yrs})); print("\\n") }}
"""
    if what == "circle":
        rad = r.randint(1, 20)
        return f"""// circle area
fn area(r:f64) -> f64 {{ ret 3.14159 * r * r }}
fn main() !io {{ print(area({rad}.0)); print("\\n") }}
"""
    if what == "fall":
        t = r.randint(1, 6)
        return f"""// falling distance
fn fall(t:f64) -> f64 {{ ret 0.5 * 9.81 * t * t }}
fn main() !io {{ print(fall({t}.0)); print("\\n") }}
"""
    if what == "ease":
        return """// ease-out curve samples
fn ease(t:f64) -> f64 { ret 1.0 - (1.0 - t) * (1.0 - t) }
fn main() !io {
  for i in 0..5 { print(ease(f64(i) / 4.0)); print(" ") }
  print("\\n")
}
"""
    if what == "clampf":
        return f"""// clamp float
fn clamp(x:f64, lo:f64, hi:f64) -> f64 {{
  if x < lo {{ ret lo }}
  if x > hi {{ ret hi }}
  ret x
}}
fn main() !io {{ print(clamp({r.randint(2,9)}.5, 0.0, 1.0)); print("\\n") }}
"""
    if what == "norm":
        return """// newton sqrt float
fn sqrt(x:f64) -> f64 {
  g := x / 2.0
  for i in 0..8 { g = (g + x / g) / 2.0 }
  ret g
}
fn main() !io { print(sqrt(2.0)); print("\\n") }
"""
    return f"""// weighted average
fn main() !io {{
  a := {r.randint(10,90)}.0
  b := {r.randint(10,90)}.0
  print(a * 0.75 + b * 0.25); print("\\n")
}}
"""


# ---------------- systems / cli / interop ----------------
def f_bits(r, v):
    what = r.choice(["flags", "align", "popcount", "pack", "gray",
                     "nibbles", "pow2", "mask"])
    if what == "flags":
        return """// permission flags
fn main() !io {
  read := 1; write := 2; exec := 4
  mode := read | write
  print(mode & read); print(" ")
  print(mode & exec); print(" ")
  print(mode | exec); print("\\n")
}
"""
    if what == "align":
        x, a = r.randint(5, 200), r.choice([8, 16, 64])
        return f"""// align up
fn align(x:i64, a:i64) -> i64 {{ ret (x + a - 1) & ~(a - 1) }}
fn main() !io {{ print(align({x}, {a})); print("\\n") }}
"""
    if what == "popcount":
        n = r.randint(10, 100000)
        return f"""// population count
fn pop(n:i64) -> i64 {{
  c := 0
  for n != 0 {{ c += n & 1; n = n >> 1 }}
  ret c
}}
fn main() !io {{ print(pop({n})); print("\\n") }}
"""
    if what == "pack":
        cr, cg, cb = r.randint(0, 255), r.randint(0, 255), r.randint(0, 255)
        return f"""// pack rgb
fn pack(r:i64, g:i64, b:i64) -> i64 {{
  ret (r << 16) | (g << 8) | b
}}
fn main() !io {{
  c := pack({cr}, {cg}, {cb})
  print((c >> 16) & 255); print(" ")
  print((c >> 8) & 255); print(" ")
  print(c & 255); print("\\n")
}}
"""
    if what == "gray":
        n = r.randint(2, 60)
        return f"""// gray code
fn gray(n:i64) -> i64 {{ ret n ^ (n >> 1) }}
fn main() !io {{
  for i in 0..{n} {{ print(gray(i)); print(" ") }}
  print("\\n")
}}
"""
    if what == "nibbles":
        n = r.randint(16, 255)
        return f"""// swap nibbles
fn swap(n:i64) -> i64 {{ ret ((n & 15) << 4) | (n >> 4) }}
fn main() !io {{ print(swap({n})); print("\\n") }}
"""
    if what == "pow2":
        n = r.choice([16, 24, 64, 100, 256, 300])
        return f"""// power of two check
fn pow2(n:i64) -> bool {{ ret n > 0 && (n & (n - 1)) == 0 }}
fn main() !io {{ print(pow2({n})); print("\\n") }}
"""
    n, bits = r.randint(100, 9999), r.choice([4, 6, 8])
    return f"""// low bits mask
fn main() !io {{
  n := {n}
  print(n & {(1 << bits) - 1}); print(" ")
  print(n >> {bits}); print("\\n")
}}
"""


def f_systems(r, v):
    what = r.choice(["xorshift", "lcg", "arena", "buffer", "endian",
                     "checksum", "copy", "varint"])
    if what == "xorshift":
        seed = r.randint(1000, 999999999)
        return f"""// xorshift prng
fn next(s:i64) -> i64 {{
  x := s
  x ^= x << 13
  x ^= x >> 7
  x ^= x << 17
  ret x
}}
fn main() !io {{
  s := {seed}
  for i in 0..5 {{ s = next(s); print(s & 0xffff); print(" ") }}
  print("\\n")
}}
"""
    if what == "lcg":
        return f"""// lcg prng
fn main() !io {{
  s := {r.randint(1, 9999)}
  for i in 0..5 {{
    s = (s * 1103515245 + 12345) & 0x7fffffff
    print(s % 100); print(" ")
  }}
  print("\\n")
}}
"""
    if what == "arena":
        n = r.randint(5, 30)
        return f"""// arena scratch, reset after
fn scratch(n:i64) -> i64 {{
  mark := arena_mark()
  xs := alloc(i64, n)
  for i in 0..n {{ xs[i] = i * i }}
  s := 0
  for x in xs {{ s += x }}
  arena_reset(mark)
  ret s
}}
fn main() !io {{
  print(scratch({n})); print(" "); print(scratch({n})); print("\\n")
}}
"""
    if what == "buffer":
        w = r.choice(WORDS)
        return f"""// byte buffer builder
struct Buf {{ data:[]u8, n:i64 }}
fn put(b:Buf, c:u8) -> Buf {{ b.data[b.n] = c; b.n += 1; ret b }}
fn main() !io {{
  b := Buf{{data:alloc(u8, 32), n:0}}
  for c in "{w}" {{ b = put(b, c) }}
  print(sub(b.data, 0, b.n)); print("\\n")
}}
"""
    if what == "endian":
        n = r.randint(1000, 60000)
        return f"""// little-endian pack/unpack
fn main() !io {{
  n := {n}
  buf := alloc(u8, 4)
  for i in 0..4 {{ buf[i] = u8((n >> (i * 8)) & 255) }}
  back := 0
  for i in 0..4 {{ back |= i64(buf[i]) << (i * 8) }}
  print(back); print("\\n")
}}
"""
    if what == "checksum":
        w = r.choice(WORDS)
        return f"""// simple checksum
fn sum(s:[]u8) -> i64 {{
  h := 0
  for c in s {{ h = (h * 31 + i64(c)) & 0xffff }}
  ret h
}}
fn main() !io {{ print(sum("{w}")); print("\\n") }}
"""
    if what == "copy":
        return f"""// slice copy
fn main() !io {{
  src := [{vals(r, 6)}]
  dst := alloc(i64, len(src))
  for i in 0..len(src) {{ dst[i] = src[i] }}
  for x in dst {{ print(x); print(" ") }}
  print("\\n")
}}
"""
    n = r.choice([300, 5000, 70000, 123456])
    return f"""// varint encode length
fn vlen(n:i64) -> i64 {{
  c := 1
  for n >= 128 {{ n = n >> 7; c += 1 }}
  ret c
}}
fn main() !io {{ print(vlen({n})); print("\\n") }}
"""


def f_cli(r, v):
    what = r.choice(["count", "echo", "usage", "flag", "wc", "cat", "sum_args"])
    if what == "count":
        return """// count args
fn main() !io {
  print("args="); print(nargs() - 1); print("\\n")
}
"""
    if what == "echo":
        return """// echo args
fn main() !io {
  for i in 1..nargs() { print(arg(i)); print("\\n") }
}
"""
    if what == "usage":
        name = r.choice(["greet", "tool", "app", "run"])
        return f"""// usage guard
fn main() !io {{
  if nargs() < 2 {{
    eprint("usage: {name} NAME\\n")
    exit(2)
  }}
  print("hello, "); print(arg(1)); print("\\n")
}}
"""
    if what == "flag":
        flag = r.choice(["--verbose", "--fast", "--dry-run", "--color"])
        return f"""// flag scan
fn has(want:[]u8) -> bool !io {{
  for i in 1..nargs() {{
    a := arg(i)
    if len(a) == len(want) {{
      same := true
      for j in 0..len(a) {{ if a[j] != want[j] {{ same = false }} }}
      if same {{ ret true }}
    }}
  }}
  ret false
}}
fn main() !io {{
  if has("{flag}") {{ print("on\\n") }}
  print("done\\n")
}}
"""
    if what == "wc":
        return """// count lines and bytes in a file
fn main() !io {
  if nargs() < 2 { eprint("usage: wc FILE\\n"); exit(2) }
  data := readfile(arg(1))
  lines := 0
  for c in data { if c == '\\n' { lines += 1 } }
  print(lines); print(" lines, ")
  print(len(data)); print(" bytes\\n")
}
"""
    if what == "cat":
        return """// cat a file
fn main() !io {
  if nargs() < 2 { eprint("usage: cat FILE\\n"); exit(2) }
  data := readfile(arg(1))
  if len(data) == 0 { eprint("cannot read\\n"); exit(1) }
  print(data)
}
"""
    return """// sum numeric args
fn parse(s:[]u8) -> i64 {
  n := 0
  for c in s { if c >= '0' && c <= '9' { n = n * 10 + i64(c - '0') } }
  ret n
}
fn main() !io {
  total := 0
  for i in 1..nargs() { total += parse(arg(i)) }
  print(total); print("\\n")
}
"""


def f_interop(r, v):
    what = r.choice(["export_add", "export_counter", "export_sum",
                     "extern_abs", "extern_strlen", "export_clamp"])
    if what == "export_add":
        return """// exported for C hosts
export fn tok_add(a:i64, b:i64) -> i64 { ret a + b }
export fn tok_square(n:i64) -> i64 { ret n * n }
"""
    if what == "export_counter":
        return """// exported counter
count := 0
export fn tok_bump() -> i64 { count += 1; ret count }
export fn tok_count() -> i64 { ret count }
"""
    if what == "export_sum":
        return """// exported slice sum
export fn tok_sum(xs:[]i64) -> i64 {
  s := 0
  for x in xs { s += x }
  ret s
}
"""
    if what == "extern_abs":
        n = r.randint(2, 999)
        return f"""// call libc labs
extern fn labs(x:i64) -> i64
fn main() !io {{ print(labs(0 - {n})); print("\\n") }}
"""
    if what == "extern_strlen":
        w = r.choice(WORDS)
        return f"""// call libc strlen
extern fn strlen(s:i64) -> i64
fn main() !io {{
  word := "{w}\\0"
  print(strlen(addr(word))); print("\\n")
}}
"""
    hi = r.choice([100, 255, 1000])
    return f"""// exported clamp
export fn tok_clamp(x:i64) -> i64 {{
  if x < 0 {{ ret 0 }}
  if x > {hi} {{ ret {hi} }}
  ret x
}}
"""


FAMILIES = [
    ("basics", "clamp", f_clamp), ("basics", "bands", f_bands),
    ("basics", "collatz", f_collatz), ("basics", "digits", f_digits),
    ("basics", "price", f_price), ("basics", "time", f_time),
    ("basics", "fizz", f_fizz), ("basics", "seq", f_seq),
    ("basics", "leap", f_leap), ("basics", "triangle", f_triangle),
    ("algorithms", "search", f_search), ("algorithms", "sort", f_sort),
    ("algorithms", "slice_ops", f_slice_ops),
    ("algorithms", "stats", f_stats), ("algorithms", "number", f_number),
    ("algorithms", "ds", f_ds), ("algorithms", "grid", f_grid),
    ("strings", "case", f_str_case), ("strings", "scan", f_str_scan),
    ("strings", "match", f_str_match), ("strings", "codec", f_str_codec),
    ("strings", "num", f_str_num),
    ("structs", "struct", f_struct), ("structs", "enum", f_enum),
    ("structs", "linked", f_linked),
    ("errors", "error", f_error), ("floats", "float", f_float),
    ("systems", "bits", f_bits), ("systems", "systems", f_systems),
    ("cli", "cli", f_cli), ("interop", "interop", f_interop),
]


def f_recursion(r, v):
    what = r.choice(["fact", "hanoi", "ack", "sum_rec", "pow_rec", "gcd_rec"])
    if what == "fact":
        n = r.randint(5, 15)
        return f"""// recursive factorial
fn fact(n:i64) -> i64 {{
  if n <= 1 {{ ret 1 }}
  ret n * fact(n - 1)
}}
fn main() !io {{ print(fact({n})); print("\\n") }}
"""
    if what == "hanoi":
        n = r.randint(3, 6)
        return f"""// tower of hanoi moves
fn hanoi(n:i64, from:u8, to:u8, via:u8) !io {{
  if n == 0 {{ ret }}
  hanoi(n - 1, from, via, to)
  print(from); print("->"); print(to); print("\\n")
  hanoi(n - 1, via, to, from)
}}
fn main() !io {{ hanoi({n}, 'A', 'C', 'B') }}
"""
    if what == "ack":
        m, n = r.choice([(2, 3), (2, 5), (3, 3), (1, 9)])
        return f"""// ackermann
fn ack(m:i64, n:i64) -> i64 {{
  if m == 0 {{ ret n + 1 }}
  if n == 0 {{ ret ack(m - 1, 1) }}
  ret ack(m - 1, ack(m, n - 1))
}}
fn main() !io {{ print(ack({m}, {n})); print("\\n") }}
"""
    if what == "sum_rec":
        n = r.randint(10, 200)
        return f"""// recursive sum
fn sum(n:i64) -> i64 {{
  if n == 0 {{ ret 0 }}
  ret n + sum(n - 1)
}}
fn main() !io {{ print(sum({n})); print("\\n") }}
"""
    if what == "pow_rec":
        a, b = r.randint(2, 7), r.randint(3, 10)
        return f"""// recursive power
fn pow(a:i64, b:i64) -> i64 {{
  if b == 0 {{ ret 1 }}
  ret a * pow(a, b - 1)
}}
fn main() !io {{ print(pow({a}, {b})); print("\\n") }}
"""
    a, b = r.randint(20, 500), r.randint(20, 500)
    return f"""// recursive gcd
fn gcd(a:i64, b:i64) -> i64 {{
  if b == 0 {{ ret a }}
  ret gcd(b, a % b)
}}
fn main() !io {{ print(gcd({a}, {b})); print("\\n") }}
"""


def f_algo2(r, v):
    what = r.choice(["two_sum", "max_sub", "sorted", "partition", "dup"])
    data = vals(r, 8, 1, 40)
    if what == "two_sum":
        return f"""// two sum, brute force
fn main() !io {{
  xs := [{data}]
  want := {r.randint(20, 70)}
  for i in 0..len(xs) {{
    for j in i + 1..len(xs) {{
      if xs[i] + xs[j] == want {{
        print(xs[i]); print("+"); print(xs[j]); print("\\n")
      }}
    }}
  }}
}}
"""
    if what == "max_sub":
        xs = ", ".join(str(r.randint(-9, 15)) for _ in range(9))
        return f"""// max subarray (kadane)
fn main() !io {{
  xs := [{xs}]
  best := xs[0]; cur := xs[0]
  for i in 1..len(xs) {{
    if cur < 0 {{ cur = xs[i] }} else {{ cur += xs[i] }}
    if cur > best {{ best = cur }}
  }}
  print(best); print("\\n")
}}
"""
    if what == "sorted":
        xs = sorted(r.sample(range(1, 99), 7))
        if r.random() < 0.5:
            xs[3], xs[4] = xs[4], xs[3]
        return f"""// is sorted
fn sorted(xs:[]i64) -> bool {{
  for i in 1..len(xs) {{ if xs[i] < xs[i - 1] {{ ret false }} }}
  ret true
}}
fn main() !io {{ print(sorted([{", ".join(map(str, xs))}])); print("\\n") }}
"""
    if what == "partition":
        pivot = r.randint(20, 60)
        return f"""// partition around pivot
fn main() !io {{
  xs := [{data}]
  for x in xs {{ if x < {pivot} {{ print(x); print(" ") }} }}
  print("| ")
  for x in xs {{ if x >= {pivot} {{ print(x); print(" ") }} }}
  print("\\n")
}}
"""
    return f"""// has duplicate (small values)
fn main() !io {{
  xs := [{vals(r, 9, 0, 9)}]
  seen := alloc(i64, 10)
  dup := false
  for x in xs {{
    if seen[x] == 1 {{ dup = true }}
    seen[x] = 1
  }}
  print(dup); print("\\n")
}}
"""


def f_str2(r, v):
    what = r.choice(["anagram", "trim", "initials", "last_word", "count_sub"])
    if what == "anagram":
        a, b = r.choice([("listen", "silent"), ("tok", "kot"),
                         ("gist", "gits"), ("pluto", "tulop")])
        return f"""// anagram check
fn counts(s:[]u8) -> []i64 {{
  c := alloc(i64, 26)
  for ch in s {{ c[i64(ch - 'a')] += 1 }}
  ret c
}}
fn main() !io {{
  a := counts("{a}"); b := counts("{b}")
  same := true
  for i in 0..26 {{ if a[i] != b[i] {{ same = false }} }}
  print(same); print("\\n")
}}
"""
    if what == "trim":
        w = r.choice(WORDS)
        return f"""// trim spaces
fn trim(s:[]u8) -> []u8 {{
  lo := 0; hi := len(s)
  for lo < hi && s[lo] == ' ' {{ lo += 1 }}
  for hi > lo && s[hi - 1] == ' ' {{ hi -= 1 }}
  ret sub(s, lo, hi)
}}
fn main() !io {{ print("["); print(trim("  {w}  ")); print("]\\n") }}
"""
    if what == "initials":
        s = r.choice(["erin skinner", "hello nurse", "bright cool",
                      "tok ui", "gist browser"])
        return f"""// initials
fn main() !io {{
  s := "{s}"
  print(s[0])
  for i in 1..len(s) {{
    if s[i - 1] == ' ' {{ print(s[i]) }}
  }}
  print("\\n")
}}
"""
    if what == "last_word":
        s = r.choice(["as light as possible", "small model big dreams",
                      "bright and cool", "measure twice cut once"])
        return f"""// last word
fn main() !io {{
  s := "{s}"
  at := 0
  for i in 0..len(s) {{ if s[i] == ' ' {{ at = i + 1 }} }}
  print(sub(s, at, len(s))); print("\\n")
}}
"""
    return f"""// count substring hits
fn count(s:[]u8, needle:[]u8) -> i64 {{
  n := 0
  for i in 0..len(s) - len(needle) + 1 {{
    ok := true
    for j in 0..len(needle) {{ if s[i + j] != needle[j] {{ ok = false }} }}
    if ok {{ n += 1 }}
  }}
  ret n
}}
fn main() !io {{ print(count("tok tok tok", "tok")); print("\\n") }}
"""


def f_globals(r, v):
    what = r.choice(["counter", "cache", "total", "toggle"])
    if what == "counter":
        n = r.randint(3, 8)
        return f"""// global counter
count := 0
fn bump() -> i64 {{ count += 1; ret count }}
fn main() !io {{
  for i in 0..{n} {{ print(bump()); print(" ") }}
  print("\\n")
}}
"""
    if what == "cache":
        return """// memo table in a global
memo := alloc(i64, 64)
fn fib(n:i64) -> i64 {
  if n < 2 { ret n }
  if memo[n] != 0 { ret memo[n] }
  memo[n] = fib(n - 1) + fib(n - 2)
  ret memo[n]
}
fn main() !io { print(fib(30)); print("\\n") }
"""
    if what == "total":
        return f"""// running total global
total := 0
fn add(x:i64) {{ total += x }}
fn main() !io {{
  for x in [{vals(r, 5)}] {{ add(x) }}
  print(total); print("\\n")
}}
"""
    return """// toggle global
on := false
fn flip() -> bool { on = !on; ret on }
fn main() !io {
  print(flip()); print(" "); print(flip()); print("\\n")
}
"""


FAMILIES += [
    ("algorithms", "recursion", f_recursion),
    ("algorithms", "algo2", f_algo2),
    ("strings", "str2", f_str2),
    ("basics", "globals", f_globals),
]

RENAMES = [("xs", ["xs", "data", "vals", "items", "nums"]),
           ("total", ["total", "sum", "acc"]),
           ("count", ["count", "n_seen", "hits"]),
           ("buf", ["buf", "tmp", "scratch"]),
           ("out", ["out", "res", "dst"])]


def jitter(code, r):
    """Idiomatic surface variation: names, separators, -x vs 0-x.
    Keeps programs token-lean; stops name overfitting."""
    head, _, rest = code.partition("\n")
    code = rest
    for old, opts in RENAMES:
        new = r.choice(opts)
        if new != old:
            code = re.sub(r"\b" + old + r"\b", new, code)
    if r.random() < 0.5:
        code = re.sub(r"(?<![\d.])0 - ", "-", code)
    if r.random() < 0.4:
        code = code.replace('print(" ")', 'print("\\n")')
    return head + "\n" + code


# ---------------- tok-ui apps (.tui + paired Tok logic) ----------------
# Bright & Cool is tok-ui's built-in identity: vibrant blue/indigo,
# violet hover, turquoise highlight, cool greys, window controls
# blue line / violet square / red ring O. .tui names no colours;
# variants pick widgets, layout, labels, ids.
APPS = [
    ("counter", "Counter", [("count", "0")],
     [("dec", "-1", "ghost"), ("inc", "+1", "primary"), ("reset", "Reset", "ghost")]),
    ("timer", "Timer", [("clock", "00:00")],
     [("start", "Start", "primary"), ("pause", "Pause", "ghost"), ("lap", "Lap", "ghost")]),
    ("todo", "Tasks", [("left", "3 left")],
     [("add", "Add", "primary"), ("clear", "Clear done", "ghost")]),
    ("notes", "Notes", [("title", "Untitled")],
     [("save", "Save", "primary"), ("share", "Share", "ghost")]),
    ("music", "Music", [("track", "violet hour")],
     [("prev", "Prev", "ghost"), ("play", "Play", "primary"), ("next", "Next", "ghost")]),
    ("weather", "Weather", [("temp", "21C"), ("cond", "clear")],
     [("refresh", "Refresh", "primary")]),
    ("files", "Files", [("path", "~/docs")],
     [("open", "Open", "primary"), ("up", "Up", "ghost")]),
    ("chat", "Chat", [("room", "general")],
     [("send", "Send", "primary"), ("attach", "Attach", "ghost")]),
    ("settings", "Settings", [("theme", "Bright & Cool")],
     [("apply", "Apply", "primary"), ("cancel", "Cancel", "ghost")]),
    ("browser", "Gist", [("url", "https://example.com")],
     [("back", "<", "ghost"), ("go", "Go", "primary")]),
    ("calc", "Calc", [("display", "0")],
     [("eq", "=", "primary"), ("clr", "C", "ghost")]),
    ("game", "Gistfall", [("tokens", "1200")],
     [("read", "Read", "primary"), ("challenge", "Challenge", "ghost")]),
]


def tui_app(r, app, v):
    slug, title, fields, buttons = app
    layout = r.choice(["col", "sidebar", "tabs", "grid", "dock"])
    btns = "\n      ".join(
        f'button "{label}" {style} id={bid}' for bid, label, style in buttons)
    heads = "\n    ".join(
        f'heading "{val}" id={fid}' for fid, val in fields)
    sub = r.choice(["ready", "synced", "local only", "bright & cool",
                    "as light as possible", "tok-ui", ""])
    subline = f'label "{sub}" dim\n    ' if sub else ""
    extras = r.choice([
        f'toggle "{r.choice(["Wi-Fi", "Bluetooth", "Dark", "Sync"])}" on\n    slider {r.randint(5, 95)}',
        f'progress {r.randint(5, 98)}\n    label "used" dim',
        f'input "{r.choice(["Search", "Filter", "Find", "Go to"])}" id=search',
        f'badge "{r.choice(["new", "beta", "v2", "hot"])}"',
        'list {\n      item "Home" icon=home sel\n      item "Docs" icon=folder\n    }',
        f'label "{r.choice(WORDS)}" dim wrap'])
    if layout == "sidebar":
        body = f"""  row gap=3 pad=4 grow=1 {{
    panel w=180 {{
      label "Places" dim bold
      list {{
        item "Home" icon=home sel
        item "Docs" icon=folder
      }}
    }}
    col grow=1 gap=3 {{
    {heads}
    {subline}row gap=2 {{
      {btns}
    }}
    {extras}
    }}
  }}"""
    elif layout == "tabs":
        body = f"""  col gap=3 pad=4 grow=1 {{
    tabs {{
      tab "{title}" sel
      tab "More"
      tab "About"
    }}
    {heads}
    {subline}row gap=2 {{
      {btns}
    }}
    {extras}
  }}"""
    elif layout == "grid":
        body = f"""  col gap=3 pad=4 grow=1 {{
    {heads}
    grid cols=2 gap=3 {{
      card {{ label "One" bold\n        progress {r.randint(10, 95)} }}
      card {{ label "Two" bold\n        progress {r.randint(10, 95)} }}
    }}
    row gap=2 {{
      {btns}
    }}
  }}"""
    elif layout == "dock":
        body = f"""  col gap=3 pad=4 grow=1 {{
    {heads}
    {subline}{extras}
    spacer
    row gap=2 {{
      {btns}
    }}
  }}
  dock {{
    button "Files" icon=folder primary
    button "Term" icon=term ghost
    spacer
    label "21:59" dim
  }}"""
    else:
        body = f"""  col gap=3 pad=4 grow=1 {{
    {heads}
    {subline}row gap=2 {{
      {btns}
    }}
    {extras}
  }}"""
    return f"""// {slug} app, Bright & Cool (tok-ui identity)
window "{title}" {{
{body}
}}
"""


def tui_logic(r, app, v):
    slug, title, fields, buttons = app
    arms = "\n".join(
        f'  if id == {i} {{ state += {r.randint(1, 9)} }}'
        for i, (bid, _, _) in enumerate(buttons))
    return f"""// {slug} logic: state + click dispatch for {slug}.tui
state := {r.randint(0, 50)}
fn click(id:i64) -> i64 {{
{arms}
  ret state
}}
fn main() !io {{
  for i in 0..{len(buttons)} {{ print(click(i)); print(" ") }}
  print("\\n")
}}
"""


# ---------------- instruct pairs ----------------
INSTRUCT = [
    ("Write Tok to clamp a value to 0..100.", f_clamp),
    ("Write Tok to grade a score A-F.", f_bands),
    ("Write Tok for collatz steps.", f_collatz),
    ("Write Tok to sum the digits of a number.", f_digits),
    ("Write Tok to binary search a slice.", f_search),
    ("Write Tok to sort a slice in place.", f_sort),
    ("Write Tok to reverse a slice.", f_slice_ops),
    ("Write Tok to test if a number is prime.", f_number),
    ("Write Tok to uppercase a string.", f_str_case),
    ("Write Tok to count words in a string.", f_str_scan),
    ("Write Tok to check a palindrome.", f_str_match),
    ("Write Tok to caesar-shift a string.", f_str_codec),
    ("Write Tok to parse an int with errors.", f_str_num),
    ("Write Tok with a struct and area fn.", f_struct),
    ("Write Tok with an enum state machine.", f_enum),
    ("Write Tok with checked division.", f_error),
    ("Write Tok to lerp two floats.", f_float),
    ("Write Tok to count set bits.", f_bits),
    ("Write Tok xorshift prng.", f_systems),
    ("Write Tok to echo command line args.", f_cli),
]


def existing_keys():
    keys = set()
    for d in ["corpus-tok-synthetic", "corpus-tok-dr-useful",
              "corpus-tok-gemini", "corpus-tok-expansion"]:
        for fn in os.listdir(os.path.join(ROOT, d)):
            if fn.endswith(".txt"):
                txt = open(os.path.join(ROOT, d, fn)).read()
                for block in txt.split("<tok>")[1:]:
                    keys.add(norm(block))
    return keys


def compile_one(args):
    path, tokc, lib = args
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.s")
        cmd = ["python3", tokc, path, "--target", "x86_64", "-o", out]
        if lib:
            cmd.append("--lib")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return path, p.returncode == 0, (p.stderr or p.stdout)[:300]


def run_one(args):
    path, tokc = args
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "prog")
        p = subprocess.run(["python3", tokc, path, "--target", "x86_64",
                            "--exe", "-o", out],
                           capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return path, False, "build failed"
        p = subprocess.run([out + ".elf"], capture_output=True, text=True,
                           timeout=10)
        return path, p.returncode == 0, p.stdout[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokc", default=os.path.join(ROOT, "..", "tok-lang",
                                                   "tokc.py"))
    ap.add_argument("--tokui", default=os.path.join(ROOT, "..", "tok-ui",
                                                    "tokui"))
    ap.add_argument("--variants", type=int, default=14)
    ap.add_argument("--seed", type=int, default=1219)
    a = ap.parse_args()
    tokc, tokui = os.path.abspath(a.tokc), os.path.abspath(a.tokui)
    seen = existing_keys()
    programs = []  # (category, name, code, lib)
    rejected = 0
    for cat, name, fn in FAMILIES:
        for v in range(a.variants):
            for attempt in range(30):
                r = random.Random(a.seed * 100000 + zlib.crc32(f'{name}-{v}-{attempt}'.encode()) % 99991)
                code = jitter(fn(r, v), r)
                if norm(code) not in seen:
                    break
                rejected += 1
            else:
                continue
            seen.add(norm(code))
            programs.append((cat, f"{name}_{v:02d}", code,
                             code.startswith("// exported") or
                             "\nexport fn" in code))
    # instruct pairs: 3 rounds over the prompt set
    pairs = []
    for rnd in range(3):
        for i, (prompt, fn) in enumerate(INSTRUCT):
            for attempt in range(30):
                r = random.Random(a.seed * 77 + rnd * 1000 + i * 31 + attempt)
                code = jitter(fn(r, i), r)
                if norm(code) not in seen:
                    break
                rejected += 1
            else:
                continue
            seen.add(norm(code))
            pairs.append((prompt, code))
            programs.append(("instruct", f"pair_{rnd}_{i:02d}", code,
                             "\nexport fn" in code))
    # tok-ui apps + paired logic
    tuis = []
    for app in APPS:
        for v in range(10):
            r = random.Random(a.seed * 13 + zlib.crc32(f'{app[0]}-{v}'.encode()) % 99991)
            tui = tui_app(r, app, v)
            if norm(tui) in seen:
                rejected += 1
                continue
            seen.add(norm(tui))
            logic = tui_logic(r, app, v)
            if norm(logic) in seen:
                logic = tui_logic(random.Random(r.randint(0, 10**6)), app, v)
            seen.add(norm(logic))
            tuis.append((app[0], v, tui, logic))
            programs.append(("tok-ui", f"{app[0]}_{v:02d}", logic, False))

    # write files
    for cat, name, code, lib in programs:
        d = os.path.join(HERE, cat)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, name + ".tok"), "w").write(code)
    for slug, v, tui, logic in tuis:
        open(os.path.join(HERE, "tok-ui", f"{slug}_{v:02d}.tui"), "w").write(tui)
    with open(os.path.join(HERE, "instruct", "instruct_pairs.txt"), "w") as f:
        for prompt, code in pairs:
            f.write(f"<instruction>{prompt}<response>\n```tok\n{code}```\n\n")

    # compile-verify every .tok
    jobs = [(os.path.join(HERE, cat, name + ".tok"), tokc, lib)
            for cat, name, code, lib in programs]
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(compile_one, jobs))
    bad = [(p, e) for p, ok, e in results if not ok]
    # validate every .tui
    tui_bad = []
    for slug, v, tui, logic in tuis:
        p = os.path.join(HERE, "tok-ui", f"{slug}_{v:02d}.tui")
        q = subprocess.run([tokui, p, "--check", "--w", "960", "--h", "640"],
                           capture_output=True, text=True, timeout=60)
        if q.returncode != 0:
            tui_bad.append((p, (q.stderr or q.stdout)[:200]))
    # run a sample: every 15th non-cli/export program
    sample = [(os.path.join(HERE, cat, name + ".tok"), tokc)
              for i, (cat, name, code, lib) in enumerate(programs)
              if i % 15 == 0 and cat not in ("cli", "interop")]
    with ThreadPoolExecutor(8) as ex:
        runs = list(ex.map(run_one, sample))
    run_bad = [(p, e) for p, ok, e in runs if not ok]

    # combined corpus
    blocks = []
    for cat, name, code, lib in programs:
        blocks.append(f"<tok>\n// expanded/{cat}/{name}.tok\n{code}")
    for slug, v, tui, logic in tuis:
        blocks.append(f"<tui>\n// expanded/tok-ui/{slug}_{v:02d}.tui\n{tui}")
    combined = "\n".join(blocks)
    open(os.path.join(HERE, "corpus_tok_expanded.txt"), "w").write(combined)

    cats = {}
    for cat, name, code, lib in programs:
        cats[cat] = cats.get(cat, 0) + 1
    manifest = {
        "tok_programs": len(programs),
        "tui_apps": len(tuis),
        "instruct_pairs": len(pairs),
        "families": len(FAMILIES),
        "categories": cats,
        "chars_tok": sum(len(c) for _, _, c, _ in programs),
        "chars_tui": sum(len(t) for _, _, t, _ in tuis),
        "chars_combined": len(combined),
        "avg_tokens_tok": round(sum(tokens(c) for _, _, c, _ in programs)
                                / len(programs), 1),
        "avg_tokens_tui": round(sum(tokens(t) for _, _, t, _ in tuis)
                                / max(1, len(tuis)), 1),
        "normalized_templates_tok": len({norm(c, template=True)
                                         for _, _, c, _ in programs}),
        "normalized_templates_tui": len({norm(t, template=True)
                                         for _, _, t, _ in tuis}),
        "dedup_rejected": rejected,
        "compile_ok": len(results) - len(bad),
        "compile_bad": bad[:10],
        "tui_ok": len(tuis) - len(tui_bad),
        "tui_bad": tui_bad[:10],
        "run_sample_ok": len(runs) - len(run_bad),
        "run_sample_total": len(runs),
        "run_bad": run_bad[:10],
    }
    open(os.path.join(HERE, "manifest.json"), "w").write(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 1 if (bad or tui_bad or run_bad) else 0


if __name__ == "__main__":
    sys.exit(main())
