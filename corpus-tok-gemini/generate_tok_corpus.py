#!/usr/bin/env python3
"""Generate a deterministic Tok example corpus for subset/differential testing."""
from __future__ import annotations

from pathlib import Path


def write_prog(root: Path, rel: str, src: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(src.lstrip(), encoding="utf-8")


def main() -> None:
    root = Path("tok_corpus")
    manifest: list[str] = []

    # 1. Arithmetic & wrapping (100 cases)
    for i in range(100):
        a = (i * 17) % 97 + 1
        b = (i * 13) % 53 + 1
        rel = f"01_arith/add_{i:03d}.tok"
        write_prog(
            root,
            rel,
            f"""
fn main() !io {{
  x := {a} + {b}
  print(x)
  print("\\n")
}}
""",
        )
        manifest.append(rel)

    # 2. Narrow integer helpers (60 cases)
    for i in range(60):
        v = (i * 19) % 256
        rel = f"02_narrow/u8_wrap_{i:03d}.tok"
        write_prog(
            root,
            rel,
            f"""
fn bump_u8(x:u8) -> u8 {{
  y := x + 100
  ret y
}}
fn main() !io {{
  x := u8({v})
  print(bump_u8(x))
  print("\\n")
}}
""",
        )
        manifest.append(rel)

    # 3. Structs, enums & match (80 cases)
    for i in range(80):
        dx = (i % 11) + 1
        dy = (i % 7) + 2
        rel = f"03_adt/shape_{i:03d}.tok"
        write_prog(
            root,
            rel,
            f"""
struct Vec2 {{ x:i64, y:i64 }}
enum Kind {{ Line(Vec2), Zero }}
fn area_proxy(k:Kind) -> i64 {{
  ret match k {{
    Line(v) => v.x * v.y,
    Zero => 0,
  }}
}}
fn main() !io {{
  p := Vec2{{ x:{dx}, y:{dy} }}
  print(area_proxy(Kind.Line(p)))
  print("\\n")
}}
""",
        )
        manifest.append(rel)

    # 4. Slice growth, subviews & search (80 cases)
    for i in range(80):
        needle = (i * 7) % 32
        rel = f"04_slices/find_{i:03d}.tok"
        write_prog(
            root,
            rel,
            f"""
fn find_idx(xs:[]i64, target:i64) -> i64 {{
  for i in 0..len(xs) {{
    if xs[i] == target {{ ret i }}
  }}
  ret -1
}}
fn main() !io {{
  xs := [0, 3, 7, 11, 14, 19, 23, 28, 31]
  print(find_idx(xs, {needle}))
  print("\\n")
}}
""",
        )
        manifest.append(rel)

    (root / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} programs to {root}/")


if __name__ == "__main__":
    main()
