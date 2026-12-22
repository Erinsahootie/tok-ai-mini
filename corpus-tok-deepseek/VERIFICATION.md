# DeepSeek corpus verification (2026-12-21)

Source: clubhouse notes parts 1–5 (n-bb3098a720d6, n-2bacf4715be9,
n-09acc8adad65, n-48d6d3274391, n-e305d4d15d2e) + continuation
291–310 (n-44c78ed7a13c). Programs 80, 134, 183, 254 split across
note boundaries, stitched. 291–292 overlap: continuation wins.
Extracted exactly as written; no program edited to pass.

## Counts

- Extracted: **310 numbered + 2 module helpers** (math.tok, text.tok;
  a.tok/b.tok copies of 208/209 added so 210's `use` resolves)
- ok (277): **267 compile+run, opt/no-opt stdout+stderr+exit agree**;
  10 expected-fail (below)
- trap (10): **10/10** trap exit≠0 both modes (237/238 i64-min/-1
  correctly do not trap)
- reject (15): **14/15** compile-rejected both modes; 241 expected-fail
- lib (8): **7/8** `--lib` compile both modes; 226 expected-fail
- No expected outputs were supplied; agreement + classification
  is the check. Harness: `run_all.py`, results `results.json`.
  (95_sub_slice diverged once mid-run while another lane was
  editing tokc.py; re-run passes both modes, `123`.)

## Compiler bug found + fixed

**`/=` and `%=` missing** while `+= -= *= &= |= ^= <<= >>=` existed.
Four programs used `n /= 10` (81, 82, 83, 293). Fixed both
compilers, all targets: lexer/parser, compound lowering incl.
index/field (tokc.tok `emit_binop_left_primary` gained div/mod/
fdiv per arch), direct-FP compound `divsd/fdiv`, int register
path guarded to generic div (trap + i64-min/-1 wrap preserved).
Regression case `divmod-compound` in tok-lang tests (263 passed;
all 152 fails are missing rv64-emu). Fixpoint B==C byte-identical
sha256 d34c1ffd…; wasm py-vs-tok identical. Local, unpushed.

## Expected-fail classification (compiler correct / spec limit)

| # | Reason |
|---|---|
| 73 | bare block scope not in Tok (program-wrong) |
| 125 | empty `[]` literal, no element type (DeepSeek flagged) |
| 156 | print without `!io` (program-wrong) |
| 173 | 7 args > 6-register budget (spec limit) |
| 182 | `alloc([]i64)` nested slice type not in language (known gap) |
| 208/209 | module helpers, no main (used via a.tok/b.tok by 210) |
| 216/218/220 | extern f/abs64/take: no such libc symbol, link fails |
| 226 | positional struct literal `Point{0,0}` not in Tok |
| 241 | `u8(300)` wraps to 44 by spec (explicit conversion) |

## Training file

`corpus_tok_deepseek.txt`: 267 `<tok>` blocks (passing ok only;
trap/reject/lib/expected-fail excluded), not yet trainer-wired.
