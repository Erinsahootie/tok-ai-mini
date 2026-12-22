"""Parser-state grammar mask v4 for tok-ai-mini (vocab771).

v3 (cycle7_prep.grammar_mask_v3) is bracket/operator heuristics over
cycle3.piece_ok: it allows a mean 531/771 pieces (78% of vocab) and
its partial-declaration loophole lets gibberish identifiers through
anywhere, so constrained compile stayed 0/16 raw (grammar_mask_eval
arm B). v4 replaces heuristics with a real (subset) Tok recursive-
descent parser used as a *valid-prefix* oracle:

  piece allowed  <=>  prefix+piece is a prefix of some program in
                      the grammar below (parse reaches EOF wanting
                      more, or completes), with the final lexeme
                      allowed to be partial (extendable).

Partial final lexeme: BPE pieces split words/operators (`re`,
`pri`, `:` for `:=`, `<` for `<=`/`<<`, unterminated string/char).
The lexer marks the last lexeme partial when the text ends inside
it; the mask tries every completion of it (keywords, declared
names, types, operators it prefixes, itself as a generic new
identifier / number / closed string) and allows the piece iff any
completion parses as a valid prefix. That closes v3's loophole: a
new identifier is only accepted where the grammar declares one
(fn/struct/enum name, `x :=`, param, for-var, field, pattern
binding); in expression position an identifier must already be
declared (params, locals, globals, fns, structs, enums, variants,
builtins, types for conversions/alloc).

Extra state beyond syntax, all cheap and parser-local: current
fn return kind/type (empty `ret` in a value fn, `ret true` in an
i64 fn, `ret 1` in a void fn are banned), `!io` effect (print/
readfile/nargs/... banned in pure fns), callable names (calling
an i64 param `a()` banned; fn/builtin/conversion/variant/closure
values callable), and generation-only escape-hatch bans in the
mask wrapper: no new `//` comments (the model hides in comments,
closers swallowed, never balances -- comments never help compile
rate), must exit an existing comment, string literals capped at
24 chars before a closing quote is forced. The grammar itself
still accepts comments/strings (corpus prefixes parse).

Grammar subset = SPEC.md lexical/statement/expression core as used
by the author corpora: fn/struct/enum/extern/export decls, globals
`x :=`, closures `fn(x) {..}` / `fn(x:T) -> T {..}`, if/else,
for-in / for-cond, match expr+stmt with pattern arms, ret/break/
continue, decl/assign/compound-assign, calls/index/field/`?`
postfix, struct literals, array literals, ranges `a..b`, `!T` /
`!io` effects, `[]T`, fn types. Deliberately permissive where the
subset is unsure (flat scope: names never go out of scope; `;`
ignored anywhere a statement boundary is legal; match-arm bodies
expr or block) -- a false ban costs more than a false allow, since
tokc remains the final judge in reranking. No type checking: this
is syntax + declared-name state only.

If the prefix itself does not parse (should not happen under the
mask; prompts parse), the mask falls back to v3 rather than
freezing decoding -- same don't-freeze rule as cycle3.piece_ok.

Cost: one parse per candidate piece (771 parses of <=~60 tokens),
~10x v3 latency; measured in rerank_v4_receipt.json. Selectivity
is position-dependent: at statement start ~560/771 pieces remain
(any identifier is a potential `name :=` declaration -- v4 then
forces `:=`), inside a call ~200/771 vs v3 ~620. Cache by prefix
state in the IDE if used per-token there. LOCAL ONLY, nothing
pushed, weights untouched.
"""
import re
from functools import lru_cache

import numpy as np

KEYWORDS = {"fn", "ret", "if", "else", "for", "in", "break",
            "continue", "true", "false", "extern", "export",
            "struct", "enum", "match"}
TYPES = {"i64", "i32", "u8", "u64", "bool", "f64", "f32", "void"}
BUILTINS = {"print", "eprint", "len", "alloc", "sub", "addr",
            "ok", "err", "sqrt", "fabs", "floor", "ceil", "exp",
            "log", "pow", "main", "io", "readfile", "writefile",
            "nargs", "arg", "exit", "round", "fmin", "fmax",
            "arena_mark", "arena_reset", "tryreadfile",
            "trywritefile"}
# multi-char operators, longest first for greedy lexing
OPS = ["<<=", ">>=", ":=", "==", "!=", "<=", ">=", "&&", "||",
       "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
       "^=", "->", "=>", ".."]
SINGLE = set("+-*/%<>=!&|^~(){}[],;:.?")
ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
              "<<=", ">>="}
BIN_OPS = {"||", "&&", "==", "!=", "<", "<=", ">", ">=", "|", "^",
           "&", "<<", ">>", "+", "-", "*", "/", "%", ".."}
JUNK = set("\x00`$@\\")  # backslash only legal inside string/char
BUILTIN_ARITY = {"print": 1, "eprint": 1, "len": 1, "alloc": 2,
                 "sub": 3, "addr": 1, "ok": 1, "err": 1,
                 "sqrt": 1, "fabs": 1, "floor": 1, "ceil": 1,
                 "round": 1, "exp": 1, "log": 1, "pow": 2,
                 "fmin": 2, "fmax": 2, "nargs": 0, "arg": 1,
                 "exit": 1, "readfile": 1, "writefile": 2,
                 "arena_mark": 0, "arena_reset": 1,
                 "tryreadfile": 1, "trywritefile": 2}
IO_BUILTINS = {"print", "eprint", "readfile", "writefile",
               "nargs", "arg", "exit", "tryreadfile",
               "trywritefile"}  # require !io (SPEC 6.1)


class ParseError(Exception):
    pass


class Incomplete(Exception):
    """EOF reached while more input is required: valid prefix."""
    pass


# --- lexer -----------------------------------------------------------

def lex(text):
    """-> (tokens, partial) tokens=[(kind,text)]; kind in
    ident/kw/num/str/char/op. `partial` True iff the last token may
    still extend (text ends inside it, no trailing delimiter).
    Raises ParseError on junk chars / newline in string."""
    toks, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            if j < 0:
                return toks, "comment"
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\n":
                    raise ParseError("newline in string")
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            if j >= n:
                toks.append(("str", text[i:]))
                return toks, True
            toks.append(("str", text[i:j + 1]))
            i = j + 1
            continue
        if c == "'":
            j = i + 1
            while j < n and text[j] not in "'\n":
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                toks.append(("char", text[i:]))
                return toks, True
            if text[j] == "\n":
                raise ParseError("newline in char")
            toks.append(("char", text[i:j + 1]))
            i = j + 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            toks.append(("kw" if word in KEYWORDS else "ident", word))
            i = j
            continue
        if c.isdigit():
            j = i
            if text.startswith(("0x", "0X"), i):
                j = i + 2
                while j < n and (text[j] in "0123456789abcdefABCDEF_"):
                    j += 1
            else:
                while j < n and (text[j].isdigit() or text[j] == "_"):
                    j += 1
                # float: '.' only if digit follows (0..n is a range)
                if j + 1 < n and text[j] == "." and text[j + 1].isdigit():
                    j += 1
                    while j < n and text[j].isdigit():
                        j += 1
            toks.append(("num", text[i:j]))
            i = j
            continue
        matched = None
        for op in OPS:
            if text.startswith(op, i):
                matched = op
                break
        if matched:
            toks.append(("op", matched))
            i += len(matched)
            continue
        if c in SINGLE:
            toks.append(("op", c))
            i += 1
            continue
        raise ParseError(f"junk char {c!r}")
    # partial iff last token touches EOF and can extend
    if toks and text and not text[-1].isspace():
        kind, word = toks[-1]
        if kind in ("ident", "kw", "num"):
            return toks, True
        if kind == "op" and any(op.startswith(word) and op != word
                                for op in OPS + ["//"]):
            return toks, True
    return toks, False


def declared_names(text):
    """Flat-scope declared names in prefix (regex harvest; the
    parser also registers names as it consumes declarations, this
    seeds completions for a partial final identifier)."""
    names = set(BUILTINS) | set(TYPES)
    for pat in (r"\bfn\s+([A-Za-z_]\w*)", r"\bstruct\s+([A-Za-z_]\w*)",
                r"\benum\s+([A-Za-z_]\w*)", r"([A-Za-z_]\w*)\s*:=",
                r"\bfor\s+([A-Za-z_]\w*)\s+in\b",
                r"[(,]\s*([A-Za-z_]\w*)\s*:", r"[{,]\s*([A-Za-z_]\w*)\s*:"):
        names |= set(re.findall(pat, text))
    # enum variants: capitalised idents inside enum { ... }
    for m in re.finditer(r"\benum\s+\w+\s*\{([^}]*)\}", text):
        names |= set(re.findall(r"([A-Za-z_]\w*)\s*(?:\(|,|$)",
                                m.group(1)))
    names -= KEYWORDS
    return names


# --- parser (valid-prefix) ------------------------------------------

class Parser:
    def __init__(self, toks, names, structs=(), fn_names=()):
        self.toks, self.i = toks, 0
        self.names = set(names)          # usable identifiers
        self.declared = set(names) - BUILTINS - TYPES
        self.types = set(TYPES)          # usable type names
        self.structs = set(structs)
        self.fn_ret = "void"             # current fn: value|void
        self.fn_ret_type = None
        self.fn_io = False
        # callable names: declared fns (regex seed; parser adds as
        # it consumes decls), builtins, types (conversions),
        # enum variants / Ok / Err constructors
        self.callables = set(BUILTINS) | set(TYPES) | {"Ok", "Err"} \
            | set(fn_names)

    # token helpers
    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else (None, None)

    def next(self):
        if self.i >= len(self.toks):
            raise Incomplete
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect_op(self, op):
        kind, word = self.next()
        if (kind, word) != ("op", op):
            raise ParseError(f"expected {op} got {word}")

    def accept_op(self, op):
        if self.peek() == ("op", op):
            self.i += 1
            return True
        return False

    def accept_kw(self, kw):
        if self.peek() == ("kw", kw):
            self.i += 1
            return True
        return False

    def expect_ident(self, declare=False):
        kind, word = self.next()
        if kind != "ident":
            raise ParseError(f"expected ident got {word}")
        if declare:
            self.names.add(word)
            self.declared.add(word)
        return word

    # program / declarations
    def program(self):
        while self.i < len(self.toks):
            self.top_decl()
        # EOF at top level: complete or valid prefix either way

    def top_decl(self):
        kind, word = self.peek()
        extern = False
        if (kind, word) in (("kw", "extern"), ("kw", "export")):
            extern = word == "extern"
            self.next()
            kind, word = self.peek()
            if kind is None:
                raise Incomplete
            if (kind, word) != ("kw", "fn"):
                raise ParseError("extern/export must precede fn")
        if (kind, word) == ("ident", "use"):
            self.next()
            if self.next()[0] != "str":
                raise ParseError("use needs string path")
        elif (kind, word) == ("kw", "fn"):
            self.fn_decl(body=not extern)
        elif (kind, word) == ("kw", "struct"):
            self.next()
            name = self.expect_ident(declare=True)
            self.types.add(name)
            self.structs.add(name)
            self.expect_op("{")
            while not self.accept_op("}"):
                self.expect_ident(declare=True)   # field
                self.expect_op(":")
                self.type_()
                if not self.accept_op(","):
                    self.expect_op("}")
                    break
                if self.peek() == ("op", "}"):
                    self.next()
                    break
        elif (kind, word) == ("kw", "enum"):
            self.next()
            name = self.expect_ident(declare=True)
            self.types.add(name)
            self.expect_op("{")
            while not self.accept_op("}"):
                self.callables.add(
                    self.expect_ident(declare=True))  # variant
                if self.accept_op("("):
                    self.type_()
                    while self.accept_op(","):
                        self.type_()
                    self.expect_op(")")
                if not self.accept_op(","):
                    self.expect_op("}")
                    break
                if self.peek() == ("op", "}"):
                    self.next()
                    break
        elif kind == "ident" and self.peek(1) == (None, None):
            raise Incomplete                      # global decl may follow
        elif kind == "ident" and self.peek(1) == ("op", ":="):
            self.next()
            self.names.add(word)                  # global
            self.declared.add(word)
            self.next()
            self.expr()
            self.accept_op(";")
        else:
            raise ParseError(f"top-level {word}")

    def fn_decl(self, body=True):
        self.next()                               # fn
        self.callables.add(self.expect_ident(declare=True))
        sig = self.fn_sig()
        if body:
            self.block(sig)

    def fn_sig(self):
        """(params) [-> [!]type] [!io] -- order per SPEC examples:
        `-> i64 !io`, `!io`, `-> ![]u8 !io`."""
        self.expect_op("(")
        if not self.accept_op(")"):
            while True:
                pname = self.expect_ident(declare=True)   # param
                self.expect_op(":")
                if self.type_() == "fn":
                    self.callables.add(pname)
                if self.accept_op(","):
                    continue
                self.expect_op(")")
                break
        ret, ret_type, io = "void", None, False
        if self.accept_op("->"):
            self.accept_op("!")
            ret_type = self.type_()
            ret = "value"
        if self.accept_op("!"):
            kind, word = self.next()
            if word != "io":
                raise ParseError("expected io after !")
            io = True
        return ret, ret_type, io

    def type_(self):
        if self.accept_op("!"):
            return "!" + self.type_()             # !T error type
        kind, word = self.peek()
        if (kind, word) == ("op", "["):
            self.next()
            self.expect_op("]")
            return "[]" + self.type_()
        elif (kind, word) == ("kw", "fn"):
            self.next()
            self.expect_op("(")
            if not self.accept_op(")"):
                while True:
                    self.type_()
                    if self.accept_op(","):
                        continue
                    self.expect_op(")")
                    break
            if self.accept_op("->"):
                self.accept_op("!")
                self.type_()
            if self.accept_op("!"):
                if self.next()[1] != "io":
                    raise ParseError("expected io")
            return "fn"
        elif kind == "ident" and word in self.types | self.names:
            self.next()
            return word
        else:
            # need a type; EOF here is Incomplete via next()
            self.next()
            raise ParseError(f"expected type got {word}")

    def block(self, sig=None):
        outer = (self.fn_ret, self.fn_ret_type, self.fn_io)
        if sig is not None:
            self.fn_ret, self.fn_ret_type, self.fn_io = sig
        try:
            self._block()
        finally:
            self.fn_ret, self.fn_ret_type, self.fn_io = outer

    def _block(self):
        self.expect_op("{")
        while True:
            if self.accept_op("}"):
                return
            if self.accept_op(";"):
                continue
            self.stmt()

    # statements
    def stmt(self):
        kind, word = self.peek()
        if (kind, word) == ("kw", "ret"):
            self.next()
            if self.fn_ret == "value":
                self._ret_literal_check()
                self.expr()               # empty ret: type error
            elif self.fn_ret == "void" and self._expr_starts():
                raise ParseError("ret value in void fn")
            elif self.fn_ret == "unknown" and self._expr_starts():
                self.expr()
            self.accept_op(";")
        elif (kind, word) in (("kw", "break"), ("kw", "continue")):
            self.next()
            self.accept_op(";")
        elif (kind, word) == ("kw", "if"):
            self.next()
            self.expr()
            self.block()
            if self.accept_kw("else"):
                if self.peek() == ("kw", "if"):
                    self.stmt()
                else:
                    self.block()
        elif (kind, word) == ("kw", "for"):
            self.next()
            if self.peek()[0] == "ident" and \
                    self.peek(1) == (None, None):
                raise Incomplete                  # `in` may follow
            if self.peek()[0] == "ident" and \
                    self.peek(1) == ("kw", "in"):
                self.names.add(self.peek()[1])
                self.declared.add(self.peek()[1])
                self.next()
                self.next()                       # in
                self.expr()
            else:
                self.expr()                       # for-cond
            self.block()
        elif kind == "ident" and self.peek(1) == (None, None):
            raise Incomplete                      # decl/use may follow
        elif kind == "ident" and self.peek(1) == ("op", ":="):
            self.next()
            self.names.add(word)
            self.declared.add(word)
            self.next()
            if self.peek() == ("kw", "fn"):
                self.callables.add(word)          # closure value
            self.expr()
            self.accept_op(";")
        else:
            # expression / assignment statement
            self.expr()
            kind2, word2 = self.peek()
            if kind2 == "op" and word2 in ASSIGN_OPS:
                self.next()
                self.expr()
            self.accept_op(";")

    def _ret_literal_check(self):
        # simple type state: literal kind vs declared return type
        kind, word = self.peek()
        rt = (self.fn_ret_type or "").lstrip("!")
        bad = (rt in ("i64", "i32", "u8", "u64") and
               (kind == "str" or (kind, word) in
                (("kw", "true"), ("kw", "false")))) or \
              (rt == "bool" and kind in ("num", "str", "char")) or \
              (rt in ("f64", "f32") and
               (kind == "str" or (kind, word) in
                (("kw", "true"), ("kw", "false")))) or \
              (rt == "[]u8" and (kind == "num" or (kind, word) in
               (("kw", "true"), ("kw", "false"))))
        if bad:
            raise ParseError(f"ret literal vs {rt}")

    def _expr_starts(self):
        kind, word = self.peek()
        if kind is None:
            raise Incomplete
        return kind in ("ident", "num", "str", "char") or \
            (kind, word) in (("kw", "true"), ("kw", "false"),
                             ("kw", "match"), ("kw", "fn")) or \
            (kind == "op" and word in ("(", "[", "-", "!", "~"))

    # expressions (precedence climbing, flat: validity only needs
    # operand/operator alternation, not exact precedence)
    def expr(self):
        self.unary()
        while True:
            kind, word = self.peek()
            if kind == "op" and word in BIN_OPS:
                self.next()
                self.unary()
            else:
                return

    def unary(self):
        kind, word = self.peek()
        if kind == "op" and word in ("-", "!", "~"):
            self.next()
            self.unary()
        else:
            self.postfix()

    def postfix(self):
        cat = self.atom()
        while True:
            kind, word = self.peek()
            if (kind, word) == ("op", "("):
                if cat in ("num", "bool", "char", "value"):
                    raise ParseError(f"call of {cat}")
                self.next()
                nargs = 0
                if not self.accept_op(")"):
                    while True:
                        self.expr()
                        nargs += 1
                        if self.accept_op(","):
                            continue
                        self.expect_op(")")
                        break
                if isinstance(cat, tuple):
                    want = BUILTIN_ARITY.get(cat[1])
                    if want is None and cat[1] in TYPES:
                        want = 1          # conversion i64(x)
                    if want is not None and nargs != want:
                        raise ParseError(
                            f"{cat[1]} arity {nargs} != {want}")
            elif (kind, word) == ("op", "["):
                if cat in ("num", "bool", "char"):
                    raise ParseError(f"index of {cat}")
                self.next()
                self.expr()
                self.expect_op("]")
                cat = "any"
            elif (kind, word) == ("op", "."):
                if cat in ("num", "bool", "char"):
                    raise ParseError(f"field of {cat}")
                self.next()
                self.expect_ident()               # field/variant
                cat = "any"
            elif (kind, word) == ("op", "?"):
                self.next()
                cat = "any"
            else:
                return
            if (kind, word) == ("op", "("):
                cat = "any"

    def pattern(self):
        kind, word = self.next()
        if kind in ("num", "str", "char") or \
                (kind, word) in (("kw", "true"), ("kw", "false")):
            return
        if (kind, word) == ("op", "-"):
            if self.next()[0] != "num":
                raise ParseError("pattern -num")
            return
        if kind == "ident":
            # variant name or binding (declares); Ok(v)/Circle(r)
            self.names.add(word)
            if self.accept_op("("):
                if not self.accept_op(")"):
                    while True:
                        self.pattern()
                        if self.accept_op(","):
                            continue
                        self.expect_op(")")
                        break
            elif self.accept_op("."):
                self.pattern()                    # Shape.Circle(r)
            return
        raise ParseError(f"pattern {word}")

    def atom(self):
        kind, word = self.next()                  # Incomplete at EOF
        if kind in ("num", "str", "char"):
            return kind
        if (kind, word) in (("kw", "true"), ("kw", "false")):
            return "bool"
        if (kind, word) == ("kw", "match"):
            self.expr()
            self.expect_op("{")
            while not self.accept_op("}"):
                self.pattern()
                self.expect_op("=>")
                if self.peek() == ("op", "{"):
                    self.block()
                else:
                    self.expr()
                self.accept_op(",")
            return "any"
        if (kind, word) == ("kw", "fn"):
            # closure: fn(params) [-> T] [!io] block; params may be
            # bare idents (context-typed shorthand)
            self.expect_op("(")
            if not self.accept_op(")"):
                while True:
                    self.expect_ident(declare=True)
                    if self.accept_op(":"):
                        self.type_()
                    if self.accept_op(","):
                        continue
                    self.expect_op(")")
                    break
            ret, ret_type, io = "unknown", None, False
            if self.accept_op("->"):
                self.accept_op("!")
                ret_type = self.type_()
                ret = "value"
            if self.accept_op("!"):
                if self.next()[1] != "io":
                    raise ParseError("expected io")
                io = True
            self.block((ret, ret_type, io))
            return "closure"
        if (kind, word) == ("op", "("):
            self.expr()
            self.expect_op(")")
            return "any"
        if (kind, word) == ("op", "["):
            if not self.accept_op("]"):
                while True:
                    self.expr()
                    if self.accept_op(","):
                        continue
                    self.expect_op("]")
                    break
            return "any"
        if kind == "ident":
            if word == "alloc" and self.peek() == ("op", "("):
                self.next()
                self.type_()
                self.expect_op(",")
                self.expr()
                self.expect_op(")")
                return "any"
            if word in self.structs and self.peek() == ("op", "{"):
                self.next()                       # struct literal
                if not self.accept_op("}"):
                    while True:
                        self.expect_ident()       # field name
                        self.expect_op(":")
                        self.expr()
                        if self.accept_op(","):
                            if self.accept_op("}"):
                                break
                            continue
                        self.expect_op("}")
                        break
                return "any"
            if word in ("io", "void") and word not in self.declared:
                raise ParseError(f"{word} is not a value")
            if word in IO_BUILTINS and word not in self.declared \
                    and not self.fn_io:
                raise ParseError(f"{word} requires !io")
            if word not in self.names and word not in self.types:
                raise ParseError(f"undeclared {word}")
            if (word in self.types or word in BUILTINS) and \
                    word not in self.declared:
                # conversion i64(x) / builtin print(x): bare type or
                # builtin name is not a value (fn values are declared
                # fns, which are in names but not types/builtins)
                nxt = self.peek()
                if nxt == (None, None):
                    raise Incomplete      # '(' may still arrive
                if nxt == ("op", ".") and word in self.types \
                        and word not in TYPES:
                    pass                  # Shape.Circle variant
                elif nxt != ("op", "("):
                    raise ParseError(f"bare {word}")
            return ("callable", word) if word in self.callables else "value"
        raise ParseError(f"expected expression got {word}")


def _completions(toks, names):
    """Candidate token lists replacing a partial final token."""
    kind, word = toks[-1]
    head = toks[:-1]
    out = []
    if kind in ("ident", "kw"):
        cands = [w for w in KEYWORDS if w.startswith(word)]
        cands += [w for w in names | TYPES if w.startswith(word)]
        out += [head + [("kw" if w in KEYWORDS else "ident", w)]
                for w in sorted(set(cands))]
        if word not in KEYWORDS:
            # generic new identifier being spelled (decl positions
            # accept it; use positions reject as undeclared)
            out.append(head + [("ident", word + "_v4new")])
    elif kind == "num":
        out.append(toks)                          # number as-is
        if word == "0":
            out.append(head + [("num", "0x1")])
    elif kind == "str":
        out.append(head + [("str", word + '"')])
    elif kind == "char":
        out.append(head + [("char", word + "a'")])
    elif kind == "op":
        out += [head + [("op", op)] for op in OPS + sorted(SINGLE)
                if op.startswith(word)]
        # NOTE: no // comment completion. Grammar-wise `void //c`
        # could continue `(x)` on the next line, but the generation
        # mask bans comments, so that completion is a dead end:
        # it let bare builtin/type pieces in (`void /`), then every
        # next piece was banned and decoding fell back unmasked.
    return out


def valid_prefix(text, names=None, structs=(), fn_names=()):
    """True iff text is a prefix of some program in the grammar."""
    if any(c in text for c in "\x00`$@"):
        return False
    try:
        toks, partial = lex(text)
    except ParseError:
        return False
    if partial == "comment":
        # inside // comment: valid iff code before it is
        code = text[:text.rfind("//")]
        return valid_prefix(code, names, structs, fn_names)
    if names is None:
        names = declared_names(text)
        fn_names = re.findall(r"\bfn\s+([A-Za-z_]\w*)", text)
        structs = re.findall(r"\bstruct\s+([A-Za-z_]\w*)", text)
    variants = _completions(toks, names) if partial and toks \
        else [toks]
    for cand in variants:
        p = Parser(cand, names, structs, fn_names)
        try:
            p.program()
            if p.i == len(cand):
                return True
        except Incomplete:
            return True
        except ParseError:
            continue
    return False


def _scan_state(text):
    """(in_str, in_com, str_len) at end of text."""
    in_str = in_com = esc = False
    str_len = 0
    i = 0
    while i < len(text):
        c = text[i]
        if in_com:
            if c == "\n":
                in_com = False
        elif in_str:
            str_len += 1
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str, str_len = False, 0
        elif c == '"':
            in_str, str_len = True, 0
        elif text.startswith("//", i):
            in_com = True
            i += 1
        i += 1
    return in_str, in_com, str_len


def _starts_comment(prefix, piece):
    """True if appending piece enters a // comment (outside string).
    Generation mask bans new comments: the model uses them as an
    escape hatch (anything goes until newline, closers swallowed,
    never balances) and comments never help compile rate. The
    grammar itself still accepts comments (corpus prefixes)."""
    in_str, in_com, _ = _scan_state(prefix)
    if in_com:
        return False
    if not in_str and prefix.rstrip().endswith("/") and \
            not prefix.rstrip().endswith("//") and \
            piece.lstrip().startswith("/") and \
            prefix.rstrip()[-1:] == "/" and \
            len(prefix) - len(prefix.rstrip()) == 0 and \
            piece[:1] == "/":
        return True                       # '/' + '/' across pieces
    esc = False
    i = 0
    while i < len(piece):
        c = piece[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif piece.startswith("//", i):
            return True
        i += 1
    return False


@lru_cache(maxsize=4096)
def _piece_names(piece):
    return frozenset(declared_names(piece))


@lru_cache(maxsize=4096)
def _piece_structs(piece):
    return frozenset(re.findall(r"\bstruct\s+([A-Za-z_]\w*)",
                                 piece))


@lru_cache(maxsize=4096)
def _piece_fn_names(piece):
    return frozenset(re.findall(r"\bfn\s+([A-Za-z_]\w*)", piece))


def grammar_mask_v4(prefix, bpe):
    """bool[vocab]: pieces whose append keeps prefix a valid Tok
    program prefix. Falls back to v3 if prefix itself is invalid
    (don't freeze decoding). FIM specials / doc-sep banned."""
    from cycle6 import DOC_SEP, MID, PRE, SUF
    if not valid_prefix(prefix):
        from cycle7_prep import grammar_mask_v3
        return grammar_mask_v3(prefix, bpe)
    in_str, in_com, str_len = _scan_state(prefix)
    names = declared_names(prefix)
    structs = set(re.findall(r"\bstruct\s+([A-Za-z_]\w*)", prefix))
    fn_names = set(re.findall(r"\bfn\s+([A-Za-z_]\w*)", prefix))
    ok = np.zeros(bpe.vocab, dtype=bool)
    for i in range(bpe.vocab):
        piece = bpe.tokens[i]
        if i in (PRE, SUF, MID, DOC_SEP):
            continue
        if any(c in piece for c in "\x00`$@"):
            continue
        if in_com and "\n" not in piece:
            continue                      # must exit the comment
        if _starts_comment(prefix, piece):
            continue                      # no new comments
        if in_str and str_len > 24 and '"' not in piece:
            continue                      # string escape hatch cap
        ok[i] = valid_prefix(prefix + piece,
                             names | _piece_names(piece),
                             structs | _piece_structs(piece),
                             fn_names | _piece_fn_names(piece))
    return ok
