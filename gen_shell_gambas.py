"""Shell + Gambas corpora for ladder specialists.

Shell (micro 128k): our own repo scripts (bash -n verified) +
240 synthetic templates (bash -n verified; shellcheck not in
sandbox) + HF shell slice streamed from Magicoder/CodeFeedback
(lang=shell/bash, filtered/deduped, raw not kept).
Gambas (small 512k): 240 synthetic pattern programs grounded in
Gambas docs idioms (Form_Open, Button_Click, Dim As, For/Next,
Select Case, arrays, GridView...).  No Gambas compiler exists in
the sandbox, so these are pattern-verified by construction, NOT
compiler-verified -- stated honestly in the corpus README.

Blocks: <sh> / <gambas>, every 10th held out by trainers.
"""
import collections, glob, json, os, random, re, subprocess, sys

from stream_train import (DATASETS, fetch_page, filter_reason,
                          format_row, norm_hash)

NAMES = ["alpha", "beta", "gamma", "delta", "omega", "nova", "echo",
         "flux", "orbit", "pixel", "quartz", "raven", "solar", "tango",
         "umbra", "velvet", "willow", "xenon", "yonder", "zephyr"]

# ---------------------------------------------------------------- shell
def sh_families(r, n):
    a, b = r.randint(2, 90), r.randint(2, 20)
    return [
        f"""#!/bin/sh
# count files in a directory
count_{n}() {{
  dir="$1"
  total=0
  for f in "$dir"/*; do
    [ -f "$f" ] && total=$((total + 1))
  done
  echo "$total"
}}
count_{n} "${{1:-.}}"
""",
        f"""#!/bin/bash
set -euo pipefail
name_{n}="${{1:-world}}"
if [ -z "$name_{n}" ]; then
  echo "usage: $0 NAME" >&2
  exit 1
fi
echo "hello $name_{n}"
for i in $(seq 1 {b}); do
  echo "step $i of {b}"
done
""",
        f"""#!/bin/sh
# sum numbers from stdin
total=0
while read -r line; do
  case "$line" in
    ''|*[!0-9-]*) continue ;;
  esac
  total=$((total + line))
done
echo "total=$total"
""",
        f"""#!/bin/bash
set -eu
src_{n}="${{1:-src}}"
dst_{n}="${{2:-backup}}"
mkdir -p "$dst_{n}"
for f in "$src_{n}"/*.txt; do
  [ -e "$f" ] || continue
  cp "$f" "$dst_{n}/$(basename "$f")"
  echo "copied $f"
done
""",
        f"""#!/bin/sh
check_{n}() {{
  if command -v "$1" >/dev/null 2>&1; then
    echo "$1 found: $(command -v "$1")"
  else
    echo "$1 missing" >&2
    return 1
  fi
}}
check_{n} git
check_{n} python3
""",
        f"""#!/bin/bash
limit={a}
i=0
while [ "$i" -lt "$limit" ]; do
  i=$((i + {b}))
  if [ $((i % 2)) -eq 0 ]; then
    echo "$i even"
  else
    echo "$i odd"
  fi
done
""",
        f"""#!/bin/sh
# print largest file in a directory
dir="${{1:-.}}"
largest=""
size=0
for f in "$dir"/*; do
  [ -f "$f" ] || continue
  s=$(wc -c < "$f")
  if [ "$s" -gt "$size" ]; then
    size=$s
    largest=$f
  fi
done
echo "$largest $size"
""",
        f"""#!/bin/bash
set -euo pipefail
trap 'echo interrupted >&2; exit 130' INT
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
echo "working in $work"
date > "$work/stamp.txt"
cat "$work/stamp.txt"
""",
        f"""#!/bin/sh
usage() {{ echo "usage: $0 [-v] FILE" >&2; exit 2; }}
verbose=0
while getopts "v" opt; do
  case "$opt" in
    v) verbose=1 ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
[ $# -eq 1 ] || usage
[ "$verbose" -eq 1 ] && echo "reading $1"
wc -l "$1"
""",
        f"""#!/bin/bash
# retry a command
attempts={b}
n=1
while [ "$n" -le "$attempts" ]; do
  if "$@"; then
    echo "ok on attempt $n"
    exit 0
  fi
  echo "attempt $n failed" >&2
  n=$((n + 1))
  sleep 1
done
exit 1
""",
        f"""#!/bin/sh
for ext in txt md log; do
  count=$(find . -maxdepth 2 -name "*.$ext" | wc -l)
  echo "$ext $count"
done
""",
        f"""#!/bin/bash
set -eu
build_{n}() {{
  echo "building $1"
  mkdir -p "build/$1"
  touch "build/$1/done"
}}
for target in alpha beta gamma; do
  build_{n} "$target"
done
ls build
""",
    ]


def bash_ok(src):
    r = subprocess.run(["bash", "-n"], input=src, capture_output=True,
                       text=True, timeout=10)
    return r.returncode == 0


def our_scripts():
    roots = ["../tok-lang", "../tok-tools", "../tok-js", "../tok-ui",
             "../tok-native-ide", "../infektedpc/pluto",
             "../infektedpc/RustyIDE", "../infektedpc/rustv",
             "../pluto-android", "../android-viewer", "."]
    blocks, seen = [], set()
    for root in roots:
        for path in sorted(glob.glob(root + "/**/*.sh", recursive=True)):
            if "/target/" in path or "/node_modules/" in path:
                continue
            try:
                src = open(path, errors="ignore").read()
            except OSError:
                continue
            if len(src) < 80 or len(src) > 12000:
                continue
            h = norm_hash(src)
            if h in seen or not bash_ok(src):
                continue
            seen.add(h)
            blocks.append((path.replace("../", ""), src))
    return blocks


def hf_shell(want=240):
    """Stream Magicoder/CodeFeedback, keep lang shell/bash only."""
    out, seen = [], set()
    stats = collections.Counter()
    for name in ("magicoder", "codefeedback"):
        spec = DATASETS[name]
        offset = 2800
        while len(out) < want and offset < 60000:
            rows = fetch_page(spec, offset, 100)
            if not rows:
                break
            for row in rows:
                stats["scanned"] += 1
                fmt = format_row(spec, row)
                if not fmt:
                    continue
                q, a, lang = fmt
                if lang not in ("shell", "bash", "sh"):
                    continue
                stats["shell_rows"] += 1
                # extract code fence if present
                m = re.search(r"```(?:bash|sh|shell)?\n(.*?)```", a, re.S)
                code = m.group(1) if m else a
                if len(code) < 80 or len(code) > 6000:
                    continue
                if filter_reason(q, code, "bash"):
                    continue
                h = norm_hash(code)
                if h in seen:
                    continue
                seen.add(h)
                out.append((f"hf/{name}", code if code.startswith("#!")
                            else "#!/bin/bash\n" + code))
                if len(out) >= want:
                    break
            offset += len(rows)
    print("hf shell", dict(stats), "kept", len(out))
    return out


def build_shell():
    synth = []
    for fi in range(12):
        for vi, n in enumerate(NAMES):
            r = random.Random(777000 + fi * 1000 + vi)
            src = sh_families(r, n)[fi]
            synth.append((f"synthetic/{fi}_{n}", src))
    verified = [(n, s) for n, s in synth if bash_ok(s)]
    print(f"shell synthetic {len(verified)}/{len(synth)} bash -n verified")
    ours = our_scripts()
    print(f"our scripts {len(ours)} bash -n verified")
    hf = hf_shell()
    hf_verified = [(n, s) for n, s in hf if bash_ok(s)]
    print(f"hf shell {len(hf_verified)}/{len(hf)} bash -n verified")
    blocks = ([(f"ours/{n}", s) for n, s in ours] + verified + hf_verified)
    os.makedirs("corpus-shell", exist_ok=True)
    text = "".join(f"<sh>\n# {n}\n{s if s.endswith(chr(10)) else s + chr(10)}"
                   for n, s in blocks)
    open("corpus-shell/corpus_shell.txt", "w").write(text)
    open("corpus-shell/README.md", "w").write(f"""# Shell corpus (micro specialist)

- Our repo scripts: {len(ours)} files, `bash -n` verified.
- Synthetic templates: {len(verified)}/{len(synth)} `bash -n` verified
  (12 families x 20 variants; shellcheck not available in sandbox).
- HF shell slice: {len(hf_verified)} programs streamed from
  Magicoder (MIT) / CodeFeedback (Apache-2.0) lang=shell/bash,
  filtered/deduped, `bash -n` verified, raw rows not kept.
- Total {len(blocks)} blocks, {len(text)} chars. Every 10th held out.
""")
    print(f"shell corpus {len(blocks)} blocks {len(text)} chars")
    return blocks


# ---------------------------------------------------------------- gambas
def gambas_families(r, n):
    a, b = r.randint(2, 90), r.randint(2, 20)
    cap = n.capitalize()
    return [
        f"""' {cap} form
Public Sub Form_Open()
  Me.Title = "{cap}"
  Label1.Text = "Ready"
  TextBox1.Text = ""
End

Public Sub Button1_Click()
  Dim s As String
  s = Trim(TextBox1.Text)
  If s = "" Then
    Message.Info("Type something first")
  Else
    Label1.Text = "Hello " & s
  Endif
End
""",
        f"""Public Function Total{cap}(Limit As Integer) As Integer
  Dim i, Sum As Integer
  For i = 1 To Limit
    Sum += i
  Next
  Return Sum
End

Public Sub Form_Open()
  Print Total{cap}({a})
End
""",
        f"""Public Sub Form_Open()
  Dim Names As New String[]
  Dim i As Integer
  Names.Add("alpha")
  Names.Add("beta")
  Names.Add("{n}")
  Names.Sort()
  For i = 0 To Names.Max
    ListBox1.Add(Names[i])
  Next
End

Public Sub ListBox1_Click()
  Label1.Text = ListBox1.Text
End
""",
        f"""Public Sub Button1_Click()
  Dim x As Integer
  x = Val(TextBox1.Text)
  Select Case x
    Case 0
      Label1.Text = "zero"
    Case 1 To {b}
      Label1.Text = "small"
    Case Else
      Label1.Text = "big"
  End Select
End
""",
        f"""Public Sub Form_Open()
  Dim i, j As Integer
  GridView1.Rows.Count = {b}
  GridView1.Columns.Count = 3
  For i = 0 To GridView1.Rows.Max
    For j = 0 To GridView1.Columns.Max
      GridView1[i, j].Text = Str(i * 3 + j)
    Next
  Next
End

Public Sub GridView1_Click()
  Label1.Text = GridView1.Current.Text
End
""",
        f"""Private Count As Integer

Public Sub Form_Open()
  Count = 0
  Timer1.Delay = 1000
  Timer1.Start
End

Public Sub Timer1_Timer()
  Count += 1
  Label1.Text = Str(Count)
  If Count >= {b} Then Timer1.Stop
End
""",
        f"""Public Function Area{cap}(W As Float, H As Float) As Float
  Return W * H
End

Public Sub Button1_Click()
  Dim w, h As Float
  w = Val(TextBox1.Text)
  h = Val(TextBox2.Text)
  Label1.Text = Format(Area{cap}(w, h), "0.00")
End
""",
        f"""Public Sub Form_Open()
  Dim Lines As New String[]
  Dim s As String
  If Exist(User.Home & "/notes.txt") Then
    s = File.Load(User.Home & "/notes.txt")
    Lines = Split(s, "\\n")
    Label1.Text = Str(Lines.Count) & " lines"
  Else
    Label1.Text = "no notes yet"
  Endif
End
""",
        f"""Public Sub Button1_Click()
  Dim i, Total As Integer
  Dim Values As New Integer[]
  For i = 1 To {a}
    Values.Add(i * i)
  Next
  For Each i In Values
    Total += i
  Next
  Message.Info("Total is " & Str(Total))
End
""",
        f"""' {cap} designer-style form code
Public Sub Form_Open()
  With Button1
    .Text = "Run {n}"
    .X = 16
    .Y = 16
    .Width = 120
    .Height = 32
  End With
  With Label1
    .Text = "waiting"
    .X = 16
    .Y = 64
  End With
End

Public Sub Button1_Click()
  Label1.Text = "running {n}"
End
""",
        f"""Public Function Grade{cap}(Score As Integer) As String
  If Score >= 90 Then Return "A"
  If Score >= 80 Then Return "B"
  If Score >= 70 Then Return "C"
  If Score >= 60 Then Return "D"
  Return "F"
End

Public Sub Form_Open()
  Print Grade{cap}({a})
End
""",
        f"""Public Sub Form_Open()
  Dim s As String
  s = "{n} gambas basic"
  Print Upper(s)
  Print Len(s)
  Print Left(s, {b})
  Print Replace(s, "basic", "BASIC")
End
""",
    ]


def build_gambas():
    blocks = []
    for fi in range(12):
        for vi, n in enumerate(NAMES):
            r = random.Random(888000 + fi * 1000 + vi)
            blocks.append((f"synthetic/{fi}_{n}", gambas_families(r, n)[fi]))
    os.makedirs("corpus-gambas", exist_ok=True)
    text = "".join(f"<gambas>\n' {n}\n{s}" for n, s in blocks)
    open("corpus-gambas/corpus_gambas.txt", "w").write(text)
    open("corpus-gambas/README.md", "w").write(f"""# Gambas corpus (small specialist)

{len(blocks)} synthetic pattern programs (12 families x 20 variants),
{len(text)} chars, grounded in Gambas documentation idioms
(Form_Open / Button_Click event handlers, Dim As, For/Next,
If/Endif, Select Case, String[]/Integer[] arrays, GridView,
Timer, Message.Info, File.Load). Sources consulted 2026-12-19:
gambaswiki.org and Wikibooks "Programming Gambas from Zip".
No Gambas compiler exists in the sandbox, so programs are
pattern-verified by construction, NOT compiler-verified.
Every 10th block held out.

RustyIDE relevance: RustyIDE targets Gambas designer/tools parity
(FMain.form designer + FMain.class code pane); a Gambas-fluent
small model is the codegen/completion seed for that lane.
""")
    print(f"gambas corpus {len(blocks)} blocks {len(text)} chars")
    return blocks


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("shell", "both"):
        build_shell()
    if which in ("gambas", "both"):
        build_gambas()
