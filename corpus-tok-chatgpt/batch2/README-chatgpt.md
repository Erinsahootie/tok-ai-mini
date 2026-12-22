# Tok batch 002 — programs 051–100

50 self-contained `.tok` source files. Each program has a `fn main() !io` entry point,
expected stdout, and expected exit code 0 in `manifest.json` and `manifest.csv`.

The examples are based on the supplied Tok `SPEC.md` and `llms.txt`, including the
implemented subset constraints. Expected outputs are reasoned from the source; they
have **not** been run through `tokc.py` in this environment and are not claimed as
compiler-verified. Some programs use allocation, closures, structs, enums, and byte
slice operations as documented in those sources.
