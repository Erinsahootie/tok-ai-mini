# Tok program batch 001

50 self-contained `.tok` programs, numbered 01–50.

- Each program defines `fn main() !io`.
- Expected stdout is recorded in `manifest.json` and `manifest.csv`.
- Expected exit code: 0 for every program.
- Default execution assumption: x86-64 Linux.

**Validation note:** expected outputs are reasoned from the supplied `SPEC.md` and `llms.txt`; these programs were not compiled or run against `tokc.py` in this session. In particular, closure syntax and stage-2 math builtins should be compiler-tested before treating this batch as a verified regression suite.

Compile an individual file with:

```sh
python3 tokc.py 01_hello.tok --target x86_64 --exe -o 01_hello.elf
./01_hello.elf
```
