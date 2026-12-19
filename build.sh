#!/bin/sh
# Build tok-ai-mini v1 + v2. Needs tok-lang sibling (../tok-lang) or TOKC set.
set -e
TOKC=${TOKC:-../tok-lang/tokc.py}
python3 "$TOKC" tok_ai_mini.tok --target x86_64 --exe -o tok_ai_mini
python3 "$TOKC" tok_ai_mini_v2.tok --target x86_64 --exe -o tok_ai_mini_v2
echo "built ./tok_ai_mini.elf ./tok_ai_mini_v2.elf"
echo "run v2: ./tok_ai_mini_v2.elf weights2.bin \"<python>\" 80 0.8 7"
