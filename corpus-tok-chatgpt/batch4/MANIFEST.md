# ChatGPT batch 4 manifest (ids 151-200)

Relayed by Erin 2026-12-21 as `tok_batch_004.zip` plus separate
`manifest.json` / `manifest.csv` / `README.md` uploads — all three
byte-identical to the copies inside the zip. Expected stdout/exit
live in `manifest.json` (`{batch, programs}` with `id` fields; csv
agrees exactly); `run_all.py` reads it. ChatGPT's own README (kept
as `README-chatgpt.md`) honestly notes the outputs were reasoned
from SPEC.md + llms.txt, not compiled. One manifest expected
output was corrected after verification (167) and two programs
were fixed in place (157, 199; see `VERIFICATION.md`).

| ID | Filename | Title | Expected stdout |
|---|---|---|---|
| 151 | 151.tok | Count set bits by repeated division | `4\n` |
| 152 | 152.tok | Find the first power of two above a threshold | `128\n` |
| 153 | 153.tok | Compute integer square root by binary search | `9\n` |
| 154 | 154.tok | Euclidean remainder normalization | `3\n` |
| 155 | 155.tok | Count divisors | `9\n` |
| 156 | 156.tok | Check perfect number | `perfect\n` |
| 157 | 157.tok | Find amicable pair sum | `amicable\n` |
| 158 | 158.tok | Generate multiplication table row | `7 14 21 28 35 42 49 56 63 70 \n` |
| 159 | 159.tok | Sum of squares | `55\n` |
| 160 | 160.tok | Sum of odd numbers in interval | `100\n` |
| 161 | 161.tok | Count trailing zero bits | `3\n` |
| 162 | 162.tok | Extract byte-sized hexadecimal nibbles | `10 15\n` |
| 163 | 163.tok | Rotate a 8-bit value left by two | `54\n` |
| 164 | 164.tok | Compute population parity | `even\n` |
| 165 | 165.tok | Interleave two integer sequences | `12 34 56 \n` |
| 166 | 166.tok | Find longest nondecreasing prefix | `3\n` |
| 167 | 167.tok | Count local maxima | `3\n` |
| 168 | 168.tok | Find first index of target | `1\n` |
| 169 | 169.tok | Count distinct adjacent transitions | `3\n` |
| 170 | 170.tok | Find minimum absolute difference | `3\n` |
| 171 | 171.tok | Compute weighted checksum | `46\n` |
| 172 | 172.tok | Find median of five values by sorting | `5\n` |
| 173 | 173.tok | Compute array range | `22\n` |
| 174 | 174.tok | Count values in a closed interval | `4\n` |
| 175 | 175.tok | Find index of minimum value | `3\n` |
| 176 | 176.tok | Compute prefix maximums | `4 4 9 9 9 \n` |
| 177 | 177.tok | Count pairs with equal values | `4\n` |
| 178 | 178.tok | Find majority candidate and verify | `3\n` |
| 179 | 179.tok | Calculate matrix main diagonal sum | `13\n` |
| 180 | 180.tok | Calculate matrix anti-diagonal sum | `19\n` |
| 181 | 181.tok | Transpose a 2 by 3 matrix | `1 4 2 5 3 6 \n` |
| 182 | 182.tok | Compute row sums of a matrix | `6 15 \n` |
| 183 | 183.tok | Compute column sums of a matrix | `5 7 9 \n` |
| 184 | 184.tok | Check whether a matrix is symmetric | `symmetric\n` |
| 185 | 185.tok | Compute triangular number iteratively | `325\n` |
| 186 | 186.tok | Compute binomial coefficient | `15\n` |
| 187 | 187.tok | Count ways with one or two steps | `34\n` |
| 188 | 188.tok | Compute digital root | `2\n` |
| 189 | 189.tok | Check whether number is a power of three | `yes\n` |
| 190 | 190.tok | Find greatest power of three not exceeding limit | `243\n` |
| 191 | 191.tok | Compute integer exponentiation by squaring | `243\n` |
| 192 | 192.tok | Compute gcd of a list | `42\n` |
| 193 | 193.tok | Find least common multiple | `90\n` |
| 194 | 194.tok | Count primes up to a limit | `10\n` |
| 195 | 195.tok | Find next prime after a value | `31\n` |
| 196 | 196.tok | Count vowels in lowercase ASCII text | `5\n` |
| 197 | 197.tok | Count words separated by spaces | `3\n` |
| 198 | 198.tok | Check whether ASCII text is all digits | `digits\n` |
| 199 | 199.tok | Compute string byte checksum | `302\n` |
| 200 | 200.tok | Convert lowercase ASCII to uppercase | `84 79 75 \n` |
