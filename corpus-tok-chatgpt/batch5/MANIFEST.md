# ChatGPT batch 5 manifest (ids 201-250)

Relayed by Erin 2026-12-21 as `tok_batch_005.zip` plus separate
`manifest.json` / `manifest.csv` / `README.md` uploads — all three
byte-identical to the copies inside the zip. Expected stdout/exit
live in `manifest.json` (bare list with `program` fields; csv
agrees exactly); `run_all.py` reads it. ChatGPT's own README (kept
as `README-chatgpt.md`) honestly notes the outputs were reasoned
from the supplied Tok documentation, not compiled. Every program
was fixed in place after verification (missing `print("\n")` —
see `VERIFICATION.md`) and one manifest expected output was
corrected (230).

| ID | Filename | Title | Expected stdout |
|---|---|---|---|
| 201 | 201.tok | Count positive, negative, and zero values | `3\n3\n2\n` |
| 202 | 202.tok | Count values in an inclusive interval | `4\n` |
| 203 | 203.tok | Find the first index matching a target | `1\n` |
| 204 | 204.tok | Find the last index matching a target | `5\n` |
| 205 | 205.tok | Count adjacent equal pairs | `4\n` |
| 206 | 206.tok | Check whether an array is a palindrome | `true\n` |
| 207 | 207.tok | Find the longest nondecreasing prefix length | `4\n` |
| 208 | 208.tok | Count distinct values in a small array | `4\n` |
| 209 | 209.tok | Find the smallest positive missing value in 1 through n | `3\n` |
| 210 | 210.tok | Count inversions in a short array | `4\n` |
| 211 | 211.tok | Compute the product of even-indexed elements | `24\n` |
| 212 | 212.tok | Compute the sum of odd-indexed elements | `24\n` |
| 213 | 213.tok | Interleave two equal-length arrays | `1\n2\n3\n4\n5\n6\n` |
| 214 | 214.tok | Zip two arrays by addition | `4\n7\n10\n13\n` |
| 215 | 215.tok | Compute elementwise absolute differences | `5\n5\n0\n8\n` |
| 216 | 216.tok | Build a running product array | `2\n6\n6\n24\n48\n` |
| 217 | 217.tok | Build a difference array | `4\n5\n-2\n5\n-2\n` |
| 218 | 218.tok | Find the maximum adjacent sum | `11\n` |
| 219 | 219.tok | Find the minimum adjacent absolute difference | `1\n` |
| 220 | 220.tok | Generate a multiplication table row | `7\n14\n21\n28\n35\n` |
| 221 | 221.tok | Count divisors of a number | `8\n` |
| 222 | 222.tok | Sum proper divisors | `28\n` |
| 223 | 223.tok | Test whether a number is perfect | `true\n` |
| 224 | 224.tok | Find the smallest divisor greater than one | `7\n` |
| 225 | 225.tok | Compute least common multiple using gcd | `90\n` |
| 226 | 226.tok | Count set bits in a nonnegative integer | `4\n` |
| 227 | 227.tok | Extract the low four bits | `13\n` |
| 228 | 228.tok | Test whether a number is a power of two | `true\n` |
| 229 | 229.tok | Pack four small values into one integer | `51539\n3\n5\n9\n12\n` |
| 230 | 230.tok | Compute a simple rolling checksum | `956\n` |
| 231 | 231.tok | Generate the first ten square numbers | `1\n4\n9\n16\n25\n36\n49\n64\n81\n100\n` |
| 232 | 232.tok | Generate triangular numbers through n equals six | `1\n3\n6\n10\n15\n21\n` |
| 233 | 233.tok | Count lattice points on a small rectangle boundary | `14\n` |
| 234 | 234.tok | Enumerate ordered pairs with a fixed sum | `6\n` |
| 235 | 235.tok | Count triples with strictly increasing values | `10\n` |
| 236 | 236.tok | Compute binomial coefficient n choose two | `36\n` |
| 237 | 237.tok | Compute binomial coefficient n choose three | `56\n` |
| 238 | 238.tok | Find the number of two-digit numbers with digit sum nine | `9\n` |
| 239 | 239.tok | Reverse the digits of a three-digit number | `704\n` |
| 240 | 240.tok | Check whether a number contains a chosen digit | `true\n` |
| 241 | 241.tok | Count occurrences of a digit | `3\n` |
| 242 | 242.tok | Compute digital root by repeated digit sums | `2\n` |
| 243 | 243.tok | Convert a small integer to binary digits in reverse order | `1\n0\n1\n1\n` |
| 244 | 244.tok | Evaluate a piecewise integer function | `14\n` |
| 245 | 245.tok | Clamp values into the range zero through ten | `0\n0\n6\n10\n10\n` |
| 246 | 246.tok | Use a struct to accumulate a rectangle's dimensions | `28\n` |
| 247 | 247.tok | Use an enum to represent a simple traffic signal | `5\n` |
| 248 | 248.tok | Apply a captured multiplier closure | `42\n` |
| 249 | 249.tok | Compose two simple integer functions | `18\n` |
| 250 | 250.tok | Use a global counter across function calls | `1\n2\n3\n` |
