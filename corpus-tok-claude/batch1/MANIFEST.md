# Tok batch 1: 100 programs (UNVERIFIED: not yet compiled)

Written against SPEC.md only. Expected stdout computed independently in Python.

| id | category | feature | file | targets | expected |
|---|---|---|---|---|---|
| 001 | arith | i64 overflow wraps | `programs/001_wrap_max.tok` | all | `-9223372036854775808\n` |
| 002 | arith | truncating division, % takes dividend sign | `programs/002_div_mod_signs.tok` | all | `-3 -1 -3 1\n` |
| 003 | arith | u8 compound assignment wraps | `programs/003_u8_wrap.tok` | all | `44\n` |
| 004 | arith | shift count masked to 6 bits | `programs/004_shift_mask.tok` | all | `1 2\n` |
| 005 | arith | arithmetic >> and masked count | `programs/005_arith_shift.tok` | all | `-4 -1\n` |
| 006 | arith | x & -x and x & (x-1) | `programs/006_lowbit.tok` | all | `4 8\n` |
| 007 | arith | hex and underscore literals | `programs/007_hex_underscore.tok` | all | `66535\n` |
| 008 | arith | i32 addition wraps | `programs/008_i32_wrap.tok` | all | `-294967296\n` |
| 009 | arith | Rust-like precedence for & and << | `programs/009_precedence.tok` | all | `zero 8\n` |
| 010 | arith | xor swap with compound ^= | `programs/010_xor_swap.tok` | all | `9 5\n` |
| 011 | arith | integer square root by loop | `programs/011_isqrt.tok` | all | `1000 9\n` |
| 012 | arith | loop sum vs closed form | `programs/012_sum_formula.tok` | all | `5050 5050\n` |
| 013 | slice | max of a slice | `programs/013_max.tok` | all | `9\n` |
| 014 | slice | prefix sums into alloc'd slice | `programs/014_prefix_sums.tok` | all | `1 3 6 10 15 \n` |
| 015 | slice | in-place bubble sort | `programs/015_bubble_sort.tok` | all | `1 2 5 5 6 9 \n` |
| 016 | slice | binary search hit and miss | `programs/016_binary_search.tok` | all | `3 -1\n` |
| 017 | slice | integer dot product | `programs/017_dot_int.tok` | all | `32\n` |
| 018 | slice | insertion sort descending with && guard | `programs/018_insertion_desc.tok` | all | `4 3 2 1 \n` |
| 019 | slice | rotate left via modulo indexing | `programs/019_rotate.tok` | all | `3 4 5 1 2 \n` |
| 020 | slice | count distinct in sorted slice | `programs/020_distinct_sorted.tok` | all | `4\n` |
| 021 | slice | sub() view and len | `programs/021_sub_view.tok` | all | `12 3\n` |
| 022 | slice | flat 3x3 matrix diagonals | `programs/022_matrix_diag.tok` | all | `15 15\n` |
| 023 | slice | two-pointer pair sum, early ret in void fn | `programs/023_two_pointer.tok` | all | `4 11\n` |
| 024 | slice | merge two sorted slices | `programs/024_merge_sorted.tok` | all | `1 2 3 4 7 9 \n` |
| 025 | slice | fold gcd over a slice | `programs/025_gcd_fold.tok` | all | `6\n` |
| 026 | string | len of string literal | `programs/026_len_literal.tok` | all | `11\n` |
| 027 | string | map ASCII lower to upper | `programs/027_uppercase.tok` | all | `TOK-LANG 42\n` |
| 028 | string | palindrome check returning bool | `programs/028_palindrome.tok` | all | `yes no\n` |
| 029 | string | sum digit characters | `programs/029_digit_sum.tok` | all | `14\n` |
| 030 | string | parse signed decimal | `programs/030_atoi.tok` | all | `592\n` |
| 031 | string | integer to decimal string via sub() | `programs/031_itoa.tok` | all | `90210\n` |
| 032 | string | caesar shift on lowercase | `programs/032_caesar.tok` | all | `defabc\n` |
| 033 | string | word count with in-word flag | `programs/033_word_count.tok` | all | `4\n` |
| 034 | string | naive substring search | `programs/034_substring_find.tok` | all | `4 -1\n` |
| 035 | string | run-length encode into buffer | `programs/035_rle.tok` | all | `a3b1c2d4\n` |
| 036 | string | frequency table with indexed += | `programs/036_letter_freq.tok` | all | `3 1 2\n` |
| 037 | struct | assignment copies a struct | `programs/037_copy_semantics.tok` | all | `3 10\n` |
| 038 | struct | struct params, squared distance | `programs/038_dist2.tok` | all | `25\n` |
| 039 | struct | nested structs by value | `programs/039_nested_rect.tok` | all | `12\n` |
| 040 | struct | array literal of structs, for-in copy | `programs/040_struct_slice_literal.tok` | all | `44\n` |
| 041 | struct | struct returned in two registers | `programs/041_return_struct.tok` | all | `2 3\n` |
| 042 | struct | struct with a slice field | `programs/042_slice_field.tok` | all | `6\n` |
| 043 | struct | alloc struct slice, assign through xs[i].f | `programs/043_alloc_struct_elem.tok` | all | `99\n` |
| 044 | struct | 24-byte struct by hidden pointer and sret | `programs/044_big_struct_sret.tok` | all | `60\n` |
| 045 | enum | payload-free enum cycle | `programs/045_traffic_light.tok` | all | `0:1 1:2 2:0 3:1 \n` |
| 046 | enum | enum with struct and scalar payloads | `programs/046_op_eval.tok` | all | `7 30 -9\n` |
| 047 | enum | match with _ arm | `programs/047_wildcard_arm.tok` | all | `2\n` |
| 048 | enum | option-like enum from a search | `programs/048_maybe.tok` | all | `6 -1\n` |
| 049 | enum | slice of enums, summed areas | `programs/049_shape_slice.tok` | all | `14\n` |
| 050 | enum | statement match over a token stream | `programs/050_token_eval.tok` | all | `12\n` |
| 051 | enum | enum with struct payload, empty arm | `programs/051_robot_cmds.tok` | all | `1 7\n` |
| 052 | enum | match expression to table values | `programs/052_coins.tok` | all | `46\n` |
| 053 | error | ? propagation across two calls | `programs/053_digit_pair.tok` | all | `47 1\n` |
| 054 | error | bounds-checked getter returning !i64 | `programs/054_safe_get.tok` | all | `60 2\n` |
| 055 | error | distinct error codes per rule | `programs/055_validate_codes.tok` | all | `10 50 20 \n` |
| 056 | error | ? exits early; global counts stages run | `programs/056_pipeline_short_circuit.tok` | all | `5 5 5\n` |
| 057 | error | tryreadfile on a missing file | `programs/057_tryreadfile_missing.tok` | x86_64/windows/macos (needs a filesystem) | `err 1\n` |
| 058 | error | !bool with parity | `programs/058_result_bool.tok` | all | `even odd err3 \n` |
| 059 | error | error code to message table | `programs/059_code_names.tok` | all | `enoent eperm eother \n` |
| 060 | error | !f64 with sqrt | `programs/060_result_f64.tok` | all | `4.0 1 \n` |
| 061 | float | f64 multiply, literal formatting | `programs/061_circle_area.tok` | all | `12.56636\n` |
| 062 | float | mean of an f64 slice | `programs/062_mean.tok` | all | `3.0\n` |
| 063 | float | f64<->i64 conversions truncate toward zero | `programs/063_conversions.tok` | all | `7 -7 2.5\n` |
| 064 | float | floor/ceil/round (half-to-even) | `programs/064_rounding.tok` | all | `2.0 3.0 2.0 4.0\n` |
| 065 | float | f64(i) accumulation | `programs/065_int_sum_as_float.tok` | all | `45.0\n` |
| 066 | float | fmin, fmax, fabs | `programs/066_min_max_abs.tok` | all | `1.5 -2.5 2.5\n` |
| 067 | float | repeated f64 multiply | `programs/067_interest.tok` | all | `1210.0\n` |
| 068 | float | float comparison as loop condition | `programs/068_harmonic.tok` | all | `4\n` |
| 069 | float | f64 dot product, order preserved | `programs/069_dot_f64.tok` | all | `7.0\n` |
| 070 | arena | arena_mark returns to the mark after reset | `programs/070_mark_reset_same.tok` | all | `same 4\n` |
| 071 | arena | allocations are 16-byte aligned | `programs/071_alloc_alignment.tok` | all | `16 7\n` |
| 072 | arena | per-call scratch with mark/reset | `programs/072_scratch_in_loop.tok` | all | `1785\n` |
| 073 | arena | assign whole structs into slice elements | `programs/073_struct_slice_fill.tok` | all | `14\n` |
| 074 | module | use "file.tok" brings declarations into scope | `modules/074_include_math/main.tok` | all | `144\n` |
| 075 | module | diamond imports include shared file once | `modules/075_diamond_include/main.tok` | all | `83\n` |
| 076 | module | a global in an included file is shared state | `modules/076_shared_global/main.tok` | all | `1 2\n` |
| 077 | global | global array literal table | `programs/077_lookup_table.tok` | all | `8\n` |
| 078 | global | globals initialise in order, may call functions | `programs/078_init_order.tok` | all | `24\n` |
| 079 | global | global mutated from a void function | `programs/079_accumulator.tok` | all | `45\n` |
| 080 | recursion | double recursion | `programs/080_fib20.tok` | all | `6765\n` |
| 081 | recursion | nested recursive call | `programs/081_ackermann.tok` | all | `9\n` |
| 082 | recursion | count Tower of Hanoi moves | `programs/082_hanoi_moves.tok` | all | `1023\n` |
| 083 | recursion | exponentiation by squaring | `programs/083_fast_pow.tok` | all | `1594323\n` |
| 084 | recursion | accumulator recursion, 100k deep | `programs/084_tail_sum.tok` | all | `5000050000\n` |
| 085 | recursion | mutual recursion, forward reference | `programs/085_mutual_even_odd.tok` | all | `even odd\n` |
| 086 | sim | binary string mod 3 as a state machine | `programs/086_mod3_fsm.tok` | all | `0 2\n` |
| 087 | sim | evaluate 12+34-5 with sign state | `programs/087_add_sub_parser.tok` | all | `41\n` |
| 088 | sim | bracket matching with a u8 stack | `programs/088_bracket_stack.tok` | all | `yes no no \n` |
| 089 | sim | one Game of Life step on 5x5 | `programs/089_life_blinker.tok` | all | `.....\n..#..\n..#..\n..#..\n.....\n` |
| 090 | sim | linear congruential generator with masking | `programs/090_lcg.tok` | all | `0:6 1:75 2:24 3:73 4:78 \n` |
| 091 | sim | event enum drives a balance, guarded withdraw | `programs/091_bank_events.tok` | all | `75\n` |
| 092 | sim | capacity-4 ring buffer overwrites oldest | `programs/092_ring_buffer.tok` | all | `3 4 5 6 \n` |
| 093 | sim | trial-division factorisation of 360 | `programs/093_prime_factors.tok` | all | `2 2 2 3 3 5 \n` |
| 094 | trap | negative index traps | `programs/094_index_negative.tok` | all | `trap, exit 1: trap: index out of bounds` |
| 095 | trap | division by zero traps | `programs/095_div_zero.tok` | all | `trap, exit 1: trap: division by zero` |
| 096 | trap | modulo by zero traps | `programs/096_mod_zero.tok` | all | `trap, exit 1: trap: division by zero` |
| 097 | trap | indexing past a sub() view's length traps | `programs/097_sub_then_oob.tok` | all | `trap, exit 1: trap: index out of bounds` |
| 098 | trap | oversized alloc exhausts the 64 MiB arena | `programs/098_arena_exhausted.tok` | all | `trap, exit 1: trap: arena exhausted` |
| 099 | extern | extern fn abs with i32 | `programs/099_libc_abs.tok` | x86_64 / macOS / Windows(msvcrt) - needs libc | `42\n` |
| 100 | extern | extern fn strlen with a trailing []u8 as char* | `programs/100_libc_strlen.tok` | x86_64 / macOS / Windows(msvcrt) - needs libc | `5\n` |

## Spec points I was unsure about

- 057 (`tryreadfile` on a missing path): assumes a string literal needs no NUL for host builtins.
- 071 (`alloc_alignment`): assumes arena_mark advances by 16 for a 1-byte alloc (SPEC says 16-byte aligned).
- 089 (`life_blinker`) uses `for i in -1..2` (range starting with a negative literal).
- Variables named `i` in `for i in 0..n` are always used, to avoid any unused-variable rule.
- `Err(_)` / `Ok(_)` wildcard payload binding in error matches (SPEC shows `Circle(_)` for enums).
- Trap programs: message goes to stderr is assumed; only the text and exit code 1 are checked.
- 084 (`tail_sum`, 100k-deep recursion) relies on constant stack only when optimised; try --no-opt separately.
