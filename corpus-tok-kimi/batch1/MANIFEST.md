# Kimi batch 1 manifest (ids 001-050)

Relayed by Erin 2026-12-21: 001-020 pasted in chat, 021-050 uploaded as
individual .tok files (Kimi would not send a zip). Expected stdout/exit
live in each file's `// Expected output:` header (all exit 0);
`run_all.py` parses them (026 pinned, see VERIFICATION.md).

| ID | Filename | Topic |
|---|---|---|
| 001 | 001_alg_gcd_lcm.tok | iterative + recursive Euclid gcd, lcm via gcd |
| 002 | 002_alg_insertion_sort.tok | insertion sort of a 10-element slice |
| 003 | 003_alg_merge_sort.tok | recursive merge sort with scratch slice |
| 004 | 004_search_binary.tok | binary search: indices found, or -1 |
| 005 | 005_sort_counting.tok | counting sort over digits 0..4 |
| 006 | 006_ds_stack_slice.tok | stack push/pop over an arena slice |
| 007 | 007_ds_queue_ring.tok | ring-buffer queue: wraparound + overflow drop |
| 008 | 008_ds_linked_list.tok | linked list built from index-linked struct slice |
| 009 | 009_ds_paren_check.tok | bracket matcher with a u8 stack |
| 010 | 010_ds_binary_heap.tok | binary min-heap with sift-up/sift-down (globals) |
| 011 | 011_str_split_fields.tok | split a string on commas, empty field kept |
| 012 | 012_str_trim.tok | trim spaces and tabs, print view + length |
| 013 | 013_str_parse_uint.tok | parse a decimal string to i64 and double it |
| 014 | 014_str_rot13.tok | rot13 via an arena copy (string data is ro) |
| 015 | 015_str_palindrome.tok | palindrome check with two pointers |
| 016 | 016_fsm_traffic.tok | traffic light FSM: enum + match expressions |
| 017 | 017_fsm_vending.tok | vending machine: coins, credit, change |
| 018 | 018_fsm_pattern_ab.tok | DFA for a*b* with an enum state |
| 019 | 019_money_cents.tok | money arithmetic in cents, manual formatting |
| 020 | 020_money_tax_rounding.tok | discount + tax with integer rounding |
| 021 | 021_date_weekday.tok | weekday from civil date algorithm |
| 022 | 022_date_leap_years.tok | leap year rules + century counts |
| 023 | 023_bit_popcount.tok | popcount by Kernighan clearing |
| 024 | 024_bit_reverse.tok | reverse all 64 bits of an i64 |
| 025 | 025_bit_gray_code.tok | Gray code encode/decode for 0..15 |
| 026 | 026_bit_swar_count.tok | SWAR word-at-a-time byte counting |
| 027 | 027_bit_tricks.tok | power-of-2 tests, lowest bit, next pow2 |
| 028 | 028_math_sqrt_heron.tok | Heron iteration vs builtin sqrt |
| 029 | 029_math_round_table.tok | floor/ceil/round/trunc table, half-to-even |
| 030 | 030_math_trig_table.tok | sin/cos table at 15-degree steps |
| 031 | 031_math_exp_log.tok | exp/log/log2/log10/pow identities |
| 032 | 032_math_quadratic.tok | quadratic roots with three disc cases |
| 033 | 033_fn_compose.tok | compose fn values: order matters |
| 034 | 034_fn_adder.tok | adder closure factory, capture by value |
| 035 | 035_fn_map_sum.tok | sum a slice through fn values, capture k |
| 036 | 036_err_parse_int.tok | parse i64 with sign; ok/err + ? propagate |
| 037 | 037_err_safe_div.tok | checked division returning !i64 |
| 038 | 038_err_pipeline.tok | fallible pipeline chained with ? |
| 039 | 039_arena_mark_reset.tok | arena mark/reset scratch pattern in a loop |
| 040 | 040_arena_structs.tok | arena array of structs; copy stays independent |
| 041 | 041_sim_game_of_life.tok | Conway blinker oscillator, 4 generations |
| 042 | 042_sim_langtons_ant.tok | Langton's ant, 100 steps on 11x11 |
| 043 | 043_game_nim.tok | Nim with nim-sum strategy vs fixed human |
| 044 | 044_text_rle.tok | run-length encode into an arena buffer |
| 045 | 045_text_caesar.tok | caesar shift 8 on lowercase letters |
| 046 | 046_hash_crc16.tok | CRC-16/CCITT-FALSE with hex printer |
| 047 | 047_hash_fnv1a.tok | FNV-1a 64-bit hash with hex printer |
| 048 | 048_matrix_multiply.tok | 2x3 times 3x2 matrix multiply |
| 049 | 049_matrix_transpose.tok | 3x3 transpose, trace, printed rows |
| 050 | 050_sim_collatz.tok | Collatz steps and peak for 6, 9, 27 |
