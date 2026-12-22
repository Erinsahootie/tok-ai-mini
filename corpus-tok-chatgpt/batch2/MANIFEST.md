# ChatGPT batch 2 manifest (ids 051-100)

Relayed by Erin 2026-12-21 as `tok_batch_002.zip` plus separate
`manifest.json` / `manifest.csv` / `README.md` uploads — all three
byte-identical to the copies inside the zip. Expected stdout/exit
live in `manifest.json` (a bare list this batch; csv agrees exactly);
`run_all.py` reads it. ChatGPT's own README (kept as
`README-chatgpt.md`) honestly notes the outputs were reasoned from
SPEC.md + llms.txt, not compiled. Two manifest expected outputs
were corrected after verification (58, 91 — see `VERIFICATION.md`);
programs themselves are as delivered.

| ID | Filename | Expected stdout |
|---|---|---|
| 51 | 051_insertion_sort.tok | `1 3 5 7 9 \n` |
| 52 | 052_bubble_sort.tok | `1 2 3 4 5 \n` |
| 53 | 053_selection_sort.tok | `0 2 4 6 8 \n` |
| 54 | 054_binary_search_hit.tok | `4\n` |
| 55 | 055_binary_search_miss.tok | `false\n` |
| 56 | 056_prefix_sums.tok | `3 4 8 9 14 \n` |
| 57 | 057_range_sum_queries.tok | `18\n` |
| 58 | 058_frequency_count.tok | `1 3 1 2 \n` |
| 59 | 059_second_largest_distinct.tok | `7\n` |
| 60 | 060_rotate_left_by_two.tok | `30 40 50 10 20 \n` |
| 61 | 061_rotate_right_by_one.tok | `16 4 8 12 \n` |
| 62 | 062_merge_two_sorted_slices.tok | `1 2 3 4 7 8 9 \n` |
| 63 | 063_deduplicate_sorted_values.tok | `1 2 4 7 \n` |
| 64 | 064_partition_negatives_first.tok | `-1 -4 -2 3 0 2 \n` |
| 65 | 065_stable_even_odd_grouping.tok | `2 4 6 5 7 1 \n` |
| 66 | 066_dot_product.tok | `56\n` |
| 67 | 067_manhattan_distance.tok | `11\n` |
| 68 | 068_transpose_2x3_matrix.tok | `1 4 \n2 5 \n3 6 \n` |
| 69 | 069_matrix_diagonal_sum.tok | `13\n` |
| 70 | 070_matrix_row_sums.tok | `6 15 \n` |
| 71 | 071_matrix_column_sums.tok | `5 7 9 \n` |
| 72 | 072_pascal_row_five.tok | `1 5 10 10 5 1 \n` |
| 73 | 073_triangular_number_table.tok | `1 3 6 10 15 \n` |
| 74 | 074_collatz_steps.tok | `20\n` |
| 75 | 075_digit_sum.tok | `20\n` |
| 76 | 076_reverse_decimal_digits.tok | `54021\n` |
| 77 | 077_palindrome_integer.tok | `true\n` |
| 78 | 078_armstrong_number_153.tok | `true\n` |
| 79 | 079_count_decimal_digits.tok | `6\n` |
| 80 | 080_base_ten_to_binary_digits.tok | `10110\n` |
| 81 | 081_count_set_bits.tok | `4\n` |
| 82 | 082_lowest_set_bit_mask.tok | `8\n` |
| 83 | 083_power_of_two_test.tok | `true\n` |
| 84 | 084_clear_lowest_set_bit.tok | `56\n` |
| 85 | 085_bit_field_extract.tok | `6\n` |
| 86 | 086_gray_code.tok | `11\n` |
| 87 | 087_xor_swap_result.tok | `29 17\n` |
| 88 | 088_byte_string_length.tok | `12\n` |
| 89 | 089_string_byte_concatenation.tok | `northstar\n` |
| 90 | 090_string_equality_by_bytes.tok | `true false\n` |
| 91 | 091_count_vowels_in_ascii.tok | `4\n` |
| 92 | 092_count_words_by_spaces.tok | `4\n` |
| 93 | 093_ascii_uppercase_conversion.tok | `TOK\n` |
| 94 | 094_string_reverse.tok | `desserts\n` |
| 95 | 095_find_byte_index.tok | `4\n` |
| 96 | 096_trim_trailing_periods.tok | `done\n` |
| 97 | 097_struct_distance_squared.tok | `25\n` |
| 98 | 098_enum_status_match.tok | `7\n` |
| 99 | 099_closure_captures_by_value.tok | `17\n` |
| 100 | 100_closure_pipeline.tok | `17\n` |
