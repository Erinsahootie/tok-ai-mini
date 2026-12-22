# ChatGPT batch 3 manifest (ids 101-150)

Relayed by Erin 2026-12-21 as `tok_batch_003.zip` plus separate
`manifest.json` / `manifest.csv` / `README.md` uploads — all three
byte-identical to the copies inside the zip. Expected stdout/exit
live in `manifest.json` (a bare list; csv agrees exactly);
`run_all.py` reads it. ChatGPT's own README (kept as
`README-chatgpt.md`) honestly notes the outputs were reasoned from
SPEC.md + llms.txt, not compiled. Two manifest expected outputs
were corrected after verification (104, 116) and three programs
were rewritten in place (122-124 — integer-literal `match` arms
are not Tok; see `VERIFICATION.md`).

| ID | Filename | Expected stdout |
|---|---|---|
| 101 | 101_running_maximum.tok | `4 9 9 11 11 13 13 \n` |
| 102 | 102_running_minimum.tok | `8 6 6 3 3 1 \n` |
| 103 | 103_count_values_above_average.tok | `2\n` |
| 104 | 104_first_repeated_value.tok | `6\n` |
| 105 | 105_pair_sum_count.tok | `3\n` |
| 106 | 106_all_pairs_with_fixed_difference.tok | `2\n` |
| 107 | 107_longest_increasing_contiguous_run.tok | `4\n` |
| 108 | 108_longest_equal_value_run.tok | `4\n` |
| 109 | 109_find_missing_value_in_sequence.tok | `4\n` |
| 110 | 110_check_array_is_nondecreasing.tok | `true\n` |
| 111 | 111_check_array_is_strictly_increasing.tok | `false\n` |
| 112 | 112_cyclic_adjacent_differences.tok | `5 -6 4 -3 \n` |
| 113 | 113_clamp_values_to_interval.tok | `2 2 4 9 10 \n` |
| 114 | 114_saturating_counter.tok | `10\n` |
| 115 | 115_alternating_sum.tok | `14\n` |
| 116 | 116_weighted_sum.tok | `46\n` |
| 117 | 117_count_sign_changes.tok | `3\n` |
| 118 | 118_euclidean_distance_comparison.tok | `true\n` |
| 119 | 119_rectangle_perimeter.tok | `38\n` |
| 120 | 120_triangle_classification.tok | `2\n` |
| 121 | 121_leap_year_predicate.tok | `true false true\n` |
| 122 | 122_days_in_month.tok | `29 30\n` |
| 123 | 123_grade_from_score.tok | `66\n` |
| 124 | 124_piecewise_integer_function.tok | `30 -1\n` |
| 125 | 125_enum_direction_opposite.tok | `3\n` |
| 126 | 126_enum_payload_total.tok | `42\n` |
| 127 | 127_struct_update_copy.tok | `12 40\n` |
| 128 | 128_nested_struct_field_access.tok | `17\n` |
| 129 | 129_array_of_structs.tok | `31\n` |
| 130 | 130_struct_field_mutation_in_slice.tok | `1 5 11 \n` |
| 131 | 131_closure_multiplier_factory.tok | `24\n` |
| 132 | 132_closure_threshold_predicate.tok | `true false\n` |
| 133 | 133_closure_map_values.tok | `5 7 9 11 \n` |
| 134 | 134_closure_composition.tok | `17\n` |
| 135 | 135_closure_captures_two_values.tok | `56\n` |
| 136 | 136_square_root_predicate.tok | `true true\n` |
| 137 | 137_floor_and_ceiling_predicates.tok | `true true\n` |
| 138 | 138_round_half_to_even.tok | `true true\n` |
| 139 | 139_truncate_positive_and_negative.tok | `true true\n` |
| 140 | 140_absolute_value_comparison.tok | `true\n` |
| 141 | 141_minimum_and_maximum.tok | `true true\n` |
| 142 | 142_hypotenuse_identity.tok | `true\n` |
| 143 | 143_sine_zero.tok | `true\n` |
| 144 | 144_cosine_zero.tok | `true\n` |
| 145 | 145_exponential_logarithm_round_trip.tok | `true\n` |
| 146 | 146_power_and_square_comparison.tok | `true\n` |
| 147 | 147_arena_mark_and_reset.tok | `15\n` |
| 148 | 148_error_value_success_branch.tok | `70\n` |
| 149 | 149_error_value_failure_branch.tok | `1\n` |
| 150 | 150_error_propagation_with_question_mark.tok | `22\n` |
