# ChatGPT batch 8 manifest (ids 351-400)

Relayed by Erin 2026-12-21 as `tok_batch_008.zip` (50 `.tok` files
+ manifest.json/csv + README inside the zip; no separate manifest
uploads this batch). Expected stdout/exit live in `manifest.json`
(bare list with `id` fields and bare filenames; csv agrees
exactly); `run_all.py` reads it and resolves programs under
`programs/`. ChatGPT's own README (kept as `README-chatgpt.md`)
honestly notes the outputs were reasoned from the Tok
documentation, not compiler-executed, and that every program
explicitly prints `print("\n")` per the newline reminder. Two
manifest miscounts corrected in place (380 border product
36288 -> 72576, 392 space count 5 -> 6; programs correct as
delivered — see `VERIFICATION.md`).

| ID | Filename | Expected stdout |
|---|---|---|
| 351 | 351_running_average.tok | `4 6 6 7 8 \n` |
| 352 | 352_mean_floor.tok | `7\n` |
| 353 | 353_range_width.tok | `16\n` |
| 354 | 354_median_sorted_odd.tok | `7\n` |
| 355 | 355_median_sorted_even.tok | `8\n` |
| 356 | 356_count_below_mean.tok | `2\n` |
| 357 | 357_cumulative_product.tok | `2 6 12 48 \n` |
| 358 | 358_alternating_product_sum.tok | `-2\n` |
| 359 | 359_pairwise_minima.tok | `14\n` |
| 360 | 360_pairwise_maxima.tok | `30\n` |
| 361 | 361_sorted_insert_position.tok | `3\n` |
| 362 | 362_count_equal_pairs.tok | `4\n` |
| 363 | 363_count_distinct.tok | `4\n` |
| 364 | 364_frequency_of_target.tok | `4\n` |
| 365 | 365_first_last_index.tok | `0 4\n` |
| 366 | 366_longest_increasing_run.tok | `4\n` |
| 367 | 367_longest_decreasing_run.tok | `4\n` |
| 368 | 368_count_local_peaks.tok | `3\n` |
| 369 | 369_count_local_valleys.tok | `3\n` |
| 370 | 370_circular_adjacent_sum.tok | `34\n` |
| 371 | 371_matrix_row_maxima.tok | `8 9 \n` |
| 372 | 372_matrix_column_minima.tok | `3 1 2 \n` |
| 373 | 373_matrix_row_swap.tok | `4 5 6 1 2 3 \n` |
| 374 | 374_matrix_column_swap.tok | `3 2 1 6 5 4 \n` |
| 375 | 375_matrix_main_diagonal_sum.tok | `14\n` |
| 376 | 376_matrix_anti_diagonal_sum.tok | `10\n` |
| 377 | 377_matrix_is_identity.tok | `true\n` |
| 378 | 378_matrix_is_symmetric.tok | `true\n` |
| 379 | 379_matrix_row_column_total.tok | `18\n` |
| 380 | 380_matrix_border_product.tok | `72576\n` |
| 381 | 381_binary_popcount_loop.tok | `5\n` |
| 382 | 382_trailing_zero_bits.tok | `3\n` |
| 383 | 383_lowest_set_bit_value.tok | `8\n` |
| 384 | 384_power_of_two_test.tok | `true\n` |
| 385 | 385_bit_field_extract.tok | `3\n` |
| 386 | 386_bit_field_insert.tok | `180\n` |
| 387 | 387_gray_code_sequence.tok | `0 1 3 2 6 7 5 4 \n` |
| 388 | 388_gray_decode.tok | `4\n` |
| 389 | 389_checksum_xor.tok | `42\n` |
| 390 | 390_checksum_modular.tok | `42\n` |
| 391 | 391_ascii_upper_count.tok | `5\n` |
| 392 | 392_ascii_space_count.tok | `6\n` |
| 393 | 393_ascii_replace_spaces.tok | `a-b-c\n` |
| 394 | 394_ascii_trim_edges.tok | `tok\n` |
| 395 | 395_ascii_is_decimal.tok | `true\n` |
| 396 | 396_ascii_parse_decimal.tok | `4072\n` |
| 397 | 397_ascii_format_pair.tok | `7,42\n` |
| 398 | 398_ascii_count_vowels.tok | `5\n` |
| 399 | 399_ascii_palindrome_check.tok | `true\n` |
| 400 | 400_batch_checksum.tok | `453\n` |
