# ChatGPT batch 7 manifest (ids 301-350)

Relayed by Erin 2026-12-21 as `tok_batch_007.zip` (50 `.tok` files
+ manifest.json/csv + README inside the zip; no separate manifest
uploads this batch). Expected stdout/exit live in `manifest.json`
(bare list with `id` fields and bare filenames; csv agrees
exactly); `run_all.py` reads it and resolves programs under
`programs/`. ChatGPT's own README (kept as `README-chatgpt.md`)
honestly notes the outputs were reasoned from the supplied Tok
documentation, not compiler-executed, and that every program
explicitly prints `print("\n")` per the newline reminder. No
corrections were needed — 50/50 exact as delivered (see
`VERIFICATION.md`); programs and manifest are as delivered.

| ID | Filename | Expected stdout |
|---|---|---|
| 301 | 301_fibonacci_table.tok | `0 1 1 2 3 5 8 13 21 34 \n` |
| 302 | 302_prime_gap.tok | `2\n` |
| 303 | 303_prime_factor_count.tok | `3\n` |
| 304 | 304_totient_small.tok | `4\n` |
| 305 | 305_perfect_number.tok | `true\n` |
| 306 | 306_abundant_number.tok | `12\n` |
| 307 | 307_lcm_pair.tok | `90\n` |
| 308 | 308_bezout_gcd.tok | `5 1\n` |
| 309 | 309_modular_power.tok | `2\n` |
| 310 | 310_modular_inverse_bruteforce.tok | `15\n` |
| 311 | 311_pascal_triangle_row.tok | `1 5 10 10 5 1 \n` |
| 312 | 312_binomial_coefficient.tok | `56\n` |
| 313 | 313_catalan_number.tok | `42\n` |
| 314 | 314_subset_sum_count.tok | `2\n` |
| 315 | 315_subset_sum_exists.tok | `true\n` |
| 316 | 316_permutation_parity.tok | `1\n` |
| 317 | 317_inversion_count.tok | `8\n` |
| 318 | 318_majority_element.tok | `2\n` |
| 319 | 319_kadane_max_subarray.tok | `6\n` |
| 320 | 320_max_product_subarray.tok | `6\n` |
| 321 | 321_two_sum_indices.tok | `2 3\n` |
| 322 | 322_three_sum_zero_count.tok | `2\n` |
| 323 | 323_sliding_window_sum.tok | `9\n` |
| 324 | 324_sliding_window_min.tok | `1\n` |
| 325 | 325_matrix_transpose.tok | `1 4 |2 5 |3 6 |\n` |
| 326 | 326_matrix_trace.tok | `18\n` |
| 327 | 327_matrix_scalar_add.tok | `6 7 8 9 \n` |
| 328 | 328_matrix_multiply_2x2.tok | `19 22 43 50 \n` |
| 329 | 329_saddle_candidate.tok | `6 2\n` |
| 330 | 330_spiral_boundary_count.tok | `20\n` |
| 331 | 331_graph_degree_sequence.tok | `2 2 3 1 \n` |
| 332 | 332_graph_edge_count.tok | `4\n` |
| 333 | 333_graph_isolated_vertices.tok | `3\n` |
| 334 | 334_graph_triangle_count.tok | `1\n` |
| 335 | 335_graph_path_length.tok | `4\n` |
| 336 | 336_bfs_queue_order.tok | `0 1 2 3 \n` |
| 337 | 337_dfs_stack_order.tok | `0 2 3 1 \n` |
| 338 | 338_graph_component_size.tok | `3\n` |
| 339 | 339_topological_indegree.tok | `0 0 2 2 \n` |
| 340 | 340_ordered_relax_pass.tok | `9\n` |
| 341 | 341_state_machine_steps.tok | `1\n` |
| 342 | 342_debounce_counter.tok | `1\n` |
| 343 | 343_run_detector.tok | `3\n` |
| 344 | 344_event_count_window.tok | `4\n` |
| 345 | 345_circular_buffer_sum.tok | `27\n` |
| 346 | 346_ring_buffer_overwrite.tok | `7 8 6 \n` |
| 347 | 347_tokenize_spaces.tok | `3\n` |
| 348 | 348_string_prefix_equal.tok | `3\n` |
| 349 | 349_string_suffix_equal.tok | `6\n` |
| 350 | 350_batch_total.tok | `70\n` |
