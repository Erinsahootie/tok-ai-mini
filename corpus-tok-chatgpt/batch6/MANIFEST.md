# ChatGPT batch 6 manifest (ids 251-300)

Relayed by Erin 2026-12-21 as `tok_batch_006.zip` (50 `.tok` files
+ manifest.json/csv + README inside the zip; no separate manifest
uploads this batch). Expected stdout/exit live in `manifest.json`
(bare list with `id` fields and bare filenames; csv agrees
exactly); `run_all.py` reads it and resolves programs under
`programs/`. ChatGPT's own README (kept as `README-chatgpt.md`)
honestly notes the outputs were reasoned from the supplied Tok
documentation, not compiler-executed, and that every program
explicitly prints `print("\n")` per the newline reminder. One
manifest expected output was corrected after verification (296 —
see `VERIFICATION.md`); programs are as delivered.

| ID | Filename | Expected stdout |
|---|---|---|
| 251 | 251_state_toggle.tok | `1\n` |
| 252 | 252_traffic_cycle.tok | `0\n` |
| 253 | 253_counter_saturate.tok | `10\n` |
| 254 | 254_grid_row_sums.tok | `6 15 \n` |
| 255 | 255_grid_column_sums.tok | `5 7 9 \n` |
| 256 | 256_grid_diagonal.tok | `30\n` |
| 257 | 257_grid_border_sum.tok | `40\n` |
| 258 | 258_grid_checkerboard.tok | `25\n` |
| 259 | 259_flatten_index.tok | `17\n` |
| 260 | 260_grid_neighbor_count.tok | `4\n` |
| 261 | 261_bucket_frequency.tok | `1 2 3 1 \n` |
| 262 | 262_histogram_max.tok | `2\n` |
| 263 | 263_first_unique.tok | `3\n` |
| 264 | 264_mode_small.tok | `3\n` |
| 265 | 265_interpolation_midpoint.tok | `20\n` |
| 266 | 266_linear_value.tok | `26\n` |
| 267 | 267_piecewise_score.tok | `3\n` |
| 268 | 268_clamp_range.tok | `0\n` |
| 269 | 269_linear_interpolate.tok | `18\n` |
| 270 | 270_step_function.tok | `1\n` |
| 271 | 271_base2_encode.tok | `1101\n` |
| 272 | 272_base8_encode.tok | `123\n` |
| 273 | 273_base16_encode.tok | `FE\n` |
| 274 | 274_binary_decode.tok | `53\n` |
| 275 | 275_base_digit_sum.tok | `30\n` |
| 276 | 276_days_from_months.tok | `181\n` |
| 277 | 277_leap_year_count.tok | `3\n` |
| 278 | 278_weekday_offset.tok | `0\n` |
| 279 | 279_clock_minutes.tok | `165\n` |
| 280 | 280_clock_add.tok | `0:15\n` |
| 281 | 281_dp_stairs.tok | `13\n` |
| 282 | 282_dp_min_coins.tok | `2\n` |
| 283 | 283_dp_max_nonadjacent.tok | `22\n` |
| 284 | 284_dp_grid_paths.tok | `20\n` |
| 285 | 285_dp_frog_jump.tok | `15\n` |
| 286 | 286_run_length_count.tok | `3\n` |
| 287 | 287_longest_equal_run.tok | `3\n` |
| 288 | 288_prefix_xor.tok | `5 6 1 3 \n` |
| 289 | 289_checksum_weighted.tok | `62\n` |
| 290 | 290_round_robin.tok | `3\n` |
| 291 | 291_queue_simulation.tok | `28\n` |
| 292 | 292_stack_simulation.tok | `13\n` |
| 293 | 293_bracket_balance.tok | `true\n` |
| 294 | 294_ascii_digit_count.tok | `6\n` |
| 295 | 295_ascii_word_count.tok | `3\n` |
| 296 | 296_ascii_lowercase_count.tok | `4\n` |
| 297 | 297_ascii_reverse.tok | `!KOT\n` |
| 298 | 298_ascii_caesar.tok | `cde zab\n` |
| 299 | 299_error_code_select.tok | `missing\n` |
| 300 | 300_final_total.tok | `50\n` |
