# ChatGPT batch 1 manifest (ids 01-50)

Relayed by Erin 2026-12-21 as `tok_batch_001.zip` plus separate
`manifest.json` / `manifest.csv` / `README.md` uploads — all three
byte-identical to the copies inside the zip. Expected stdout/exit
live in `manifest.json` (csv agrees exactly); `run_all.py` reads it.
ChatGPT's own README (kept as `README-chatgpt.md`) honestly notes
the outputs were reasoned from SPEC.md + llms.txt, not compiled.

| ID | Filename | Expected stdout |
|---|---|---|
| 01 | 01_hello.tok | `Hello, Tok!\n` |
| 02 | 02_arithmetic.tok | `22 12 85 3 2\n` |
| 03 | 03_even_odd.tok | `OEOEOE\n` |
| 04 | 04_countdown.tok | `4 3 2 1 0\n` |
| 05 | 05_sum_range.tok | `55\n` |
| 06 | 06_factorial.tok | `720\n` |
| 07 | 07_fibonacci.tok | `0 1 1 2 3 5 8 13 21 \n` |
| 08 | 08_gcd.tok | `6\n` |
| 09 | 09_array_sum.tok | `108\n` |
| 10 | 10_array_reverse.tok | `8 6 4 2 \n` |
| 11 | 11_slice_view.tok | `20 30 40 \n` |
| 12 | 12_mutate_array.tok | `8 1 2 7 5 \n` |
| 13 | 13_search_array.tok | `true\n` |
| 14 | 14_min_max.tok | `-3 19\n` |
| 15 | 15_prime_check.tok | `2 3 5 7 11 \n` |
| 16 | 16_fizzbuzz.tok | `1\n2\nFizz\n4\nBuzz\nFizz\n7\n8\nFizz\nBuzz\n11\nFizz\n13\n14\nFizzBuzz\n` |
| 17 | 17_bit_flags.tok | `5 53 22\n` |
| 18 | 18_shift_mask.tok | `48 12 255\n` |
| 19 | 19_wrapping_u8.tok | `4\n` |
| 20 | 20_bool_logic.tok | `true true false\n` |
| 21 | 21_struct_point.tok | `25\n` |
| 22 | 22_struct_copy.tok | `12 99\n` |
| 23 | 23_struct_array.tok | `22\n` |
| 24 | 24_enum_match.tok | `5\n` |
| 25 | 25_enum_payload.tok | `value=73\nmissing\n` |
| 26 | 26_closure_capture.tok | `12\n` |
| 27 | 27_closure_twice.tok | `12 27\n` |
| 28 | 28_closure_pipeline.tok | `12 14 16 \n` |
| 29 | 29_closure_callback.tok | `11\n` |
| 30 | 30_top_level_callback.tok | `42\n` |
| 31 | 31_closure_predicate.tok | `2\n` |
| 32 | 32_closure_composition.tok | `14\n` |
| 33 | 33_float_rounding.tok | `3.0 4.0 2.0 -3.0\n` |
| 34 | 34_float_geometry.tok | `5.0\n` |
| 35 | 35_float_clamp.tok | `10.0\n` |
| 36 | 36_float_abs.tok | `12.5 2.25\n` |
| 37 | 37_float_trig.tok | `0.0 1.0\n` |
| 38 | 38_float_log_exp.tok | `2.0 3.0\n` |
| 39 | 39_float_hypot.tok | `13.0\n` |
| 40 | 40_recursion_power.tok | `243\n` |
| 41 | 41_loop_continue.tok | `25\n` |
| 42 | 42_loop_break.tok | `15\n` |
| 43 | 43_while_loop.tok | `120\n` |
| 44 | 44_global_state.tok | `1 2 3\n` |
| 45 | 45_nested_calls.tok | `25\n` |
| 46 | 46_ascii_bytes.tok | `84 79 75 \n` |
| 47 | 47_string_slice.tok | `comp-iler\n` |
| 48 | 48_alloc_fill.tok | `1 4 9 16 25 \n` |
| 49 | 49_arena_reuse.tok | `42\n` |
| 50 | 50_short_circuit.tok | `safe\n` |
