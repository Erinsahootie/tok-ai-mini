# Gemini batch7 manifest (ids 308-347), corrected

Extracted from Erin's chat paste 2026-12-20 (no zip attached).
Corrections vs delivered manifest: 322, 323, 332, 335 expected
values (see VERIFICATION.md); 327 program `ret;`. 347 must-reject
on wasm only; native prints 0.841471.

| ID | Filename | Expected stdout | Exit |
|---|---|---|---|
| 308 | 308_wasm_mem_grow_cross_page.tok | `100,200,300,400` | 0 |
| 309 | 309_wasm_mem_grow_loop_reuse.tok | `4950` | 0 |
| 310 | 310_wasm_rodata_vs_arena.tok | `hello,world,99` | 0 |
| 311 | 311_wasm_align_16_after_odd_alloc.tok | `0,0,0,0` | 0 |
| 312 | 312_wasm_sub_slice_linear_offset.tok | `30,40,50` | 0 |
| 313 | 313_wasm_oob_read_trap.tok | `trap: index out of bounds` | 1 |
| 314 | 314_wasm_oob_neg_trap.tok | `trap: index out of bounds` | 1 |
| 315 | 315_wasm_sub_oob_trap.tok | `trap: index out of bounds` | 1 |
| 316 | 316_wasm_bad_arena_mark_trap.tok | `trap: bad arena mark` | 1 |
| 317 | 317_wasm_arena_exhausted_trap.tok | `trap: arena exhausted` | 1 |
| 318 | 318_wasm_i64_min_div_neg1.tok | `-9223372036854775808,0` | 0 |
| 319 | 319_wasm_i32_min_div_neg1.tok | `-2147483648,0` | 0 |
| 320 | 320_wasm_div_zero_trap.tok | `trap: division by zero` | 1 |
| 321 | 321_wasm_mod_zero_trap.tok | `trap: division by zero` | 1 |
| 322 | 322_wasm_narrow_sign_zero_ext.tok | `128,255,128` | 0 |
| 323 | 323_wasm_shift_count_mask63.tok | `1,-9223372036854775808,-1,-2` | 0 |
| 324 | 324_wasm_global_init_complex.tok | `15,45,3` | 0 |
| 325 | 325_wasm_deep_call_chain_non_tco.tok | `80200` | 0 |
| 326 | 326_wasm_bool_logic_and_cmp.tok | `1,1` | 0 |
| 327 | 327_wasm_void_early_ret_exit0.tok | `done` | 0 |
| 328 | 328_wasm_f64_nearest_ties_even.tok | `0.0,2.0,2.0,-2.0` | 0 |
| 329 | 329_wasm_f64_signed_zero_ops.tok | `-0.0,-0.0,-0.0,-0.0` | 0 |
| 330 | 330_wasm_f64_min_max_nan_zero.tok | `-0.0,0.0,nan,nan` | 0 |
| 331 | 331_wasm_f64_trunc_to_int.tok | `0,-4,4,254` | 0 |
| 332 | 332_wasm_f64_print_sci_boundary.tok | `0.0001,9.999e-5,1.0e15,inf,-inf,nan` | 0 |
| 333 | 333_wasm_f64_div_zero_ieee.tok | `inf,-inf,nan` | 0 |
| 334 | 334_wasm_f64_neg_and_fabs.tok | `-0.0,0.0` | 0 |
| 335 | 335_wasm_f64_bit_exact_poly.tok | `24.75` | 0 |
| 336 | 336_wasm_slice_return_pair.tok | `4,40` | 0 |
| 337 | 337_wasm_small_struct_ret_16b.tok | `11,22` | 0 |
| 338 | 338_wasm_large_struct_sret_32b.tok | `100,200,300,400` | 0 |
| 339 | 339_wasm_enum_payload_struct.tok | `35` | 0 |
| 340 | 340_wasm_error_union_slice_ok.tok | `4` | 0 |
| 341 | 341_wasm_error_union_err_code.tok | `-7` | 0 |
| 342 | 342_wasm_struct_array_literal.tok | `10,20` | 0 |
| 343 | 343_wasm_enum_array_literal.tok | `7` | 0 |
| 344 | 344_wasm_host_nargs_nonzero.tok | `1` | 0 |
| 345 | 345_wasm_eprint_stderr.tok | `stdout-only` | 0 |
| 346 | 346_wasm_exit_builtin_low_byte.tok | `bye` | 3 |
| 347 | 347_reject_wasm_stage2_sin.tok | `0.841471` | 0 |
