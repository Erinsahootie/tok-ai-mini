
| ID | Filename | Category & Corner Tested | Expected stdout | Exit | Trap / Compile |
|---|---|---|---|---|---|
| 228 | 228_arena_16byte_align.tok | Arena: `alloc` allocations are 16-byte aligned via `addr()` | `0,0,0` | 0 | none |
| 229 | 229_arena_zero_init_fresh.tok | Arena: Fresh `alloc(i64, 4)` and `alloc(u8, 8)` pages are zero-filled | `0,0` | 0 | none |
| 230 | 230_arena_reset_no_rezero.tok | Arena: `arena_reset(m)` rewinds bump pointer without re-zeroing reused space | `777` | 0 | none |
| 231 | 231_arena_nested_marks.tok | Arena: Nested `arena_mark()` / `arena_reset()` checkpoints | `10,20,10` | 0 | none |
| 232 | 232_arena_zero_len_alloc.tok | Arena: `alloc(i64, 0)` and `alloc(u8, 0)` return len 0 without trapping | `0,0` | 0 | none |
| 233 | 233_arena_bad_mark_neg_trap.tok | Arena trap: `arena_reset(-1)` traps with bad arena mark | `""` | 1 | `trap: bad arena mark` |
| 234 | 234_arena_bad_mark_future_trap.tok | Arena trap: `arena_reset(arena_mark() + 16)` traps with bad arena mark | `""` | 1 | `trap: bad arena mark` |
| 235 | 235_arena_exhausted_trap.tok | Arena trap: Allocating beyond 64 MiB default arena traps | `""` | 1 | `trap: arena exhausted` |
| 236 | 236_arena_global_init_order.tok | Globals: Top-level globals initialise in source order and can call functions | `10,30,35` | 0 | none |
| 237 | 237_arena_array_literal_eval_order.tok | Array literal: Elements evaluate strictly left-to-right | `1,2,3` | 0 | none |
| 238 | 238_mod_basic_import.tok | Modules: `use "lib_238.tok"` shares functions, globals, structs, and enums | `42` | 0 | none |
| 239 | 239_mod_diamond_include_once.tok | Modules: Diamond `use` (`a` and `b` both `use c`) includes `c` once without clash | `100` | 0 | none |
| 240 | 240_mod_subdir_relative.tok | Modules: Relative subdirectory `use "sub240/leaf.tok"` | `88` | 0 | none |
| 241 | 241_mod_blank_comment_before_use.tok | Modules: Blank lines and `//` comments before `use` are accepted | `7` | 0 | none |
| 242 | 242_reject_mod_use_after_code.tok | Must-reject: `use` appearing after a declaration is a parse error | - | non-0 | compile error |
| 243 | 243_reject_mod_cycle.tok | Must-reject: Cyclic `use` (`lib_243_a` <-> `lib_243_b`) is a compile error | - | non-0 | compile error |
| 244 | 244_reject_mod_duplicate_decl.tok | Must-reject: Duplicate function name between main file and `use` module | - | non-0 | compile error |
| 245 | 245_reject_mod_missing_file.tok | Must-reject: `use "nonexistent_245.tok"` is a compile error | - | non-0 | compile error |
| 246 | 246_ext_9args_stack_spill.tok | Extern C-ABI: 9-arg variadic `snprintf` spilling args 7-9 to stack | `1-2-3-4-5-6` | 0 | none |
| 247 | 247_ext_slice_shifts_args.tok | Extern C-ABI: `[]u8` slice crosses as `(ptr, len)` shifting later args in `snprintf` | `tok!:4:99` | 0 | none |
| 248 | 248_ext_nul_terminated_slice.tok | Extern C-ABI: Trailing `"hello\0"` slice passed to `strlen(char*)` ignores len reg | `5` | 0 | none |
| 249 | 249_ext_narrow_returns.tok | Extern C-ABI: `i32` return re-extension (`abs(-42)`) in pure function without `!io` | `42` | 0 | none |
| 250 | 250_ext_mixed_fp_int_regs.tok | Extern C-ABI: Separate FP & int arg registers (`ldexp(1.5, 4)`) | `24.0` | 0 | none |
| 251 | 251_reject_ext_main.tok | Must-reject: `extern fn main()` is a compile error | - | non-0 | compile error |
| 252 | 252_reject_export_main.tok | Must-reject: `export fn main()` is a compile error | - | non-0 | compile error |
| 253 | 253_reject_ext_error_union.tok | Must-reject: `extern fn` taking or returning `!i64` error union | - | non-0 | compile error |
| 254 | 254_reject_tok_fn_reg_budget.tok | Must-reject: Tok function exceeding 6 arg register words (`7` `i64` params) | - | non-0 | compile error |
| 255 | 255_reject_tok_fn_slice_reg_budget.tok | Must-reject: Tok function with 4 slices (`8` register words > `6` on x86-64) | - | non-0 | compile error |
| 256 | 256_reject_missing_io_effect.tok | Must-reject: Pure function calling `!io` function (`print`) without `!io` | - | non-0 | compile error |
| 257 | 257_reject_global_io_propagation.tok | Must-reject: Pure function calling `!io` wrapper around `readfile` | - | non-0 | compile error |
| 258 | 258_str_embedded_nul_len.tok | Strings: Embedded `\0` does not truncate slice (`len("a\0b") == 3`) | `3,97,0,98` | 0 | none |
| 259 | 259_str_escapes_and_chars.tok | Strings & chars: `\n`, `\t`, `\r`, `\\`, `\"`, `\'` lengths and `u8` char literals | `6,10,9,13,92,34,39` | 0 | none |
| 260 | 260_str_sub_empty_slices.tok | Slices: `sub(s, 0, 0)` and `sub(s, len(s), len(s))` valid empty views | `0,0,5` | 0 | none |
| 261 | 261_str_for_each_byte.tok | Slices: `for ch in "ABCD"` copies `u8` bytes in order | `266` | 0 | none |
| 262 | 262_host_missing_file_defined.tok | Host builtins: `readfile` on missing path returns empty slice (`len == 0`) | `0` | 0 | none |
| 263 | 263_host_tryreadfile_err_prop.tok | Host + `!T`: `tryreadfile` on missing path propagates `Err(1)` via `?` | `1` | 0 | none |
| 264 | 264_host_write_and_read_roundtrip.tok | Host builtins: `trywritefile` + `tryreadfile` roundtrip in `/tmp` | `tok-ok` | 0 | none |
| 265 | 265_host_arg_oob_empty.tok | Host builtins: `arg(-1)` and `arg(9999)` return empty slices without trapping | `0,0` | 0 | none |
| 266 | 266_err_bare_stmt_propagate.tok | Error values: Bare statement `check(x)?;` discards `Ok` value and propagates `Err` | `77` | 0 | none |
| 267 | 267_reject_bare_ok_no_context.tok | Must-reject: `x := ok(1)` without `!T` type context is a compile error | - | non-0 | compile error |
