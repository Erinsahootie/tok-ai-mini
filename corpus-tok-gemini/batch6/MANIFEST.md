
| ID | Filename | Category & Corner Tested | Expected stdout | Exit | Trap / Compile |
|---|---|---|---|---|---|
| 268 | 268_reg_14_live_locals.tok | Regalloc: 14 simultaneously live `i64` locals (>5 callee-saved regs) across loop | `119` | 0 | none |
| 269 | 269_reg_div_mod_clobber_rdx.tok | Regalloc: Live slices (`rdx` len) and locals across `idiv` (`/`, `%`) chains | `24` | 0 | none |
| 270 | 270_reg_var_shift_clobber_rcx.tok | Regalloc: Live locals & 6-arg call across variable shifts (`<<`, `>>` using `cl`) | `140` | 0 | none |
| 271 | 271_reg_narrow_sign_zero_ext.tok | Regalloc: Live `i32`, `u8`, `bool` locals spilled & reloaded without losing sign/zero-ext | `-1,255,1` | 0 | none |
| 272 | 272_reg_call_live_across_6args.tok | Regalloc: 8 live locals surviving 6-register-word call (`2` slices + `2` `i64`s) | `120` | 0 | none |
| 273 | 273_reg_loop_nested_3deep.tok | Regalloc: 3-deep nested `for` loops with outer accumulators & slice indexing | `135` | 0 | none |
| 274 | 274_reg_compound_targets.tok | Regalloc: Compound assignments `+=`, `-=`, `*=`, `&=`, `|=`, `^=`, `<<=`, `>>=` on locals, slices, structs | `36,24,14` | 0 | none |
| 275 | 275_reg_deep_int_expr_tree.tok | Regalloc: Deep right-leaning integer expression tree stressing eval stack / temp regs | `55` | 0 | none |
| 276 | 276_reg_sret_and_caller_copy.tok | Regalloc: Live locals preserved across >16-byte struct `sret` + caller-copy calls | `150` | 0 | none |
| 277 | 277_reg_for_slice_copy_clobber.tok | Regalloc: `for item in structs` (24-byte struct copy) with live outer accumulators | `90` | 0 | none |
| 278 | 278_reg_global_reload_after_call.tok | Regalloc: Mutable globals modified by callee must not stay stale in caller register | `10,25` | 0 | none |
| 279 | 279_reg_many_args_struct_mix.tok | Regalloc: Max 6-word register budget (`16B` struct + slice + 2 scalars) | `111` | 0 | none |
| 280 | 280_inl_multi_call_same_expr.tok | Inlining: Pure helper with internal `if/else` & locals inlined 3× in one expression | `38` | 0 | none |
| 281 | 281_inl_early_ret_chains.tok | Inlining: Pure helper with multiple early `ret` statements inlined inside a loop | `29` | 0 | none |
| 282 | 282_inl_nested_inlining.tok | Inlining: 3-level chain `f -> g -> h` with narrow `u8`/`i32` conversions | `20` | 0 | none |
| 283 | 283_tco_6arg_cyclic_permute.tok | Tail call: 6-arg tail recursion cycling `(b, c, d, e, f, a)` 100,000 times (parallel-move test) | `21` | 0 | none |
| 284 | 284_tco_mutual_and_branch.tok | Tail call: Multi-branch tail calls with mixed arithmetic expressions in arg positions | `55` | 0 | none |
| 285 | 285_tco_slice_arg_tail.tok | Tail call: Tail recursion passing `sub(xs, 1, len(xs))` slice (2-reg pair) | `150` | 0 | none |
| 286 | 286_tco_no_tco_large_struct.tok | Calling conv: >16-byte aggregate return must NOT corrupt `sret` via tail call | `60` | 0 | none |
| 287 | 287_inl_pure_with_match.tok | Inlining: Pure helper containing `match` expression inlined into loop | `44` | 0 | none |
| 288 | 288_peep_jump_chain_if_else.tok | Peephole: Long `if / else if / else` chain + empty branches (jump-to-next-label) | `4` | 0 | none |
| 289 | 289_peep_break_continue_loops.tok | Peephole: `break` and `continue` in `for i in 0..n`, `for x in xs`, and `for cond` | `24,16,12` | 0 | none |
| 290 | 290_peep_dead_code_after_ret.tok | Peephole: Unreachable statements after `ret` and after all-`ret` `match` compile & exit cleanly | `77` | 0 | none |
| 291 | 291_peep_const_fold_shifts.tok | Const-fold: Constant shifts `1 << 64`, `8 >> -1`, `-16 >> 2`, `~0` match runtime hardware | `1,0,-4,-1` | 0 | none |
| 292 | 292_peep_narrow_wrap_all_sites.tok | Narrow wrap: `u8`/`i32` wrap at decl, `+=`, arg pass, return, and slice element store | `44,44,44` | 0 | none |
| 293 | 293_peep_bool_short_circuit_tree.tok | Peephole: Nested `&&` / `||` / `!` jump threading with side-effect counters | `4,1` | 0 | none |
| 294 | 294_peep_match_wildcard_and_ignore.tok | Match: Variant payload ignored `Circle(_)` + wildcard `_` arm | `10` | 0 | none |
| 295 | 295_peep_match_stmt_vs_expr.tok | Match: Statement `match` mutating outer local + expression `match` yielding literal | `25` | 0 | none |
| 296 | 296_peep_strength_u8_div_mod.tok | Strength reduction: `u8` `/` and `%` by `1, 2, 4, 8, 16, 128` across boundary values | `255,127,63,31,15,1,127` | 0 | none |
| 297 | 297_peep_strength_signed_div_pow2.tok | Strength reduction: Signed `i64` negative dividend `/` and `%` by `4` truncates toward zero | `-1,-3` | 0 | none |
| 298 | 298_peep_zero_trip_loops.tok | Peephole: Zero-trip `0..0`, `5..2`, empty slice `for x in xs`, and `for false` | `99` | 0 | none |
| 299 | 299_peep_self_assign_and_nop.tok | Peephole: Self-assignment `x = x`, `x += 0`, `x *= 1` preserve value & type | `12` | 0 | none |
| 300 | 300_reject_break_outside_loop.tok | Must-reject: `break` outside any loop is a compile error | - | non-0 | compile error |
| 301 | 301_reject_continue_outside_loop.tok | Must-reject: `continue` outside any loop is a compile error | - | non-0 | compile error |
| 302 | 302_reject_match_non_exhaustive.tok | Must-reject: `match` missing an enum variant without `_` arm | - | non-0 | compile error |
| 303 | 303_reject_match_duplicate_arm.tok | Must-reject: `match` with duplicate variant arm | - | non-0 | compile error |
| 304 | 304_reject_enum_missing_payload.tok | Must-reject: Constructing payload variant `Shape.Circle` without `(r)` | - | non-0 | compile error |
| 305 | 305_reject_enum_extra_parens.tok | Must-reject: Constructing unit variant `Shape.Empty()` with parentheses | - | non-0 | compile error |
| 306 | 306_reject_same_scope_redecl.tok | Must-reject: Redeclaring `x := 2` in the same scope | - | non-0 | compile error |
| 307 | 307_reject_missing_return.tok | Must-reject: Non-void function falling off end without `ret` | - | non-0 | compile error |
