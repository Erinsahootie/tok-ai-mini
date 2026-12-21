# Tok batch 2: 47 programs (corner cases; UNVERIFIED)

Focus: early `ret` after match/nested control flow, main return types and exit codes,
tail calls, `?` in unusual positions, and programs that must be rejected.

| id | category | feature | file | expect |
|---|---|---|---|---|
| 101 | ret | bare ret guarded after a statement match | `programs/101_void_ret_after_match.tok` | stdout `ab+\n`, exit 0 |
| 102 | ret | bare ret inside a match arm block | `programs/102_void_ret_in_match_arm.tok` | stdout `AB!\n`, exit 0 |
| 103 | ret | bare ret at different nesting depths | `programs/103_nested_if_ret.tok` | stdout `pppn.n.\n`, exit 0 |
| 104 | ret | ret value from inside two loops | `programs/104_ret_nested_loops.tok` | stdout `26\n`, exit 0 |
| 105 | ret | bare ret inside for-in over a slice | `programs/105_ret_in_slice_loop.tok` | stdout `-2\nnone\n`, exit 0 |
| 106 | ret | bare ret as last statement after a while-style loop | `programs/106_ret_after_cond_loop.tok` | stdout `5\n`, exit 0 |
| 107 | ret | void helper returns early, caller continues | `programs/107_void_helper_early_ret.tok` | stdout `79\n`, exit 0 |
| 108 | ret | ret value from arms of a statement match, fall-through | `programs/108_match_arms_ret_value.tok` | stdout `1 9 -1 100\n`, exit 0 |
| 109 | ret | ret from a loop nested in a match arm | `programs/109_ret_loop_in_match_arm.tok` | stdout `5 -1 -2\n`, exit 0 |
| 110 | ret | void function whose only statement is ret | `programs/110_void_only_ret.tok` | stdout `ok\n`, exit 0 |
| 111 | ret | bare ret inside a match arm in void main | `programs/111_main_ret_in_match_arm.tok` | stdout `y\n`, exit 0 |
| 112 | main | main -> i64 returns 7 | `programs/112_main_i64_7.tok` | stdout ``, exit 7 |
| 113 | main | main -> i32 returns 3 | `programs/113_main_i32_3.tok` | stdout ``, exit 3 |
| 114 | main | exit code is the low byte: 300 -> 44 | `programs/114_main_i64_300.tok` | stdout ``, exit 44 |
| 115 | main | exit code low byte: -1 -> 255 | `programs/115_main_i64_minus1.tok` | stdout ``, exit 255 |
| 116 | main | exit code low byte: i32 -2 -> 254 | `programs/116_main_i32_minus2.tok` | stdout ``, exit 254 |
| 117 | main | main -> i32 !io with ret in nested ifs | `programs/117_main_i32_nested_if.tok` | stdout `big\n`, exit 9 |
| 118 | main | main -> i64 !io returns a computed value | `programs/118_main_i64_computed.tok` | stdout `36\n`, exit 42 |
| 119 | main | main -> i64 returns from inside a loop | `programs/119_main_i64_loop_ret.tok` | stdout ``, exit 8 |
| 120 | main | main -> i64 returns from all arms of a match | `programs/120_main_i64_match_ret.tok` | stdout ``, exit 42 |
| 121 | main | main ends with a tail call to another function | `programs/121_main_tail_call.tok` | stdout ``, exit 11 |
| 122 | main | exit(5) from void main | `programs/122_void_main_exit_builtin.tok` | stdout `bye\n`, exit 5 |
| 123 | main | void main after a call returning nonzero exits 0 | `programs/123_void_main_fall_off_end.tok` | stdout `42\n`, exit 0 |
| 124 | tail | void fn ending in a call to itself, 100k deep | `programs/124_void_tail_countdown.tok` | stdout `5000050000\n`, exit 0 |
| 125 | tail | tail call permutes its own parameters | `programs/125_swap_args.tok` | stdout `21\n`, exit 0 |
| 126 | tail | tail calls from match arm blocks | `programs/126_tail_in_match_arm.tok` | stdout `1000\n`, exit 0 |
| 127 | tail | mutual tail recursion, 100k deep | `programs/127_mutual_tail.tok` | stdout `1\n`, exit 0 |
| 128 | tail | tail call to a callee with more params than the caller | `programs/128_callee_more_params.tok` | stdout `1234\n`, exit 0 |
| 129 | tail | tail call passing a slice and a struct | `programs/129_tail_slice_struct_args.tok` | stdout `1803\n`, exit 0 |
| 130 | tail | void tail recursion mutating a global | `programs/130_void_tail_global.tok` | stdout `500500\n`, exit 0 |
| 131 | try | ? inside compound assignment in a loop | `programs/131_try_in_loop.tok` | stdout `6 33\n`, exit 0 |
| 132 | try | two ? inside ok(...) | `programs/132_try_in_ok_args.tok` | stdout `15\n`, exit 0 |
| 133 | try | error code survives three levels unchanged | `programs/133_try_code_preserved.tok` | stdout `77\n`, exit 0 |
| 134 | try | ? on a call whose value is discarded | `programs/134_try_as_statement.tok` | stdout `1 4\n`, exit 0 |
| 135 | try | ? inside a match arm block, ret in every arm | `programs/135_try_in_match_arm.tok` | stdout `105 4 9 \n`, exit 0 |
| 136 | try | ? on !bool then branching on the unwrapped bool | `programs/136_try_bool.tok` | stdout `2 1 0 6 \n`, exit 0 |
| 137 | try | ? on !f64 with float arithmetic | `programs/137_try_f64.tok` | stdout `7.0 1\n`, exit 0 |
| 138 | try | ? used directly as a slice index | `programs/138_try_as_index.tok` | stdout `20 8\n`, exit 0 |
| 139 | reject | ? in a function that does not return !T | `programs/139_try_in_void_main.tok` | compile error |
| 140 | reject | ? in a fn returning i64 | `programs/140_try_in_plain_fn.tok` | compile error |
| 141 | reject | main cannot return !T | `programs/141_main_returns_result.tok` | compile error |
| 142 | reject | ok(1) with no !T context | `programs/142_bare_ok.tok` | compile error |
| 143 | reject | !!T is rejected | `programs/143_double_result.tok` | compile error |
| 144 | reject | missing variant and no _ arm | `programs/144_nonexhaustive_match.tok` | compile error |
| 145 | reject | print without !io | `programs/145_missing_io_effect.tok` | compile error |
| 146 | reject | i64 + u8 without a cast | `programs/146_implicit_conversion.tok` | compile error |
| 147 | reject | literal 300 does not fit u8 | `programs/147_narrow_literal_overflow.tok` | compile error |

## Notes and unsure points

- `main` cannot be `!T` per SPEC (`main cannot return an aggregate`), so the `?` corners call helpers from void main, and the reject tests cover `?` in main and `fn main() -> !i64`.
- Reject tests only check that compilation fails, not the message.
- Exit-code programs assume the shell sees the low byte of main's return value (300 -> 44, -1 -> 255, -2 -> 254).
- `main_i64_match_ret` and `match_arms_ret_value` put a `ret` after a match whose arms all return; I assume dead code after is accepted.
- `try_as_statement` assumes `chk(n)?` is valid as an expression statement.
- `void_main_exit_builtin` assumes `exit` needs no `ret` after it and that print output is flushed (direct syscall).
- Tail-call programs (100k deep) may overflow the 16 MiB stack under `--no-opt`; run them both ways.
