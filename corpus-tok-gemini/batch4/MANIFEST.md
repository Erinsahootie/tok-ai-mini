
| ID | Filename | Category & Corner Tested | Expected stdout | Exit | Trap / Compile |
|---|---|---|---|---|---|
| 188 | 188_flt_12_locals_spill.tok | Float reg pressure: 12 live `f64` locals (>8 `xmm8-15`/`fs0-7` slots) across loop | `78.0` | 0 | none |
| 189 | 189_flt_deep_expr_tree.tok | Float reg pressure: Deep nested arithmetic + `sqrt`/`fabs`/`fmin`/`fmax` exceeding temp pool | `14.0` | 0 | none |
| 190 | 190_flt_call_clobber_xmm.tok | Float reg pressure: 10 live `f64` locals preserved across Tok + `extern fn` calls | `55.0` | 0 | none |
| 191 | 191_flt_loop_and_match_bindings.tok | Float reg pressure: `for x in xs` and `match` enum `f64` payload bindings with 8 live locals | `46.5` | 0 | none |
| 192 | 192_flt_ieee_rounding_modes.tok | Float IEEE-754: `round` half-to-even (`2.5->2.0`, `3.5->4.0`, `-2.5->-2.0`), `floor`, `ceil`, `trunc` | `2.0,4.0,-2.0,-3.0,-2.0,-2.0` | 0 | none |
| 193 | 193_flt_signed_zero_and_nan.tok | Float IEEE-754: `sqrt(-0.0)`, `fmin(-0.0, 0.0)`, `fmax(-0.0, 0.0)`, `fmin(1.0, nan)`, `sqrt(-1.0)` | `-0.0,-0.0,0.0,nan,nan` | 0 | none |
| 194 | 194_flt_large_2pow52_passthrough.tok | Float IEEE-754: `|x| >= 2^52` (`4503599627370496.5` -> `4.5036e15`) passed unchanged | `4.5036e15` | 0 | none |
| 195 | 195_flt_no_reassociation.tok | Float determinism: `(1e16 + 1.0) - 1e16 == 0.0` vs `1e16 + (1.0 - 1e16) == 0.0` | `0.0,0.0` | 0 | none |
| 196 | 196_flt_8_args_plus_locals.tok | Float reg pressure: CORRECTED (as delivered 8 f64 + depth = 9 arg registers, x86_64 subset allows 6; rewritten 6 f64 params + global depth + 8 locals, recursive) | `90.0` | 0 | none |
| 197 | 197_flt_int_conversions_trunc.tok | Float conversions: `i64(f)`, `i32(f)`, `u8(f)` truncating toward zero + `f64(i)` | `-3,3,255,42.0` | 0 | none |
| 198 | 198_flt_div_zero_no_trap.tok | Float div-by-zero: `1.0 / 0.0`, `-1.0 / 0.0`, `0.0 / 0.0` produce IEEE `inf/-inf/nan` without trap | `inf,-inf,nan` | 0 | none |
| 199 | 199_flt_print_formatting.tok | Float formatting: `0.0`, `-0.0`, `3.75`, `7.0`, `0.0001`, `0.00009`, `1e15` | `0.0,-0.0,3.75,7.0,0.0001,9.0e-5,1.0e15` | 0 | none |
| 200 | 200_reject_flt_modulo.tok | Must-reject: `%` operator on `f64` | - | non-0 | compile error |
| 201 | 201_reject_flt_int_var_mix.tok | Must-reject: Adding `i64` variable and `f64` variable without explicit `f64(x)` | - | non-0 | compile error |
| 202 | 202_reject_sqrt_on_i64_var.tok | Must-reject: Calling `sqrt(n)` on `i64` variable | - | non-0 | compile error |
| 203 | 203_reject_bitwise_on_f64.tok | Must-reject: Bitwise `&` on `f64` | - | non-0 | compile error |
| 204 | 204_abi_struct_padding_offsets.tok | Struct layout: `u8`, `i32`, `u8`, `i64` field byte offsets via `addr(p.field) - addr(p)` | `0,4,8,16` | 0 | none |
| 205 | 205_abi_c_memcpy_struct.tok | Struct C-ABI: `extern fn memcpy` copying struct via `addr(a)` / `addr(b)` | `77,88` | 0 | none |
| 206 | 206_abi_c_memset_and_slice_elem.tok | Struct C-ABI: `extern fn memset` on `addr(xs[1])` mutating middle struct in slice | `10,0,30` | 0 | none |
| 207 | 207_abi_c_modf_frexp_outptrs.tok | C-ABI out-pointers: `extern fn modf` (`f64*`) and `frexp` (`i32*`) via `addr()` | `3.0,0.25,0.75,3` | 0 | none |
| 208 | 208_abi_c_slice_as_ptr_len.tok | C-ABI slice crossing: `[]u8` passed as `(ptr, len)` to `extern fn memcmp` | `0` | 0 | none |
| 209 | 209_abi_large_struct_sret_copy.tok | Calling convention: >16-byte struct passed by value (caller copy) and returned (`sret`) | `10,20,30,40` | 0 | none |
| 210 | 210_abi_enum_tag_payload_layout.tok | Enum layout: tag at offset 0, payload at offset 8 verified via `addr()` + `memcpy` | `1,999` | 0 | none |
| 211 | 211_abi_nested_struct_alignment.tok | Struct layout: Nested struct alignment and total stride in `[]Outer` slice | `24` | 0 | none |
| 212 | 212_abi_struct_value_no_alias.tok | Value semantics: Assigning struct, passing to fn, and `for p in xs` make independent copies | `1,2,3` | 0 | none |
| 213 | 213_reject_addr_scalar_local.tok | Must-reject: `addr(x)` on scalar local `i64` | - | non-0 | compile error |
| 214 | 214_reject_addr_f64_local.tok | Must-reject: `addr(f)` on scalar local `f64` | - | non-0 | compile error |
| 215 | 215_reject_extern_struct_by_val.tok | Must-reject: `extern fn` taking struct by value | - | non-0 | compile error |
| 216 | 216_reject_extern_return_slice.tok | Must-reject: `extern fn` returning `[]u8` slice | - | non-0 | compile error |
| 217 | 217_reject_main_return_struct.tok | Must-reject: `main` returning an aggregate struct | - | non-0 | compile error |
| 218 | 218_reject_self_recursive_struct.tok | Must-reject: Struct containing itself by value | - | non-0 | compile error |
| 219 | 219_xtarget_twos_comp_edge.tok | Cross-target parity: `i64`/`i32`/`u8` wrapping, negative div/mod truncation toward zero | `-3,-1,44,255` | 0 | none |
| 220 | 220_xtarget_shift_mask_6bit.tok | Cross-target parity: `<<` and arithmetic `>>` with shift counts `0, 63, 64, -1, 129` | `1,2,-1,-2,2` | 0 | none |
| 221 | 221_xtarget_bitwise_precedence.tok | Cross-target parity: Rust-like precedence `x & 0xff == 0` and `a << 1 + 2` | `1,16` | 0 | none |
| 222 | 222_xtarget_arena_mark_reset.tok | Cross-target parity: `arena_mark()` and `arena_reset()` reuse across 50 iterations | `1225` | 0 | none |
| 223 | 223_xtarget_error_val_propagate.tok | Cross-target parity: `!T` `ok`/`err` and postfix `?` propagation + `match` | `42,99` | 0 | none |
| 224 | 224_xtarget_enum_recursive_slice.tok | Cross-target parity: Recursive tree via `[]Tree` slice + exhaustive `match` (CORRECTED: match-expression arms are single expressions, block arm rewritten via `sum_kids` helper) | `15` | 0 | none |
| 225 | 225_xtarget_stage1_math_parity.tok | Cross-target parity: Stage-1 hardware math `sqrt`, `fabs`, `floor`, `ceil`, `round`, `trunc`, `fmin`, `fmax` | `5.0,3.5,2.0,3.0,2.0,-2.0,-4.0,9.0` | 0 | none |
| 226 | 226_xtarget_short_circuit_effects.tok | Cross-target parity: `&&` and `||` short-circuiting prevents side effects and div-by-zero | `1,2` | 0 | none |
| 227 | 227_xtarget_exit_code_low_byte.tok | Cross-target parity: `main() -> i64` returning `300` exits with low byte `44` | `ok` | 44 | none |
