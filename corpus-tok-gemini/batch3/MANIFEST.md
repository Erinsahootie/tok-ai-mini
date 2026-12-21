
| ID | Filename | Category & Corner Tested | Expected stdout | Exit | Trap / Compile |
|---|---|---|---|---|---|
| 148 | 148_bce_provable_basic.tok | BCE: Basic `for i in 0..len(xs)` read/write | `30` | 0 | none |
| 149 | 149_bce_mutated_loop_var_trap.tok | BCE trap: `i` mutated inside loop (`i += 5`) | `""` | 1 | `trap: index out of bounds` |
| 150 | 150_bce_reassigned_slice_shorter.tok | BCE trap: `xs` reassigned inside loop to shorter slice | `""` | 1 | `trap: index out of bounds` |
| 151 | 151_bce_reassigned_slice_longer.tok | BCE: `xs` reassigned inside loop to longer slice | `100` | 0 | none |
| 152 | 152_bce_i_plus_one_trap.tok | BCE trap: `xs[i + 1]` inside `0..len(xs)` | `""` | 1 | `trap: index out of bounds` |
| 153 | 153_bce_i_minus_one_trap.tok | BCE trap: `xs[i - 1]` inside `0..len(xs)` | `""` | 1 | `trap: index out of bounds` |
| 154 | 154_bce_offset_guard_safe.tok | BCE: `for i in 0..(len(xs) - 1)` accessing `xs[i]` and `xs[i + 1]` | `15` | 0 | none |
| 155 | 155_bce_sub_view_read_safe.tok | BCE: `sub(xs, i, len(xs))` inside `0..len(xs)` | `9` | 0 | none |
| 156 | 156_bce_sub_view_oob_hi_trap.tok | BCE trap: `sub(xs, i, i + 2)` inside `0..len(xs)` | `""` | 1 | `trap: index out of bounds` |
| 157 | 157_bce_sub_view_lo_gt_hi_trap.tok | BCE trap: `sub(xs, 2, i)` inside `0..len(xs)` (`lo > hi`) | `""` | 1 | `trap: index out of bounds` |
| 158 | 158_bce_sub_view_negative_lo_trap.tok | BCE trap: `sub(xs, i - 1, len(xs))` inside `0..len(xs)` | `""` | 1 | `trap: index out of bounds` |
| 159 | 159_bce_sub_view_mutate_parent.tok | BCE + aliasing: Mutating `v := sub(xs, 1, 3)` updates parent `xs` | `1,20,30,4` | 0 | none |
| 160 | 160_bce_shadowed_i.tok | BCE trap: `if true` scope shadows `i := 99` and indexes `xs[i]` | `""` | 1 | `trap: index out of bounds` |
| 161 | 161_bce_shadowed_slice.tok | BCE trap: `if true` scope shadows `xs := [1]` and indexes `xs[i]` | `""` | 1 | `trap: index out of bounds` |
| 162 | 162_bce_literal_index_oob_trap.tok | BCE trap: Known-length literal `[10, 20, 30][3]` | `""` | 1 | `trap: index out of bounds` |
| 163 | 163_bce_literal_neg_index_trap.tok | BCE trap: Known-length literal `[10, 20, 30][-1]` | `""` | 1 | `trap: index out of bounds` |
| 164 | 164_vec_i64_map_add_sub.tok | Vec SSE2: `i64` elementwise `+` and `-` across odd length 7 | `12,24,36,48,60,72,84` | 0 | none |
| 165 | 165_vec_i64_bitwise_ops.tok | Vec SSE2: `i64` elementwise `&`, `|`, `^` across length 5 | `0,2,0,0,0` | 0 | none |
| 166 | 166_vec_i64_sum_reduction.tok | Vec SSE2: `i64` sum reduction across length 9 with negatives | `45` | 0 | none |
| 167 | 167_vec_f64_ops_and_scaled.tok | Vec SSE2: `f64` scaled `a[i] = b[i] * c[i] + d[i]` across length 5 | `7.5,14.5,23.5,34.5,47.5` | 0 | none |
| 168 | 168_vec_f64_order_preserved.tok | Vec SSE2: `f64` sum reduction must NOT reassociate | `0.0` | 0 | none |
| 169 | 169_vec_exact_overlap_inplace.tok | Vec SSE2: Exact-overlap in-place `a[i] = a[i] + b[i]` and `a[i] ^ a[i]` | `0,0,0,0,0` | 0 | none |
| 170 | 170_vec_shifted_overlap_forward.tok | Vec fallback: Forward shifted overlap `dst = sub(buf, 1, 6)`, `src = sub(buf, 0, 5)` | `1,1,1,1,1,1` | 0 | none |
| 171 | 171_vec_shifted_overlap_backward.tok | Vec fallback: Backward shifted overlap `dst = sub(buf, 0, 5)`, `src = sub(buf, 1, 6)` | `2,3,4,5,6,6` | 0 | none |
| 172 | 172_vec_partial_overlap_2elem.tok | Vec fallback: 2-element shifted overlap `dst = sub(buf, 2, 6)`, `src = sub(buf, 0, 4)` | `1,2,10,11,19,20` | 0 | none |
| 173 | 173_vec_short_source_trap.tok | Vec fallback trap: `len(src)  u8` function | — | non-0 | compile error |
