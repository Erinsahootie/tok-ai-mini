.intel_syntax noprefix
.section .text
.globl _start
# tok line 1: // strings.tok — []u8 manipulation, arena alloc, mutation
__init_globals:
  push rbp
  mov rbp, rsp
  sub rsp, 64
  mov rax, 0
.Lret1:
  mov rsp, rbp
  pop rbp
  ret
# tok line 2: fn count_vowels(s:[]u8) -> i64 {
count_vowels:
  push rbp
  mov rbp, rsp
  sub rsp, 128
  mov [rbp-88], rbx
  mov [rbp-96], r12
  mov [rbp-104], r13
  mov [rbp-32], rdi
  mov [rbp-24], rsi
# tok line 3: n := 0
  mov rax, 0
  mov rbx, rax
# tok line 4: for c in s {
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  mov [rbp-40], rax
  mov [rbp-48], rdx
  mov rax, 0
  mov r12, rax
.Lfor3:
  cmp r12, [rbp-48]
  jge .Lendfor5
  mov rcx, [rbp-40]
  mov rax, r12
  lea rax, [rcx+rax]
  movzx rax, byte ptr [rax]
  mov r13, rax
# tok line 5: if c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' {
  mov rax, r13
  push rax
  mov rax, 97
  pop rcx
  cmp rcx, rax
  sete al
  movzx rax, al
  test rax, rax
  jnz .Llogic16
  mov rax, r13
  push rax
  mov rax, 101
  pop rcx
  cmp rcx, rax
  sete al
  movzx rax, al
  jmp .Llogicend15
.Llogic16:
  mov rax, 1
.Llogicend15:
  test rax, rax
  jnz .Llogic17
  mov rax, r13
  push rax
  mov rax, 105
  pop rcx
  cmp rcx, rax
  sete al
  movzx rax, al
  jmp .Llogicend13
.Llogic17:
  mov rax, 1
.Llogicend13:
  test rax, rax
  jnz .Llogic18
  mov rax, r13
  push rax
  mov rax, 111
  pop rcx
  cmp rcx, rax
  sete al
  movzx rax, al
  jmp .Llogicend11
.Llogic18:
  mov rax, 1
.Llogicend11:
  test rax, rax
  jnz .Llogic19
  mov rax, r13
  push rax
  mov rax, 117
  pop rcx
  cmp rcx, rax
  sete al
  movzx rax, al
  jmp .Llogicend9
.Llogic19:
  mov rax, 1
.Llogicend9:
  test rax, rax
  jz .Lelse6
# tok line 6: n += 1
  mov rax, 1
  add rbx, rax
  jmp .Lendif7
.Lelse6:
.Lendif7:
.Lcont4:
  add r12, 1
  jmp .Lfor3
.Lendfor5:
# tok line 9: ret n
  mov rax, rbx
.Lret2:
  mov rbx, [rbp-88]
  mov r12, [rbp-96]
  mov r13, [rbp-104]
  mov rsp, rbp
  pop rbp
  ret
# tok line 11: fn main() !io {
tok_main:
  push rbp
  mov rbp, rsp
  sub rsp, 112
  mov [rbp-88], rbx
# tok line 12: word := "assembly"
  lea rax, [rip+.Lstr0]
  mov rdx, 8
  mov [rbp-32], rax
  mov [rbp-24], rdx
# tok line 13: print(word)
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  call __print_str
# tok line 14: print(" len=")
  lea rax, [rip+.Lstr1]
  mov rdx, 5
  call __print_str
# tok line 15: print(len(word))
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  mov rax, rdx
  call __print_i64
# tok line 16: print(" vowels=")
  lea rax, [rip+.Lstr2]
  mov rdx, 8
  call __print_str
# tok line 17: print(count_vowels(word))
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  push rax
  mov rsi, rdx
  pop rdi
  call count_vowels
  call __print_i64
# tok line 18: print("/nreversed=")
  lea rax, [rip+.Lstr3]
  mov rdx, 10
  call __print_str
# tok line 19: rev := alloc(u8, len(word))
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  mov rax, rdx
  push rax
  imul rax, rax, 1
  call __alloc
  pop rdx
  mov [rbp-48], rax
  mov [rbp-40], rdx
# tok line 20: i := 0
  mov rax, 0
  mov rbx, rax
# tok line 21: for i < len(word) {
.Lfor21:
  mov rax, rbx
  push rax
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  mov rax, rdx
  pop rcx
  cmp rcx, rax
  setl al
  movzx rax, al
  test rax, rax
  jz .Lendfor22
# tok line 22: rev[i] = word[len(word) - 1 - i]
  mov rax, [rbp-48]
  mov rdx, [rbp-40]
  push rax
  push rdx
  mov rax, rbx
  pop rcx
  pop rdx
  cmp rax, rcx
  jae __trap_bounds
  lea rax, [rdx+rax]
  push rax
  mov rax, [rbp-32]
  mov rdx, [rbp-24]
  mov rax, rdx
  push rax
  mov rax, 1
  pop rcx
  xchg rax, rcx
  sub rax, rcx
  push rax
  mov rax, rbx
  pop rcx
  xchg rax, rcx
  sub rax, rcx
  cmp rax, [rbp-24]
  jae __trap_bounds
  mov rcx, [rbp-32]
  movzx rax, byte ptr [rcx+rax]
  pop rcx
  mov [rcx], al
# tok line 23: i += 1
  mov rax, 1
  add rbx, rax
  jmp .Lfor21
.Lendfor22:
# tok line 25: print(rev)
  mov rax, [rbp-48]
  mov rdx, [rbp-40]
  call __print_str
# tok line 26: print("/n")
  lea rax, [rip+.Lstr4]
  mov rdx, 1
  call __print_str
  mov rax, 0
.Lret20:
  mov rbx, [rbp-88]
  mov rsp, rbp
  pop rbp
  ret
# runtime: _start, write(2) print, arena, traps
_start:
  mov rax, [rsp]
  mov [rip+__argc], rax
  lea rax, [rsp+8]
  mov [rip+__argv], rax
  lea rsp, [rip+__stack_top]
  call __init_globals
  call tok_main
  mov rdi, rax
  mov rax, 60
  syscall
__print_str:
  mov rsi, rax
  mov rdi, [rip+__out_fd]
  mov rax, 1
  syscall
  ret
__eprint_str:
  mov qword ptr [rip+__out_fd], 2
  call __print_str
  mov qword ptr [rip+__out_fd], 1
  ret
__eprint_i64:
  mov qword ptr [rip+__out_fd], 2
  call __print_i64
  mov qword ptr [rip+__out_fd], 1
  ret
__eprint_bool:
  mov qword ptr [rip+__out_fd], 2
  call __print_bool
  mov qword ptr [rip+__out_fd], 1
  ret
__print_i64:
  sub rsp, 64
  mov rcx, rax
  lea rsi, [rsp+48]
  test rcx, rcx
  jns .Lpi_pos
  push rcx
  push rsi
  lea rax, [rip+.Lminus]
  mov rdx, 1
  call __print_str
  pop rsi
  pop rcx
  neg rcx
.Lpi_pos:
  test rcx, rcx
  jnz .Lpi_loop
  dec rsi
  mov byte ptr [rsi], 48
  jmp .Lpi_out
.Lpi_loop:
  test rcx, rcx
  jz .Lpi_out
  mov rax, rcx
  xor rdx, rdx
  mov r8, 10
  div r8
  add rdx, 48
  dec rsi
  mov [rsi], dl
  mov rcx, rax
  jmp .Lpi_loop
.Lpi_out:
  lea rdx, [rsp+48]
  sub rdx, rsi
  mov rax, rsi
  call __print_str
  add rsp, 64
  ret
.section .rodata
.Lminus:
  .byte 45
.section .text
__print_bool:
  test rax, rax
  jz .Lpb_f
  lea rax, [rip+.Lmsg_true]
  mov rdx, 4
  jmp __print_str
.Lpb_f:
  lea rax, [rip+.Lmsg_false]
  mov rdx, 5
  jmp __print_str
__alloc:
  test rax, rax
  js __trap_alloc
  add rax, 15
  and rax, -16
  mov rcx, [rip+__arena_ptr]
  lea rdx, [rcx+rax]
  lea r8, [rip+__arena_end]
  cmp rdx, r8
  ja __trap_alloc
  mov [rip+__arena_ptr], rdx
  mov rax, rcx
  ret
__arena_mark:
  mov rax, [rip+__arena_ptr]
  lea rcx, [rip+__arena]
  sub rax, rcx
  ret
__arena_reset:
  test rax, rax
  js __trap_arena
  lea rcx, [rip+__arena]
  lea rdx, [rcx+rax]
  cmp rdx, [rip+__arena_ptr]
  ja __trap_arena
  mov [rip+__arena_ptr], rdx
  ret
__trap_bounds:
  lea rax, [rip+.Lmsg_bounds]
  mov rdx, 26
  call __print_str
  mov rdi, 1
  mov rax, 60
  syscall
__trap_div0:
  lea rax, [rip+.Lmsg_div0]
  mov rdx, 23
  call __print_str
  mov rdi, 1
  mov rax, 60
  syscall
__trap_alloc:
  lea rax, [rip+.Lmsg_alloc]
  mov rdx, 22
  call __print_str
  mov rdi, 1
  mov rax, 60
  syscall
__trap_arena:
  lea rax, [rip+.Lmsg_arena]
  mov rdx, 21
  call __print_str
  mov rdi, 1
  mov rax, 60
  syscall
# host builtins: exit/nargs/arg/readfile/writefile
__exit:
  mov rdi, rax
  mov rax, 60
  syscall
__nargs:
  mov rax, [rip+__argc]
  ret
__arg:
  cmp rax, [rip+__argc]
  jae .Larg_empty
  mov rcx, [rip+__argv]
  mov rax, [rcx+rax*8]
  xor rdx, rdx
.Larg_len:
  cmp byte ptr [rax+rdx], 0
  je .Larg_done
  inc rdx
  jmp .Larg_len
.Larg_done:
  ret
.Larg_empty:
  xor rax, rax
  xor rdx, rdx
  ret
__readfile:
  push rbx
  push r12
  push r13
  push r14
  sub rsp, 1200
  cmp rdx, 1024
  jae .Lrf_fail
  xor rcx, rcx
.Lrf_copy:
  cmp rcx, rdx
  jae .Lrf_copied
  mov r8b, [rax+rcx]
  mov [rsp+rcx], r8b
  inc rcx
  jmp .Lrf_copy
.Lrf_copied:
  mov byte ptr [rsp+rcx], 0
  mov rax, 257
  mov rdi, -100
  mov rsi, rsp
  xor rdx, rdx
  xor r10, r10
  syscall
  test rax, rax
  js .Lrf_fail
  mov rbx, rax
  mov rax, 5
  mov rdi, rbx
  lea rsi, [rsp+1024]
  syscall
  test rax, rax
  js .Lrf_closefail
  mov r12, [rsp+1072]
  cmp r12, 0
  jle .Lrf_closefail
  mov rax, r12
  call __alloc
  mov r13, rax
  xor r14, r14
.Lrf_read:
  cmp r14, r12
  jae .Lrf_done
  xor rax, rax
  mov rdi, rbx
  lea rsi, [r13+r14]
  mov rdx, r12
  sub rdx, r14
  syscall
  test rax, rax
  jle .Lrf_done
  add r14, rax
  jmp .Lrf_read
.Lrf_done:
  mov rax, 3
  mov rdi, rbx
  syscall
  mov rax, r13
  mov rdx, r14
  jmp .Lrf_out
.Lrf_closefail:
  mov rax, 3
  mov rdi, rbx
  syscall
.Lrf_fail:
  xor rax, rax
  xor rdx, rdx
.Lrf_out:
  add rsp, 1200
  pop r14
  pop r13
  pop r12
  pop rbx
  ret
__writefile:
  push rbx
  push r12
  push r13
  push r14
  sub rsp, 1032
  mov r12, rdx
  mov r13, rcx
  xor r14, r14
  cmp rsi, 1024
  jae .Lwf_fail
  xor rcx, rcx
.Lwf_copy:
  cmp rcx, rsi
  jae .Lwf_copied
  mov r8b, [rdi+rcx]
  mov [rsp+rcx], r8b
  inc rcx
  jmp .Lwf_copy
.Lwf_copied:
  mov byte ptr [rsp+rcx], 0
  mov rax, 257
  mov rdi, -100
  mov rsi, rsp
  mov rdx, 577
  mov r10, 420
  syscall
  test rax, rax
  js .Lwf_fail
  mov rbx, rax
.Lwf_write:
  cmp r14, r13
  jae .Lwf_done
  mov rax, 1
  mov rdi, rbx
  lea rsi, [r12+r14]
  mov rdx, r13
  sub rdx, r14
  syscall
  test rax, rax
  jle .Lwf_closefail
  add r14, rax
  jmp .Lwf_write
.Lwf_done:
  mov rax, 3
  mov rdi, rbx
  syscall
  mov rax, 1
  jmp .Lwf_out
.Lwf_closefail:
  mov rax, 3
  mov rdi, rbx
  syscall
.Lwf_fail:
  xor rax, rax
.Lwf_out:
  add rsp, 1032
  pop r14
  pop r13
  pop r12
  pop rbx
  ret
# host builtins: tryreadfile/trywritefile (!T)
__tryreadfile:
  push rbx
  push r12
  call __readfile
  mov rbx, rax
  mov r12, rdx
  mov rax, 24
  call __alloc
  test r12, r12
  jz .Ltrf_err
  mov qword ptr [rax], 0
  mov [rax+8], rbx
  mov [rax+16], r12
  jmp .Ltrf_store
.Ltrf_err:
  mov qword ptr [rax], 1
  mov qword ptr [rax+8], 1
  mov qword ptr [rax+16], 0
.Ltrf_store:
  pop r12
  pop rbx
  ret
__trywritefile:
  push rbx
  call __writefile
  mov rbx, rax
  mov rax, 16
  call __alloc
  test rbx, rbx
  jz .Ltwf_err
  mov qword ptr [rax], 0
  mov qword ptr [rax+8], 1
  jmp .Ltwf_out
.Ltwf_err:
  mov qword ptr [rax], 1
  mov qword ptr [rax+8], 1
.Ltwf_out:
  pop rbx
  ret
.section .rodata
.Lstr0:
  .byte 97,115,115,101,109,98,108,121
.Lstr1:
  .byte 32,108,101,110,61
.Lstr2:
  .byte 32,118,111,119,101,108,115,61
.Lstr3:
  .byte 10,114,101,118,101,114,115,101,100,61
.Lstr4:
  .byte 10
.Lmsg_bounds:
  .byte 116,114,97,112,58,32,105,110,100,101,120,32,111,117,116,32,111,102,32,98,111,117,110,100,115,10
.Lmsg_bounds_len = 26
.Lmsg_div0:
  .byte 116,114,97,112,58,32,100,105,118,105,115,105,111,110,32,98,121,32,122,101,114,111,10
.Lmsg_div0_len = 23
.Lmsg_alloc:
  .byte 116,114,97,112,58,32,97,114,101,110,97,32,101,120,104,97,117,115,116,101,100,10
.Lmsg_alloc_len = 22
.Lmsg_arena:
  .byte 116,114,97,112,58,32,98,97,100,32,97,114,101,110,97,32,109,97,114,107,10
.Lmsg_arena_len = 21
.Lmsg_true:
  .byte 116,114,117,101
.Lmsg_true_len = 4
.Lmsg_false:
  .byte 102,97,108,115,101
.Lmsg_false_len = 5
.section .bss
.align 16
__arena: .skip 67108864
__arena_end:
__stack: .skip 16777216
__stack_top:
.section .data
.align 8
__arena_ptr: .quad __arena
__out_fd: .quad 1
__argc: .quad 0
__argv: .quad 0
__ext_saved_rsp: .quad 0
