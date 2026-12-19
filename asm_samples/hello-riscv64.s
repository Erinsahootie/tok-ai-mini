.section .text
.globl _start
# tok line 1: // hello.tok — smallest useful Tok program
__init_globals:
  addi sp, sp, -80
  sd ra, 72(sp)
  sd s0, 64(sp)
  addi s0, sp, 80
  li a0, 0
.Lret1:
  ld ra, 72(sp)
  ld s0, 64(sp)
  addi sp, sp, 80
  ret
# tok line 2: fn main() !io {
tok_main:
  addi sp, sp, -80
  sd ra, 72(sp)
  sd s0, 64(sp)
  addi s0, sp, 80
# tok line 3: print("hello from tok/n")
  la a0, .Lstr0
  li a1, 15
  call __print_str
  li a0, 0
.Lret2:
  ld ra, 72(sp)
  ld s0, 64(sp)
  addi sp, sp, 80
  ret
# runtime: _start, UART print, arena, traps
_start:
  li t0, 0x6000
  csrs mstatus, t0
  la sp, __stack_top
  call __init_globals
  call tok_main
  mv a1, a0
  li a0, 0xdead
  ebreak
__print_str:
  li t0, 0x10000000
  mv t1, a0
  mv t2, a1
.Lps_loop:
  beqz t2, .Lps_done
  lbu t3, 0(t1)
  sb t3, 0(t0)
  addi t1, t1, 1
  addi t2, t2, -1
  j .Lps_loop
.Lps_done:
  ret
__print_i64:
  addi sp, sp, -64
  sd ra, 56(sp)
  mv t0, a0
  addi t1, sp, 48
  bgez t0, .Lpi_pos
  li a0, 45
  li t3, 0x10000000
  sb a0, 0(t3)
  neg t0, t0
.Lpi_pos:
  bnez t0, .Lpi_loop
  addi t1, t1, -1
  li t3, 48
  sb t3, 0(t1)
  j .Lpi_out
.Lpi_loop:
  beqz t0, .Lpi_out
  li t3, 10
  remu t4, t0, t3
  divu t0, t0, t3
  addi t4, t4, 48
  addi t1, t1, -1
  sb t4, 0(t1)
  j .Lpi_loop
.Lpi_out:
  mv a0, t1
  addi a1, sp, 48
  sub a1, a1, t1
  call __print_str
  ld ra, 56(sp)
  addi sp, sp, 64
  ret
__print_bool:
  beqz a0, .Lpb_f
  la a0, .Lmsg_true
  li a1, 4
  j __print_str
.Lpb_f:
  la a0, .Lmsg_false
  li a1, 5
  j __print_str
__alloc:
  bltz a0, __trap_alloc
  addi a0, a0, 15
  andi a0, a0, -16
  la t0, __arena_ptr
  ld t1, 0(t0)
  add t2, t1, a0
  la t3, __arena_end
  bgtu t2, t3, __trap_alloc
  sd t2, 0(t0)
  mv a0, t1
  ret
__arena_mark:
  la t0, __arena_ptr
  ld a0, 0(t0)
  la t1, __arena
  sub a0, a0, t1
  ret
__arena_reset:
  bltz a0, __trap_arena
  la t0, __arena_ptr
  ld t1, 0(t0)
  la t2, __arena
  add t3, t2, a0
  bgtu t3, t1, __trap_arena
  sd t3, 0(t0)
  ret
__trap_bounds:
  la a0, .Lmsg_bounds
  li a1, 26
  call __print_str
  li a0, 0xdead
  li a1, 1
  ebreak
__trap_div0:
  la a0, .Lmsg_div0
  li a1, 23
  call __print_str
  li a0, 0xdead
  li a1, 1
  ebreak
__trap_alloc:
  la a0, .Lmsg_alloc
  li a1, 22
  call __print_str
  li a0, 0xdead
  li a1, 1
  ebreak
__trap_arena:
  la a0, .Lmsg_arena
  li a1, 21
  call __print_str
  li a0, 0xdead
  li a1, 1
  ebreak
# host builtins: bare metal has no files/argv
__eprint_str:
  j __print_str
__eprint_i64:
  j __print_i64
__eprint_bool:
  j __print_bool
__exit:
  mv a1, a0
  li a0, 0xdead
  ebreak
__nargs:
  li a0, 0
  ret
__arg:
  li a0, 0
  li a1, 0
  ret
__readfile:
  li a0, 0
  li a1, 0
  ret
__writefile:
  li a0, 0
  ret
# host builtins: tryreadfile/trywritefile (!T)
__tryreadfile:
  addi sp, sp, -32
  sd ra, 24(sp)
  sd s1, 16(sp)
  sd s2, 8(sp)
  call __readfile
  mv s1, a0
  mv s2, a1
  li a0, 24
  call __alloc
  beqz s2, .Ltrf_err
  sd zero, 0(a0)
  sd s1, 8(a0)
  sd s2, 16(a0)
  j .Ltrf_store
.Ltrf_err:
  li t0, 1
  sd t0, 0(a0)
  sd t0, 8(a0)
  sd zero, 16(a0)
.Ltrf_store:
  ld s2, 8(sp)
  ld s1, 16(sp)
  ld ra, 24(sp)
  addi sp, sp, 32
  ret
__trywritefile:
  addi sp, sp, -32
  sd ra, 24(sp)
  sd s1, 16(sp)
  call __writefile
  mv s1, a0
  li a0, 16
  call __alloc
  beqz s1, .Ltwf_err
  sd zero, 0(a0)
  j .Ltwf_store
.Ltwf_err:
  li t0, 1
  sd t0, 0(a0)
.Ltwf_store:
  li t0, 1
  sd t0, 8(a0)
  ld s1, 16(sp)
  ld ra, 24(sp)
  addi sp, sp, 32
  ret
.section .rodata
.Lstr0:
  .byte 104,101,108,108,111,32,102,114,111,109,32,116,111,107,10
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
