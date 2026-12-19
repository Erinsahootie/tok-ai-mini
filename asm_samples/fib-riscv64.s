.section .text
.globl _start
# tok line 1: // fib.tok — recursion, slices, a range loop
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
# tok line 2: fn fib(n:i64) -> i64 {
fib:
  addi sp, sp, -96
  sd ra, 88(sp)
  sd s0, 80(sp)
  addi s0, sp, 96
  sd s1, -56(s0)
  mv s1, a0
# tok line 3: if n < 2 { ret n }
  mv a0, s1
  addi sp, sp, -16
  sd a0, 0(sp)
  li a0, 2
  ld t1, 0(sp)
  addi sp, sp, 16
  slt a0, t1, a0
  bnez a0, .Lfarskip1
.Lfar2: auipc t6, %pcrel_hi(.Lelse3)
  jalr x0, %pcrel_lo(.Lfar2)(t6)
.Lfarskip1:
# tok line 3: if n < 2 { ret n }
  mv a0, s1
.Lfar3: auipc t6, %pcrel_hi(.Lret2)
  jalr x0, %pcrel_lo(.Lfar3)(t6)
.Lfar4: auipc t6, %pcrel_hi(.Lendif4)
  jalr x0, %pcrel_lo(.Lfar4)(t6)
.Lelse3:
.Lendif4:
# tok line 4: ret fib(n-1) + fib(n-2)
  mv a0, s1
  addi sp, sp, -16
  sd a0, 0(sp)
  li a0, 1
  ld t1, 0(sp)
  addi sp, sp, 16
  sub a0, t1, a0
  call fib
  addi sp, sp, -16
  sd a0, 0(sp)
  mv a0, s1
  addi sp, sp, -16
  sd a0, 0(sp)
  li a0, 2
  ld t1, 0(sp)
  addi sp, sp, 16
  sub a0, t1, a0
  call fib
  ld t1, 0(sp)
  addi sp, sp, 16
  add a0, t1, a0
.Lfar5: auipc t6, %pcrel_hi(.Lret2)
  jalr x0, %pcrel_lo(.Lfar5)(t6)
.Lret2:
  ld s1, -56(s0)
  ld ra, 88(sp)
  ld s0, 80(sp)
  addi sp, sp, 96
  ret
# tok line 6: fn sum(xs:[]i64) -> i64 {
sum:
  addi sp, sp, -144
  sd ra, 136(sp)
  sd s0, 128(sp)
  addi s0, sp, 144
  sd s1, -88(s0)
  sd s2, -96(s0)
  sd s3, -104(s0)
  sd a0, -32(s0)
  sd a1, -24(s0)
# tok line 7: s := 0
  li a0, 0
  mv s1, a0
# tok line 8: for x in xs { s += x }
  ld a0, -32(s0)
  ld a1, -24(s0)
  sd a0, -40(s0)
  sd a1, -48(s0)
  li a0, 0
  mv s2, a0
.Lfor6:
  ld t0, -48(s0)
  blt s2, t0, .Lfarskip6
.Lfar7: auipc t6, %pcrel_hi(.Lendfor8)
  jalr x0, %pcrel_lo(.Lfar7)(t6)
.Lfarskip6:
  ld t0, -40(s0)
  mv t1, s2
  slli t1, t1, 3
  add a0, t0, t1
  ld a0, 0(a0)
  mv s3, a0
# tok line 8: for x in xs { s += x }
  mv a0, s3
  add s1, s1, a0
.Lcont7:
  addi s2, s2, 1
.Lfar8: auipc t6, %pcrel_hi(.Lfor6)
  jalr x0, %pcrel_lo(.Lfar8)(t6)
.Lendfor8:
# tok line 9: ret s
  mv a0, s1
.Lfar9: auipc t6, %pcrel_hi(.Lret5)
  jalr x0, %pcrel_lo(.Lfar9)(t6)
.Lret5:
  ld s1, -88(s0)
  ld s2, -96(s0)
  ld s3, -104(s0)
  ld ra, 136(sp)
  ld s0, 128(sp)
  addi sp, sp, 144
  ret
# tok line 11: fn main() !io {
tok_main:
  addi sp, sp, -112
  sd ra, 104(sp)
  sd s0, 96(sp)
  addi s0, sp, 112
  sd s1, -72(s0)
# tok line 12: for i in 0..11 {
  li a0, 0
  mv s1, a0
  li a0, 11
  sd a0, -24(s0)
.Lfor10:
  ld t0, -24(s0)
  blt s1, t0, .Lfarskip10
.Lfar11: auipc t6, %pcrel_hi(.Lendfor12)
  jalr x0, %pcrel_lo(.Lfar11)(t6)
.Lfarskip10:
# tok line 13: print(fib(i))
  mv a0, s1
  call fib
  call __print_i64
# tok line 14: print(" ")
  la a0, .Lstr0
  li a1, 1
  call __print_str
.Lcont11:
  addi s1, s1, 1
.Lfar12: auipc t6, %pcrel_hi(.Lfor10)
  jalr x0, %pcrel_lo(.Lfar12)(t6)
.Lendfor12:
# tok line 16: print("/n")
  la a0, .Lstr1
  li a1, 1
  call __print_str
# tok line 17: print("sum=")
  la a0, .Lstr2
  li a1, 4
  call __print_str
# tok line 18: print(sum([10, 20, 12]))
  li a0, 24
  call __alloc
  addi sp, sp, -16
  sd a0, 0(sp)
  li a0, 10
  ld t0, 0(sp)
  sd a0, 0(t0)
  li a0, 20
  ld t0, 0(sp)
  sd a0, 8(t0)
  li a0, 12
  ld t0, 0(sp)
  sd a0, 16(t0)
  ld a0, 0(sp)
  addi sp, sp, 16
  li a1, 3
  call sum
  call __print_i64
# tok line 19: print("/n")
  la a0, .Lstr1
  li a1, 1
  call __print_str
  li a0, 0
.Lret9:
  ld s1, -72(s0)
  ld ra, 104(sp)
  ld s0, 96(sp)
  addi sp, sp, 112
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
  .byte 32
.Lstr1:
  .byte 10
.Lstr2:
  .byte 115,117,109,61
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
