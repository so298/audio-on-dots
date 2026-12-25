#!/usr/bin/env python3
"""Emit exact register-allocated x86-64 AVX512 VNNI microkernels.
Integer subgroup accumulation, scale correction and per-K FP32 FMA order
match the original C++ kernels. Kernel offsets asserted in caller header.
No model data in assembly; all weights and activations are pointer inputs.
"""
from pathlib import Path
s=[".intel_syntax noprefix",".text",".p2align 6",".globl pair4_asm",".type pair4_asm,@function","pair4_asm:",
   "mov r10, QWORD PTR [rsp+8]","movzx eax, BYTE PTR [rsp+16]",
   "mov r8d, r8d", "imul r11,r8,384","push r12","push r13","test eax,eax","jz .Lpzero"]
for t in range(4):
 s += [f"vmovaps zmm{t}, ZMMWORD PTR [r9+{64*t}]",f"vmovaps zmm{4+t}, ZMMWORD PTR [r10+{64*t}]"]
s += ["jmp .Lpblock",".Lpzero:"]
for t in range(8):s += [f"vpxord zmm{t},zmm{t},zmm{t}"]
s += [".Lpblock:","xor r12d,r12d","xor r13d,r13d"]
for t in range(8,16):s += [f"vpxord zmm{t},zmm{t},zmm{t}"]
s += [".Lpsub:"]
for t in range(16,24):s += [f"vpxord zmm{t},zmm{t},zmm{t}"]
for k in range(8):
 s += [f"vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+{k*64}]",f"vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+{k*64}]"]
 for t in range(4):
  s += [f"vpbroadcastd zmm26, DWORD PTR [rdx+r13+{64+t*384+4*k}]",
        f"vpdpbusd zmm{16+t},zmm24,zmm26",f"vpdpbusd zmm{20+t},zmm25,zmm26"]
s += ["vpmovsxbd zmm27, XMMWORD PTR [rdi+r13+4096]","vpmovsxbd zmm28, XMMWORD PTR [rsi+r13+4096]"]
for t in range(4):
 s += [f"vpmulld zmm{16+t},zmm{16+t},zmm27",f"vpaddd zmm{8+t},zmm{8+t},zmm{16+t}",
       f"vpmulld zmm{20+t},zmm{20+t},zmm28",f"vpaddd zmm{12+t},zmm{12+t},zmm{20+t}"]
s += ["add r12,512","add r13,32","cmp r12,4096","jne .Lpsub",
      "vmovaps zmm20, ZMMWORD PTR [rdi+5120]","vmovaps zmm21, ZMMWORD PTR [rdi+5184]",
      "vmovaps zmm22, ZMMWORD PTR [rsi+5120]","vmovaps zmm23, ZMMWORD PTR [rsi+5184]"]
for t in range(4):
 s+=["vpxord zmm16,zmm16,zmm16","vpxord zmm17,zmm17,zmm17"]
 for k in range(4):
  s+=[f"vmovdqa64 zmm24, ZMMWORD PTR [rdi+{4608+64*k}]",
      f"vmovdqa64 zmm25, ZMMWORD PTR [rsi+{4608+64*k}]",
      f"vpbroadcastd zmm26, DWORD PTR [rdx+{352+t*384+4*k}]",
      "vpdpwssd zmm16,zmm24,zmm26","vpdpwssd zmm17,zmm25,zmm26"]
 s+=[f"vcvtdq2ps zmm18,zmm{8+t}",f"vcvtdq2ps zmm19,zmm{12+t}",
     "vmulps zmm18,zmm18,zmm20","vmulps zmm19,zmm19,zmm22",
     "vcvtdq2ps zmm16,zmm16","vcvtdq2ps zmm17,zmm17",
     "vfnmadd231ps zmm18,zmm16,zmm21","vfnmadd231ps zmm19,zmm17,zmm23",
     f"vbroadcastss zmm26,DWORD PTR [rdx+{t*384}]",
     f"vfmadd231ps zmm{t},zmm18,zmm26",f"vfmadd231ps zmm{4+t},zmm19,zmm26"]
s += ["add rdi,5248","add rsi,5248","add rdx,r11","dec ecx","jnz .Lpblock"]
for t in range(4):
 s += [f"vmovaps ZMMWORD PTR [r9+{64*t}],zmm{t}",f"vmovaps ZMMWORD PTR [r10+{64*t}],zmm{4+t}"]
s += ["vzeroupper","pop r13","pop r12","ret",".size pair4_asm,.-pair4_asm",
      ".p2align 6",".globl turn8_asm",".type turn8_asm,@function","turn8_asm:",
      "mov ecx,ecx","imul r10,rcx,4416","push r12","push r13","push r14","test r9b,r9b","jz .Lqzero"]
for m in range(8):s += [f"vmovaps zmm{m}, ZMMWORD PTR [r8+{m*64}]"]
s += ["jmp .Lqblock",".Lqzero:"]
for m in range(8):s += [f"vpxord zmm{m},zmm{m},zmm{m}"]
s += [".Lqblock:","xor r12d,r12d","xor r13d,r13d","xor r14d,r14d"]
for m in range(8,16):s += [f"vpxord zmm{m},zmm{m},zmm{m}"]
s += [".Lqsub:"]
for m in range(16,24):s += [f"vpxord zmm{m},zmm{m},zmm{m}"]
for k in range(4):
 s += [f"vmovdqa64 zmm24,ZMMWORD PTR [rsi+r12+{64*k}]"]
 for m in range(8):
  s += [f"vpdpbusd zmm{16+m},zmm24,DWORD PTR [rdi+r13+{m*384+k*4}]{{1to16}}"]
for m in range(8):
 s += [f"vpmulld zmm{16+m},zmm{16+m},DWORD PTR [rdi+r14+{m*384+256}]{{1to16}}",
       f"vpaddd zmm{8+m},zmm{8+m},zmm{16+m}"]
s += ["add r12,256","add r13,16","add r14,4","cmp r12,4096","jne .Lqsub",
      "vmovaps zmm24,ZMMWORD PTR [rsi+4352]"]
for m in range(8):
 s += [f"vpsubd zmm{8+m},zmm{8+m},DWORD PTR [rdi+{m*384+320}]{{1to16}}",
       f"vcvtdq2ps zmm{8+m},zmm{8+m}",
       f"vmulps zmm{8+m},zmm{8+m},DWORD PTR [rdi+{m*384+340}]{{1to16}}",
       f"vfmadd231ps zmm{m},zmm{8+m},zmm24"]
s += ["add rdi,3072","add rsi,r10","dec edx","jnz .Lqblock"]
for m in range(8):s += [f"vmovaps ZMMWORD PTR [r8+{64*m}],zmm{m}"]
s += ["vzeroupper","pop r14","pop r13","pop r12","ret",".size turn8_asm,.-turn8_asm",
      '.section .note.GNU-stack,"",@progbits']
Path("kernels.S").write_text("\n".join(s)+"\n")
