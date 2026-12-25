.intel_syntax noprefix
.text
.p2align 6
.globl pair4_asm
.type pair4_asm,@function
pair4_asm:
mov r10, QWORD PTR [rsp+8]
movzx eax, BYTE PTR [rsp+16]
mov r8d, r8d
imul r11,r8,384
push r12
push r13
test eax,eax
jz .Lpzero
vmovaps zmm0, ZMMWORD PTR [r9+0]
vmovaps zmm4, ZMMWORD PTR [r10+0]
vmovaps zmm1, ZMMWORD PTR [r9+64]
vmovaps zmm5, ZMMWORD PTR [r10+64]
vmovaps zmm2, ZMMWORD PTR [r9+128]
vmovaps zmm6, ZMMWORD PTR [r10+128]
vmovaps zmm3, ZMMWORD PTR [r9+192]
vmovaps zmm7, ZMMWORD PTR [r10+192]
jmp .Lpblock
.Lpzero:
vpxord zmm0,zmm0,zmm0
vpxord zmm1,zmm1,zmm1
vpxord zmm2,zmm2,zmm2
vpxord zmm3,zmm3,zmm3
vpxord zmm4,zmm4,zmm4
vpxord zmm5,zmm5,zmm5
vpxord zmm6,zmm6,zmm6
vpxord zmm7,zmm7,zmm7
.Lpblock:
xor r12d,r12d
xor r13d,r13d
vpxord zmm8,zmm8,zmm8
vpxord zmm9,zmm9,zmm9
vpxord zmm10,zmm10,zmm10
vpxord zmm11,zmm11,zmm11
vpxord zmm12,zmm12,zmm12
vpxord zmm13,zmm13,zmm13
vpxord zmm14,zmm14,zmm14
vpxord zmm15,zmm15,zmm15
.Lpsub:
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vpxord zmm18,zmm18,zmm18
vpxord zmm19,zmm19,zmm19
vpxord zmm20,zmm20,zmm20
vpxord zmm21,zmm21,zmm21
vpxord zmm22,zmm22,zmm22
vpxord zmm23,zmm23,zmm23
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+0]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+0]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+64]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+448]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+832]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1216]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+64]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+64]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+68]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+452]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+836]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1220]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+128]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+128]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+72]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+456]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+840]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1224]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+192]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+192]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+76]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+460]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+844]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1228]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+256]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+256]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+80]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+464]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+848]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1232]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+320]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+320]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+84]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+468]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+852]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1236]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+384]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+384]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+88]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+472]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+856]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1240]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+r12+448]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+r12+448]
vpbroadcastd zmm26, DWORD PTR [rdx+r13+92]
vpdpbusd zmm16,zmm24,zmm26
vpdpbusd zmm20,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+476]
vpdpbusd zmm17,zmm24,zmm26
vpdpbusd zmm21,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+860]
vpdpbusd zmm18,zmm24,zmm26
vpdpbusd zmm22,zmm25,zmm26
vpbroadcastd zmm26, DWORD PTR [rdx+r13+1244]
vpdpbusd zmm19,zmm24,zmm26
vpdpbusd zmm23,zmm25,zmm26
vpmovsxbd zmm27, XMMWORD PTR [rdi+r13+4096]
vpmovsxbd zmm28, XMMWORD PTR [rsi+r13+4096]
vpmulld zmm16,zmm16,zmm27
vpaddd zmm8,zmm8,zmm16
vpmulld zmm20,zmm20,zmm28
vpaddd zmm12,zmm12,zmm20
vpmulld zmm17,zmm17,zmm27
vpaddd zmm9,zmm9,zmm17
vpmulld zmm21,zmm21,zmm28
vpaddd zmm13,zmm13,zmm21
vpmulld zmm18,zmm18,zmm27
vpaddd zmm10,zmm10,zmm18
vpmulld zmm22,zmm22,zmm28
vpaddd zmm14,zmm14,zmm22
vpmulld zmm19,zmm19,zmm27
vpaddd zmm11,zmm11,zmm19
vpmulld zmm23,zmm23,zmm28
vpaddd zmm15,zmm15,zmm23
add r12,512
add r13,32
cmp r12,4096
jne .Lpsub
vmovaps zmm20, ZMMWORD PTR [rdi+5120]
vmovaps zmm21, ZMMWORD PTR [rdi+5184]
vmovaps zmm22, ZMMWORD PTR [rsi+5120]
vmovaps zmm23, ZMMWORD PTR [rsi+5184]
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4608]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4608]
vpbroadcastd zmm26, DWORD PTR [rdx+352]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4672]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4672]
vpbroadcastd zmm26, DWORD PTR [rdx+356]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4736]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4736]
vpbroadcastd zmm26, DWORD PTR [rdx+360]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4800]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4800]
vpbroadcastd zmm26, DWORD PTR [rdx+364]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vcvtdq2ps zmm18,zmm8
vcvtdq2ps zmm19,zmm12
vmulps zmm18,zmm18,zmm20
vmulps zmm19,zmm19,zmm22
vcvtdq2ps zmm16,zmm16
vcvtdq2ps zmm17,zmm17
vfnmadd231ps zmm18,zmm16,zmm21
vfnmadd231ps zmm19,zmm17,zmm23
vbroadcastss zmm26,DWORD PTR [rdx+0]
vfmadd231ps zmm0,zmm18,zmm26
vfmadd231ps zmm4,zmm19,zmm26
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4608]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4608]
vpbroadcastd zmm26, DWORD PTR [rdx+736]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4672]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4672]
vpbroadcastd zmm26, DWORD PTR [rdx+740]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4736]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4736]
vpbroadcastd zmm26, DWORD PTR [rdx+744]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4800]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4800]
vpbroadcastd zmm26, DWORD PTR [rdx+748]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vcvtdq2ps zmm18,zmm9
vcvtdq2ps zmm19,zmm13
vmulps zmm18,zmm18,zmm20
vmulps zmm19,zmm19,zmm22
vcvtdq2ps zmm16,zmm16
vcvtdq2ps zmm17,zmm17
vfnmadd231ps zmm18,zmm16,zmm21
vfnmadd231ps zmm19,zmm17,zmm23
vbroadcastss zmm26,DWORD PTR [rdx+384]
vfmadd231ps zmm1,zmm18,zmm26
vfmadd231ps zmm5,zmm19,zmm26
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4608]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4608]
vpbroadcastd zmm26, DWORD PTR [rdx+1120]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4672]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4672]
vpbroadcastd zmm26, DWORD PTR [rdx+1124]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4736]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4736]
vpbroadcastd zmm26, DWORD PTR [rdx+1128]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4800]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4800]
vpbroadcastd zmm26, DWORD PTR [rdx+1132]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vcvtdq2ps zmm18,zmm10
vcvtdq2ps zmm19,zmm14
vmulps zmm18,zmm18,zmm20
vmulps zmm19,zmm19,zmm22
vcvtdq2ps zmm16,zmm16
vcvtdq2ps zmm17,zmm17
vfnmadd231ps zmm18,zmm16,zmm21
vfnmadd231ps zmm19,zmm17,zmm23
vbroadcastss zmm26,DWORD PTR [rdx+768]
vfmadd231ps zmm2,zmm18,zmm26
vfmadd231ps zmm6,zmm19,zmm26
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4608]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4608]
vpbroadcastd zmm26, DWORD PTR [rdx+1504]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4672]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4672]
vpbroadcastd zmm26, DWORD PTR [rdx+1508]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4736]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4736]
vpbroadcastd zmm26, DWORD PTR [rdx+1512]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vmovdqa64 zmm24, ZMMWORD PTR [rdi+4800]
vmovdqa64 zmm25, ZMMWORD PTR [rsi+4800]
vpbroadcastd zmm26, DWORD PTR [rdx+1516]
vpdpwssd zmm16,zmm24,zmm26
vpdpwssd zmm17,zmm25,zmm26
vcvtdq2ps zmm18,zmm11
vcvtdq2ps zmm19,zmm15
vmulps zmm18,zmm18,zmm20
vmulps zmm19,zmm19,zmm22
vcvtdq2ps zmm16,zmm16
vcvtdq2ps zmm17,zmm17
vfnmadd231ps zmm18,zmm16,zmm21
vfnmadd231ps zmm19,zmm17,zmm23
vbroadcastss zmm26,DWORD PTR [rdx+1152]
vfmadd231ps zmm3,zmm18,zmm26
vfmadd231ps zmm7,zmm19,zmm26
add rdi,5248
add rsi,5248
add rdx,r11
dec ecx
jnz .Lpblock
vmovaps ZMMWORD PTR [r9+0],zmm0
vmovaps ZMMWORD PTR [r10+0],zmm4
vmovaps ZMMWORD PTR [r9+64],zmm1
vmovaps ZMMWORD PTR [r10+64],zmm5
vmovaps ZMMWORD PTR [r9+128],zmm2
vmovaps ZMMWORD PTR [r10+128],zmm6
vmovaps ZMMWORD PTR [r9+192],zmm3
vmovaps ZMMWORD PTR [r10+192],zmm7
vzeroupper
pop r13
pop r12
ret
.size pair4_asm,.-pair4_asm
.p2align 6
.globl turn8_asm
.type turn8_asm,@function
turn8_asm:
mov ecx,ecx
imul r10,rcx,4416
push r12
push r13
push r14
test r9b,r9b
jz .Lqzero
vmovaps zmm0, ZMMWORD PTR [r8+0]
vmovaps zmm1, ZMMWORD PTR [r8+64]
vmovaps zmm2, ZMMWORD PTR [r8+128]
vmovaps zmm3, ZMMWORD PTR [r8+192]
vmovaps zmm4, ZMMWORD PTR [r8+256]
vmovaps zmm5, ZMMWORD PTR [r8+320]
vmovaps zmm6, ZMMWORD PTR [r8+384]
vmovaps zmm7, ZMMWORD PTR [r8+448]
jmp .Lqblock
.Lqzero:
vpxord zmm0,zmm0,zmm0
vpxord zmm1,zmm1,zmm1
vpxord zmm2,zmm2,zmm2
vpxord zmm3,zmm3,zmm3
vpxord zmm4,zmm4,zmm4
vpxord zmm5,zmm5,zmm5
vpxord zmm6,zmm6,zmm6
vpxord zmm7,zmm7,zmm7
.Lqblock:
xor r12d,r12d
xor r13d,r13d
xor r14d,r14d
vpxord zmm8,zmm8,zmm8
vpxord zmm9,zmm9,zmm9
vpxord zmm10,zmm10,zmm10
vpxord zmm11,zmm11,zmm11
vpxord zmm12,zmm12,zmm12
vpxord zmm13,zmm13,zmm13
vpxord zmm14,zmm14,zmm14
vpxord zmm15,zmm15,zmm15
.Lqsub:
vpxord zmm16,zmm16,zmm16
vpxord zmm17,zmm17,zmm17
vpxord zmm18,zmm18,zmm18
vpxord zmm19,zmm19,zmm19
vpxord zmm20,zmm20,zmm20
vpxord zmm21,zmm21,zmm21
vpxord zmm22,zmm22,zmm22
vpxord zmm23,zmm23,zmm23
vmovdqa64 zmm24,ZMMWORD PTR [rsi+r12+0]
vpdpbusd zmm16,zmm24,DWORD PTR [rdi+r13+0]{1to16}
vpdpbusd zmm17,zmm24,DWORD PTR [rdi+r13+384]{1to16}
vpdpbusd zmm18,zmm24,DWORD PTR [rdi+r13+768]{1to16}
vpdpbusd zmm19,zmm24,DWORD PTR [rdi+r13+1152]{1to16}
vpdpbusd zmm20,zmm24,DWORD PTR [rdi+r13+1536]{1to16}
vpdpbusd zmm21,zmm24,DWORD PTR [rdi+r13+1920]{1to16}
vpdpbusd zmm22,zmm24,DWORD PTR [rdi+r13+2304]{1to16}
vpdpbusd zmm23,zmm24,DWORD PTR [rdi+r13+2688]{1to16}
vmovdqa64 zmm24,ZMMWORD PTR [rsi+r12+64]
vpdpbusd zmm16,zmm24,DWORD PTR [rdi+r13+4]{1to16}
vpdpbusd zmm17,zmm24,DWORD PTR [rdi+r13+388]{1to16}
vpdpbusd zmm18,zmm24,DWORD PTR [rdi+r13+772]{1to16}
vpdpbusd zmm19,zmm24,DWORD PTR [rdi+r13+1156]{1to16}
vpdpbusd zmm20,zmm24,DWORD PTR [rdi+r13+1540]{1to16}
vpdpbusd zmm21,zmm24,DWORD PTR [rdi+r13+1924]{1to16}
vpdpbusd zmm22,zmm24,DWORD PTR [rdi+r13+2308]{1to16}
vpdpbusd zmm23,zmm24,DWORD PTR [rdi+r13+2692]{1to16}
vmovdqa64 zmm24,ZMMWORD PTR [rsi+r12+128]
vpdpbusd zmm16,zmm24,DWORD PTR [rdi+r13+8]{1to16}
vpdpbusd zmm17,zmm24,DWORD PTR [rdi+r13+392]{1to16}
vpdpbusd zmm18,zmm24,DWORD PTR [rdi+r13+776]{1to16}
vpdpbusd zmm19,zmm24,DWORD PTR [rdi+r13+1160]{1to16}
vpdpbusd zmm20,zmm24,DWORD PTR [rdi+r13+1544]{1to16}
vpdpbusd zmm21,zmm24,DWORD PTR [rdi+r13+1928]{1to16}
vpdpbusd zmm22,zmm24,DWORD PTR [rdi+r13+2312]{1to16}
vpdpbusd zmm23,zmm24,DWORD PTR [rdi+r13+2696]{1to16}
vmovdqa64 zmm24,ZMMWORD PTR [rsi+r12+192]
vpdpbusd zmm16,zmm24,DWORD PTR [rdi+r13+12]{1to16}
vpdpbusd zmm17,zmm24,DWORD PTR [rdi+r13+396]{1to16}
vpdpbusd zmm18,zmm24,DWORD PTR [rdi+r13+780]{1to16}
vpdpbusd zmm19,zmm24,DWORD PTR [rdi+r13+1164]{1to16}
vpdpbusd zmm20,zmm24,DWORD PTR [rdi+r13+1548]{1to16}
vpdpbusd zmm21,zmm24,DWORD PTR [rdi+r13+1932]{1to16}
vpdpbusd zmm22,zmm24,DWORD PTR [rdi+r13+2316]{1to16}
vpdpbusd zmm23,zmm24,DWORD PTR [rdi+r13+2700]{1to16}
vpmulld zmm16,zmm16,DWORD PTR [rdi+r14+256]{1to16}
vpaddd zmm8,zmm8,zmm16
vpmulld zmm17,zmm17,DWORD PTR [rdi+r14+640]{1to16}
vpaddd zmm9,zmm9,zmm17
vpmulld zmm18,zmm18,DWORD PTR [rdi+r14+1024]{1to16}
vpaddd zmm10,zmm10,zmm18
vpmulld zmm19,zmm19,DWORD PTR [rdi+r14+1408]{1to16}
vpaddd zmm11,zmm11,zmm19
vpmulld zmm20,zmm20,DWORD PTR [rdi+r14+1792]{1to16}
vpaddd zmm12,zmm12,zmm20
vpmulld zmm21,zmm21,DWORD PTR [rdi+r14+2176]{1to16}
vpaddd zmm13,zmm13,zmm21
vpmulld zmm22,zmm22,DWORD PTR [rdi+r14+2560]{1to16}
vpaddd zmm14,zmm14,zmm22
vpmulld zmm23,zmm23,DWORD PTR [rdi+r14+2944]{1to16}
vpaddd zmm15,zmm15,zmm23
add r12,256
add r13,16
add r14,4
cmp r12,4096
jne .Lqsub
vmovaps zmm24,ZMMWORD PTR [rsi+4352]
vpsubd zmm8,zmm8,DWORD PTR [rdi+320]{1to16}
vcvtdq2ps zmm8,zmm8
vmulps zmm8,zmm8,DWORD PTR [rdi+340]{1to16}
vfmadd231ps zmm0,zmm8,zmm24
vpsubd zmm9,zmm9,DWORD PTR [rdi+704]{1to16}
vcvtdq2ps zmm9,zmm9
vmulps zmm9,zmm9,DWORD PTR [rdi+724]{1to16}
vfmadd231ps zmm1,zmm9,zmm24
vpsubd zmm10,zmm10,DWORD PTR [rdi+1088]{1to16}
vcvtdq2ps zmm10,zmm10
vmulps zmm10,zmm10,DWORD PTR [rdi+1108]{1to16}
vfmadd231ps zmm2,zmm10,zmm24
vpsubd zmm11,zmm11,DWORD PTR [rdi+1472]{1to16}
vcvtdq2ps zmm11,zmm11
vmulps zmm11,zmm11,DWORD PTR [rdi+1492]{1to16}
vfmadd231ps zmm3,zmm11,zmm24
vpsubd zmm12,zmm12,DWORD PTR [rdi+1856]{1to16}
vcvtdq2ps zmm12,zmm12
vmulps zmm12,zmm12,DWORD PTR [rdi+1876]{1to16}
vfmadd231ps zmm4,zmm12,zmm24
vpsubd zmm13,zmm13,DWORD PTR [rdi+2240]{1to16}
vcvtdq2ps zmm13,zmm13
vmulps zmm13,zmm13,DWORD PTR [rdi+2260]{1to16}
vfmadd231ps zmm5,zmm13,zmm24
vpsubd zmm14,zmm14,DWORD PTR [rdi+2624]{1to16}
vcvtdq2ps zmm14,zmm14
vmulps zmm14,zmm14,DWORD PTR [rdi+2644]{1to16}
vfmadd231ps zmm6,zmm14,zmm24
vpsubd zmm15,zmm15,DWORD PTR [rdi+3008]{1to16}
vcvtdq2ps zmm15,zmm15
vmulps zmm15,zmm15,DWORD PTR [rdi+3028]{1to16}
vfmadd231ps zmm7,zmm15,zmm24
add rdi,3072
add rsi,r10
dec edx
jnz .Lqblock
vmovaps ZMMWORD PTR [r8+0],zmm0
vmovaps ZMMWORD PTR [r8+64],zmm1
vmovaps ZMMWORD PTR [r8+128],zmm2
vmovaps ZMMWORD PTR [r8+192],zmm3
vmovaps ZMMWORD PTR [r8+256],zmm4
vmovaps ZMMWORD PTR [r8+320],zmm5
vmovaps ZMMWORD PTR [r8+384],zmm6
vmovaps ZMMWORD PTR [r8+448],zmm7
vzeroupper
pop r14
pop r13
pop r12
ret
.size turn8_asm,.-turn8_asm
.section .note.GNU-stack,"",@progbits
