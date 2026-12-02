#include "textflag.h"

// func detectAVX2() bool
TEXT ·detectAVX2(SB), NOSPLIT, $0-1
	XORL AX, AX
	CPUID
	CMPL AX, $7
	JL no_avx2

	MOVL $1, AX
	XORL CX, CX
	CPUID
	// Check OSXSAVE (bit 27) and AVX (bit 28) in ECX = 0x18000000.
	ANDL $0x18000000, CX
	CMPL CX, $0x18000000
	JNE no_avx2

	// XGETBV(0): verify OS saves XMM (bit 1) and YMM (bit 2) = 0x06.
	XORL CX, CX
	BYTE $0x0f; BYTE $0x01; BYTE $0xd0
	ANDL $0x06, AX
	CMPL AX, $0x06
	JNE no_avx2

	// Leaf 7, subleaf 0: check AVX2 (bit 5 of EBX = 0x20).
	MOVL $7, AX
	XORL CX, CX
	CPUID
	TESTL $0x20, BX
	JZ no_avx2

	MOVB $1, ret+0(FP)
	RET

no_avx2:
	MOVB $0, ret+0(FP)
	RET

// func adcAccumulateBlock32AVX2(dst *[32]uint32, codes *byte, luts *byte, pairSteps int)
//
// Evaluates 32 corpus vectors simultaneously per byte-pair step using AVX2 VPSHUFB.
// Each step reads 32 packed nibble-pair bytes from codes and two 16-entry uint8
// LUTs (low nibble at 0(SI), high nibble at 16(SI)), accumulates into uint16
// lanes in chunks of <= 120 steps (max 120*510 = 61200 < 65535, overflow-free),
// and widens into four uint32x8 accumulators (Y2..Y5) written to dst[0..31].
TEXT ·adcAccumulateBlock32AVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), AX
	MOVQ codes+8(FP), DI
	MOVQ luts+16(FP), SI
	MOVQ pairSteps+24(FP), CX

	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5

	TESTQ CX, CX
	JLE adc_done

	VPXOR Y14, Y14, Y14
	MOVL $0x0f0f0f0f, R8
	VMOVD R8, X15
	VPBROADCASTD X15, Y15

adc_chunk:
	MOVQ CX, R9
	CMPQ R9, $120
	JLE adc_chunk_ready
	MOVQ $120, R9

adc_chunk_ready:
	SUBQ R9, CX
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1

adc_step:
	VMOVDQU 0(DI), Y8
	VBROADCASTI128 0(SI), Y10
	VBROADCASTI128 16(SI), Y11

	VPAND Y8, Y15, Y9
	VPSRLW $4, Y8, Y8
	VPAND Y8, Y15, Y8

	VPSHUFB Y9, Y10, Y9
	VPSHUFB Y8, Y11, Y8

	VPUNPCKLBW Y14, Y9, Y12
	VPUNPCKHBW Y14, Y9, Y9
	VPADDW Y12, Y0, Y0
	VPADDW Y9, Y1, Y1

	VPUNPCKLBW Y14, Y8, Y12
	VPUNPCKHBW Y14, Y8, Y8
	VPADDW Y12, Y0, Y0
	VPADDW Y8, Y1, Y1

	ADDQ $32, DI
	ADDQ $32, SI
	DECQ R9
	JNZ adc_step

	VPMOVZXWD X0, Y12
	VPADDD Y12, Y2, Y2
	VPMOVZXWD X1, Y12
	VPADDD Y12, Y3, Y3

	VEXTRACTI128 $1, Y0, X12
	VPMOVZXWD X12, Y12
	VPADDD Y12, Y4, Y4
	VEXTRACTI128 $1, Y1, X12
	VPMOVZXWD X12, Y12
	VPADDD Y12, Y5, Y5

	TESTQ CX, CX
	JG adc_chunk

adc_done:
	VMOVDQU Y2, 0(AX)
	VMOVDQU Y3, 32(AX)
	VMOVDQU Y4, 64(AX)
	VMOVDQU Y5, 96(AX)
	VZEROUPPER
	RET
