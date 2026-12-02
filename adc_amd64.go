//go:build amd64

package turboquant

var cpuHasAVX2 = detectAVX2()

//go:noescape
func detectAVX2() bool

//go:noescape
func adcAccumulateBlock32AVX2(dst *[32]uint32, codes *byte, luts *byte, pairSteps int)

func adcAccumulateBlock32(dst *[32]uint32, codes *byte, luts *byte, pairSteps int) {
	if pairSteps <= 0 {
		*dst = [32]uint32{}
		return
	}
	if cpuHasAVX2 {
		adcAccumulateBlock32AVX2(dst, codes, luts, pairSteps)
		return
	}
	adcAccumulateBlock32Scalar(dst, codes, luts, pairSteps)
}
