//go:build arm64

package turboquant

//go:noescape
func adcAccumulateBlock32NEON(dst *[32]uint32, codes *byte, luts *byte, pairSteps int)

func adcAccumulateBlock32(dst *[32]uint32, codes *byte, luts *byte, pairSteps int) {
	if pairSteps <= 0 {
		*dst = [32]uint32{}
		return
	}
	adcAccumulateBlock32NEON(dst, codes, luts, pairSteps)
}
