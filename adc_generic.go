//go:build !amd64 && !arm64

package turboquant

func adcAccumulateBlock32(dst *[32]uint32, codes *byte, luts *byte, pairSteps int) {
	adcAccumulateBlock32Scalar(dst, codes, luts, pairSteps)
}
