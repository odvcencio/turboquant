package turboquant

import (
	"math"
	"math/rand"
	"testing"
)

func TestIPSRHTUnbiasedAndPaperDistortion(t *testing.T) {
	if raceEnabled {
		t.Skip("skipping statistical test under race detector")
	}
	const dim, trials = 256, 600
	rng := rand.New(rand.NewSource(101))
	xUnit := randomUnitVector(dim, rng)
	perp := orthogonalUnit(rng, dim, xUnit)
	x := scaledVector(xUnit, 2.0)
	y := combineUnits(0.65, xUnit, 0.55, perp)

	var trueIP float64
	for i := range x {
		trueIP += float64(x[i]) * float64(y[i])
	}
	var yNormSq float64
	for _, v := range y {
		yNormSq += float64(v) * float64(v)
	}
	scaleSq := 4.0 * yNormSq

	for _, bw := range []int{1, 2, 3, 4} {
		var sumErr, sumSq float64
		for trial := 0; trial < trials; trial++ {
			q := NewIPSRHTWithSeed(dim, bw, int64(5000+bw*1000+trial))
			if q.QJLKind() != "srht" {
				t.Fatalf("QJLKind = %q want srht", q.QJLKind())
			}
			if len(q.proj) != 0 || len(q.proj8) != 0 {
				t.Fatalf("SRHT quantizer allocated dense QJL matrix")
			}
			qx := q.Quantize(x)
			est := float64(q.InnerProduct(qx, y))
			e := est - trueIP
			sumErr += e
			sumSq += e * e
		}
		meanErr := sumErr / trials
		distortion := sumSq / trials
		ci := 4.5 * math.Sqrt(distortion/trials)
		if math.Abs(meanErr) > ci+2e-3 {
			t.Fatalf("bw=%d: SRHT estimator biased: meanErr=%.5f (CI ±%.5f)", bw, meanErr, ci)
		}
		want := paperIPTable[bw] / float64(dim) * scaleSq
		if distortion > want*1.30 {
			t.Fatalf("bw=%d: SRHT distortion %.6f exceeds paper bound %.6f by >30%%", bw, distortion, want)
		}
	}
}

func TestIPSRHTPreparedSerializePortableAndFastScanParity(t *testing.T) {
	rng := rand.New(rand.NewSource(202))
	for _, dim := range []int{16, 64, 130, 131, 384} {
		for _, bw := range []int{1, 2, 3, 4, 5} {
			q := NewIPWithOptions(dim, bw, WithIPSeed(int64(dim*10+bw)), WithSRHTQJL())
			x := scaledVector(randomUnitVector(dim, rng), 1.7)
			y := scaledVector(randomUnitVector(dim, rng), 0.9)

			qx := q.Quantize(x)
			direct := q.InnerProduct(qx, y)
			pq := q.PrepareQuery(y)
			prepared := q.InnerProductPrepared(qx, pq)
			if absF32(direct-prepared) > 1e-4*(absF32(direct)+1) {
				t.Fatalf("dim=%d bw=%d: prepared %.6f != direct %.6f", dim, bw, prepared, direct)
			}

			// InnerProduct(qx, y) should also match <Dequantize(qx), y>.
			recon := q.Dequantize(qx)
			var deqDot float32
			for i := range y {
				deqDot += recon[i] * y[i]
			}
			if absF32(direct-deqDot) > 1e-4*(absF32(direct)+1) {
				t.Fatalf("dim=%d bw=%d: dequantize dot %.6f != direct %.6f", dim, bw, deqDot, direct)
			}

			// Compact header MarshalIPQuantizer round-trip.
			raw, err := MarshalIPQuantizer(q)
			if err != nil {
				t.Fatalf("MarshalIPQuantizer: %v", err)
			}
			q2, err := UnmarshalIPQuantizer(raw)
			if err != nil {
				t.Fatalf("UnmarshalIPQuantizer: %v", err)
			}
			if q2.QJLKind() != "srht" {
				t.Fatalf("unmarshaled QJLKind = %q want srht", q2.QJLKind())
			}
			qx2 := q2.Quantize(x)
			if !bytesEqual(qx.MSE, qx2.MSE) || !bytesEqual(qx.Signs, qx2.Signs) || qx.ResNorm != qx2.ResNorm || qx.Norm != qx2.Norm {
				t.Fatalf("dim=%d bw=%d: unmarshaled SRHT quantizer output mismatch", dim, bw)
			}

			// Portable MarshalPortableIPQuantizer round-trip (dense interop).
			if dim <= 64 {
				portBytes, err := MarshalPortableIPQuantizer(q)
				if err != nil {
					t.Fatalf("MarshalPortableIPQuantizer: %v", err)
				}
				qp, err := UnmarshalPortableIPQuantizer(portBytes)
				if err != nil {
					t.Fatalf("UnmarshalPortableIPQuantizer: %v", err)
				}
				portScore := qp.InnerProduct(qx, y)
				if absF32(portScore-direct) > 1e-4*(absF32(direct)+1) {
					t.Fatalf("dim=%d bw=%d: portable score %.6f != direct %.6f", dim, bw, portScore, direct)
				}
			}

			// FastScan compatibility.
			corpus := q.NewFastScanCorpus([]IPQuantized{qx})
			fq := q.PrepareFastScanQuery(y)
			fsScore := corpus.ScorePrepared(fq)[0]
			if absF32(fsScore-prepared) > 0.02*(absF32(prepared)+1) {
				t.Fatalf("dim=%d bw=%d: FastScan %.6f vs prepared %.6f", dim, bw, fsScore, prepared)
			}
		}
	}
}

func TestIPSRHTZeroAllocs(t *testing.T) {
	skipAllocsUnderRace(t)
	for _, bw := range []int{1, 4} {
		q := NewIPSRHTWithSeed(384, bw, 42)
		rng := rand.New(rand.NewSource(88))
		x := randomUnitVector(384, rng)
		y := randomUnitVector(384, rng)
		qx := AllocIPQuantized(q.Dim(), q.BitWidth())
		pq := q.AllocPreparedQuery()
		fq := q.AllocFastScanQuery()

		// Warm pools.
		q.QuantizeTo(&qx, x)
		q.PrepareQueryTo(&pq, y)
		q.PrepareFastScanQueryTo(&fq, y)

		if allocs := testing.AllocsPerRun(100, func() {
			q.QuantizeTo(&qx, x)
		}); allocs != 0 {
			t.Fatalf("bw=%d: SRHT QuantizeTo allocs = %.2f want 0", bw, allocs)
		}
		if allocs := testing.AllocsPerRun(100, func() {
			q.PrepareQueryTo(&pq, y)
		}); allocs != 0 {
			t.Fatalf("bw=%d: SRHT PrepareQueryTo allocs = %.2f want 0", bw, allocs)
		}
		if allocs := testing.AllocsPerRun(100, func() {
			q.PrepareFastScanQueryTo(&fq, y)
		}); allocs != 0 {
			t.Fatalf("bw=%d: SRHT PrepareFastScanQueryTo allocs = %.2f want 0", bw, allocs)
		}
	}
}
