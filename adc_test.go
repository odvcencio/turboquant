package turboquant

import (
	"math/rand"
	"testing"
)

func TestADCAccumulateBlock32MatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	for _, pairSteps := range []int{0, 1, 2, 7, 31, 119, 120, 121, 240, 241, 384} {
		var codes []byte
		var luts []byte
		var codePtr, lutPtr *byte
		if pairSteps > 0 {
			codes = make([]byte, pairSteps*32)
			luts = make([]byte, pairSteps*32)
			for i := range codes {
				codes[i] = byte(rng.Intn(256))
			}
			for i := range luts {
				// Include max 255 values to stress uint16 chunk overflow boundary.
				if i%17 == 0 {
					luts[i] = 255
				} else {
					luts[i] = byte(rng.Intn(256))
				}
			}
			codePtr = &codes[0]
			lutPtr = &luts[0]
		}

		var got, want [32]uint32
		adcAccumulateBlock32(&got, codePtr, lutPtr, pairSteps)
		adcAccumulateBlock32Scalar(&want, codePtr, lutPtr, pairSteps)
		for lane := 0; lane < 32; lane++ {
			if got[lane] != want[lane] {
				t.Fatalf("pairSteps=%d lane=%d: got %d want %d", pairSteps, lane, got[lane], want[lane])
			}
		}
	}

	// Explicit all-255 worst-case overflow test across 400 steps (400 * 510 = 204000 > 65535).
	const maxSteps = 400
	codes := make([]byte, maxSteps*32)
	luts := make([]byte, maxSteps*32)
	for i := range luts {
		luts[i] = 255
	}
	var got, want [32]uint32
	adcAccumulateBlock32(&got, &codes[0], &luts[0], maxSteps)
	adcAccumulateBlock32Scalar(&want, &codes[0], &luts[0], maxSteps)
	for lane := 0; lane < 32; lane++ {
		if got[lane] != 400*510 || got[lane] != want[lane] {
			t.Fatalf("all-255 overflow check lane=%d: got %d want %d", lane, got[lane], want[lane])
		}
	}
}

func TestFastScanCorpusAccuracyAndShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for _, dim := range []int{2, 7, 16, 64, 130, 131, 256, 384} {
		for _, bitWidth := range []int{1, 2, 3, 4, 5, 6} {
			q := NewIPHadamardWithSeed(dim, bitWidth, int64(100+dim*10+bitWidth))
			const count = 70 // spans >2 blocks + partial tail block
			vecs := make([]IPQuantized, count)
			for i := range vecs {
				scale := float32(0.2 + rng.Float64()*3.0)
				v := scaledVector(randomUnitVector(dim, rng), scale)
				vecs[i] = q.Quantize(v)
			}
			// Include exact zero vector to verify Norm=0 handling.
			vecs[count-1] = q.Quantize(make([]float32, dim))

			corpus := q.NewFastScanCorpus(vecs)
			if corpus.Len() != count {
				t.Fatalf("dim=%d bw=%d: Len()=%d want %d", dim, bitWidth, corpus.Len(), count)
			}

			y := scaledVector(randomUnitVector(dim, rng), 1.5)
			fq := q.PrepareFastScanQuery(y)
			pq := q.PrepareQuery(y)

			scores := corpus.ScorePrepared(fq)
			for i := 0; i < count; i++ {
				exact := q.InnerProductPreparedTrusted(vecs[i], pq)
				tol := float32(0.02)*(absF32(exact)+1.0)
				if absF32(scores[i]-exact) > tol {
					t.Fatalf("dim=%d bw=%d vec=%d: FastScan %.6f vs exact %.6f (diff %.6f > tol %.6f)",
						dim, bitWidth, i, scores[i], exact, absF32(scores[i]-exact), tol)
				}
			}
			if scores[count-1] != 0 {
				t.Fatalf("dim=%d bw=%d: zero-vector score = %v want 0", dim, bitWidth, scores[count-1])
			}
		}
	}
}

func TestFastScanL1LUTSizeAndZeroAllocs(t *testing.T) {
	skipAllocsUnderRace(t)
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(77))
	vecs := make([]IPQuantized, 128)
	for i := range vecs {
		vecs[i] = q.Quantize(randomUnitVector(384, rng))
	}
	corpus := q.NewFastScanCorpus(vecs)
	y := randomUnitVector(384, rng)
	fq := q.AllocFastScanQuery()
	q.PrepareFastScanQueryTo(&fq, y)

	if fq.LUTBytes() > 8192 {
		t.Fatalf("384d b=4 FastScan LUTBytes = %d, want <= 8192 (~6-7.5 KB L1-resident)", fq.LUTBytes())
	}

	dst := make([]float32, corpus.Len())
	topIdx := make([]uint32, 10)
	topScores := make([]float32, 10)

	// Warm sync.Pool scratch.
	q.PrepareFastScanQueryTo(&fq, y)
	corpus.ScorePreparedTo(dst, fq)
	corpus.TopKTo(topIdx, topScores, fq)

	if allocs := testing.AllocsPerRun(50, func() {
		q.PrepareFastScanQueryTo(&fq, y)
	}); allocs != 0 {
		t.Fatalf("PrepareFastScanQueryTo allocs = %.2f want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		corpus.ScorePreparedTo(dst, fq)
	}); allocs != 0 {
		t.Fatalf("ScorePreparedTo allocs = %.2f want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		corpus.TopKTo(topIdx, topScores, fq)
	}); allocs != 0 {
		t.Fatalf("TopKTo allocs = %.2f want 0", allocs)
	}
}

func TestFastScanTopKFilteredAndBatch(t *testing.T) {
	q := NewIPHadamardWithSeed(128, 4, 42)
	rng := rand.New(rand.NewSource(55))
	const count = 95
	vecs := make([]IPQuantized, count)
	for i := range vecs {
		vecs[i] = q.Quantize(randomUnitVector(128, rng))
	}
	corpus := q.NewFastScanCorpus(vecs)

	queries := [][]float32{
		randomUnitVector(128, rng),
		randomUnitVector(128, rng),
		randomUnitVector(128, rng),
	}
	fqs := make([]FastScanQuery, len(queries))
	for i := range queries {
		fqs[i] = q.PrepareFastScanQuery(queries[i])
	}

	batchScores := make([]float32, len(fqs)*count)
	corpus.ScoreBatchTo(batchScores, fqs)
	batchTopK := corpus.TopKBatch(fqs, 8)

	for qi := range fqs {
		single := corpus.ScorePrepared(fqs[qi])
		for i := 0; i < count; i++ {
			if batchScores[qi*count+i] != single[i] {
				t.Fatalf("query %d score[%d]: batch %v != single %v", qi, i, batchScores[qi*count+i], single[i])
			}
		}
		wantIdx := topKIndicesFloat32Test(single, 8)
		for rank, idx := range wantIdx {
			if batchTopK[qi][rank].Index != idx || batchTopK[qi][rank].Score != single[idx] {
				t.Fatalf("query %d rank %d: got (%d, %v) want (%d, %v)",
					qi, rank, batchTopK[qi][rank].Index, batchTopK[qi][rank].Score, idx, single[idx])
			}
		}

		// Filtered TopK: accept only odd indices.
		filtered := corpus.TopKFiltered(fqs[qi], 5, func(index int) bool { return index%2 == 1 })
		for _, h := range filtered {
			if h.Index%2 != 1 {
				t.Fatalf("filtered hit %d violated predicate", h.Index)
			}
		}
	}
}

func topKIndicesFloat32Test(scores []float32, k int) []int {
	indices := make([]int, len(scores))
	for i := range indices {
		indices[i] = i
	}
	for i := 1; i < len(indices); i++ {
		cur := indices[i]
		j := i - 1
		for ; j >= 0; j-- {
			if scores[indices[j]] > scores[cur] || (scores[indices[j]] == scores[cur] && indices[j] < cur) {
				break
			}
			indices[j+1] = indices[j]
		}
		indices[j+1] = cur
	}
	if k > len(indices) {
		k = len(indices)
	}
	return indices[:k]
}
