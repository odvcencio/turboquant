package turboquant

import (
	"math"
	"math/rand"
	"testing"
)

func TestMatryoshkaSpecAndPrefixIsolation(t *testing.T) {
	spec := MatryoshkaSpecFromPrefixes([]int{64, 128, 256, 384}, []int{4, 4, 2, 2})
	if got := spec.BandDims; len(got) != 4 || got[0] != 64 || got[1] != 64 || got[2] != 128 || got[3] != 128 {
		t.Fatalf("BandDims = %v want [64 64 128 128]", got)
	}
	wantEff := float64(64*4+64*4+128*2+128*2) / 384.0
	if math.Abs(spec.EffectiveBits()-wantEff) > 1e-9 {
		t.Fatalf("EffectiveBits = %.6f want %.6f", spec.EffectiveBits(), wantEff)
	}

	q := NewMatryoshkaIPWithSeed(spec, 42)
	if q.Dim() != 384 || q.NumBands() != 4 {
		t.Fatalf("Dim=%d NumBands=%d want 384, 4", q.Dim(), q.NumBands())
	}
	for b := 0; b < q.NumBands(); b++ {
		bq := q.BandQuantizer(b)
		if bq.QJLKind() != "srht" {
			t.Fatalf("band %d QJLKind = %q want srht", b, bq.QJLKind())
		}
		blocks := bq.mse.Spec().Blocks
		if len(blocks) != 1 || blocks[0].Size != spec.BandDims[b] {
			t.Fatalf("band %d FWHT blocks = %+v want single block of size %d", b, blocks, spec.BandDims[b])
		}
	}

	// Band isolation: energy placed strictly in B0 [0:64) must reconstruct as
	// exact 0 across B1..B3 [64:384).
	rng := rand.New(rand.NewSource(7))
	x := make([]float32, 384)
	copy(x[:64], randomUnitVector(64, rng))
	qx := q.Quantize(x)
	recon := q.Dequantize(qx)
	for i := 64; i < 384; i++ {
		if recon[i] != 0 {
			t.Fatalf("tail coordinate %d leaked non-zero value %v from B0-only vector", i, recon[i])
		}
	}

	// Prefix queries of length 64, 128, 256, 384 must match Prepared prefix scores.
	y := randomUnitVector(384, rng)
	mpqFull := q.PrepareQuery(y)
	for idx, prefDim := range []int{64, 128, 256, 384} {
		direct := q.InnerProduct(qx, y[:prefDim])
		prepPrefix := q.InnerProductPreparedPrefix(qx, mpqFull, idx+1)
		mpqTrunc := q.PrepareQuery(y[:prefDim])
		prepTrunc := q.InnerProductPrepared(qx, mpqTrunc)
		if absF32(direct-prepPrefix) > 1e-4*(absF32(direct)+1) {
			t.Fatalf("prefix %d: direct %.6f != prepPrefix %.6f", prefDim, direct, prepPrefix)
		}
		if absF32(prepTrunc-prepPrefix) > 1e-6 {
			t.Fatalf("prefix %d: prepTrunc %.6f != prepPrefix %.6f", prefDim, prepTrunc, prepPrefix)
		}
	}
}

func TestMatryoshkaUnbiasedAcrossAllPrefixes(t *testing.T) {
	if raceEnabled {
		t.Skip("skipping statistical test under race detector")
	}
	spec := MatryoshkaSpec{
		BandDims: []int{64, 64, 128, 128},
		BandBits: []int{4, 4, 2, 2},
	}
	rng := rand.New(rand.NewSource(31))
	x := scaledVector(randomUnitVector(384, rng), 2.2)
	y := scaledVector(randomUnitVector(384, rng), 1.3)

	prefixes := spec.PrefixDims()
	truePrefix := make([]float64, len(prefixes))
	for p, pd := range prefixes {
		var sum float64
		for i := 0; i < pd; i++ {
			sum += float64(x[i]) * float64(y[i])
		}
		truePrefix[p] = sum
	}

	const trials = 300
	sumErr := make([]float64, len(prefixes))
	sumSq := make([]float64, len(prefixes))
	for trial := 0; trial < trials; trial++ {
		q := NewMatryoshkaIPWithSeed(spec, int64(8000+trial))
		qx := q.Quantize(x)
		mpq := q.PrepareQuery(y)
		for p := range prefixes {
			est := float64(q.InnerProductPreparedPrefix(qx, mpq, p+1))
			e := est - truePrefix[p]
			sumErr[p] += e
			sumSq[p] += e * e
		}
	}
	for p, pd := range prefixes {
		mean := sumErr[p] / trials
		variance := sumSq[p]/trials - mean*mean
		ci := 4.5 * math.Sqrt(variance/trials)
		if math.Abs(mean) > ci+2e-3 {
			t.Fatalf("prefix %d: biased mean err %.5f (CI ±%.5f)", pd, mean, ci)
		}
	}
}

func TestMatryoshkaSerializeAndWireRoundTrip(t *testing.T) {
	spec := MatryoshkaSpec{
		BandDims: []int{64, 64, 128, 128},
		BandBits: []int{4, 4, 2, 2},
	}
	q := NewMatryoshkaIPWithSeed(spec, 1234)
	hdr, err := MarshalMatryoshkaIPQuantizer(q)
	if err != nil {
		t.Fatalf("MarshalMatryoshkaIPQuantizer: %v", err)
	}
	q2, err := UnmarshalMatryoshkaIPQuantizer(hdr)
	if err != nil {
		t.Fatalf("UnmarshalMatryoshkaIPQuantizer: %v", err)
	}

	rng := rand.New(rand.NewSource(44))
	x := scaledVector(randomUnitVector(384, rng), 3.1)
	y := randomUnitVector(384, rng)

	qx := q.Quantize(x)
	raw := q.Encode(qx)
	decoded, err := q2.Decode(raw)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}

	want := q.InnerProduct(qx, y)
	got := q2.InnerProduct(decoded, y)
	if absF32(got-want) > 1e-6 {
		t.Fatalf("wire round-trip score %.6f != %.6f", got, want)
	}

	bound, prunable := q.PrepareQuery(y).ScoreUpperBound(qx)
	if !prunable {
		t.Fatal("expected ScoreUpperBound prunable=true for [4,4,2,2]")
	}
	if want > bound+1e-4*(absF32(bound)+1) {
		t.Fatalf("score %.6f exceeded Matryoshka ScoreUpperBound %.6f", want, bound)
	}
}

func TestMatryoshkaCorpusTwoStageFunnelAndZeroAllocs(t *testing.T) {
	skipAllocsUnderRace(t)
	spec := MatryoshkaSpec{
		BandDims: []int{64, 64, 128, 128},
		BandBits: []int{4, 4, 2, 2},
	}
	q := NewMatryoshkaIPWithSeed(spec, 99)
	rng := rand.New(rand.NewSource(505))

	// Build a Matryoshka-structured synthetic corpus where leading bands carry
	// strong cluster signal plus full-dimension detail across all 384 dims.
	const numClusters = 32
	const count = 512
	centers := make([][]float32, numClusters)
	for c := range centers {
		centers[c] = randomUnitVector(384, rng)
		// Emphasize Matryoshka front-loaded energy profile ([0:64] > [64:128] > tail).
		for i := 0; i < 64; i++ {
			centers[c][i] *= 2.0
		}
		for i := 64; i < 128; i++ {
			centers[c][i] *= 1.4
		}
	}

	corpus := NewMatryoshkaCorpusCap(q, count)
	exactVecs := make([]MatryoshkaIPQuantized, count)
	for i := 0; i < count; i++ {
		c := centers[i%numClusters]
		noise := randomUnitVector(384, rng)
		v := make([]float32, 384)
		for d := 0; d < 384; d++ {
			v[d] = c[d] + 0.35*noise[d]
		}
		qx := q.Quantize(v)
		exactVecs[i] = qx
		corpus.Append(qx)
	}

	// Verify recall of two-stage TopK (B0 shortlist=64 -> ExpandTopK k=10) vs
	// exhaustive full-384d Matryoshka prepared scan.
	const queries = 25
	matches := 0
	for qi := 0; qi < queries; qi++ {
		c := centers[qi%numClusters]
		noise := randomUnitVector(384, rng)
		qv := make([]float32, 384)
		for d := 0; d < 384; d++ {
			qv[d] = c[d] + 0.25*noise[d]
		}
		mpq := q.PrepareQuery(qv)

		fullScores := make([]float32, count)
		for i := 0; i < count; i++ {
			fullScores[i] = q.InnerProductPrepared(exactVecs[i], mpq)
		}
		bestExact := topKIndicesFloat32Test(fullScores, 1)[0]

		hits := corpus.TopK(mpq, 10, 64)
		if len(hits) != 10 {
			t.Fatalf("TopK len = %d want 10", len(hits))
		}
		if hits[0].Index == bestExact {
			matches++
		}
	}
	if matches < 23 {
		t.Fatalf("two-stage top-1 exact match %d/%d, want >= 23/%d", matches, queries, queries)
	}

	// Filtered funnel check.
	qv := randomUnitVector(384, rng)
	mpq := q.AllocPreparedQuery()
	q.PrepareQueryTo(&mpq, qv)
	filtered := corpus.TopKFiltered(mpq, 5, 64, func(i int) bool { return i%3 == 0 })
	for _, h := range filtered {
		if h.Index%3 != 0 {
			t.Fatalf("filtered hit %d violated predicate", h.Index)
		}
	}

	// Zero-allocation check on QuantizeTo, PrepareQueryTo, ScorePrefixTo, and TopKTo.
	qxBuf := q.AllocQuantized()
	prefixScores := make([]float32, count)
	topIdx := make([]uint32, 10)
	topSc := make([]float32, 10)

	q.QuantizeTo(&qxBuf, qv)
	q.PrepareQueryTo(&mpq, qv)
	corpus.ScorePrefixTo(prefixScores, mpq, 1)
	corpus.TopKTo(topIdx, topSc, mpq, 64)

	if allocs := testing.AllocsPerRun(50, func() {
		q.QuantizeTo(&qxBuf, qv)
	}); allocs != 0 {
		t.Fatalf("Matryoshka QuantizeTo allocs = %.2f want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		q.PrepareQueryTo(&mpq, qv)
	}); allocs != 0 {
		t.Fatalf("Matryoshka PrepareQueryTo allocs = %.2f want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		corpus.ScorePrefixTo(prefixScores, mpq, 1)
	}); allocs != 0 {
		t.Fatalf("Matryoshka ScorePrefixTo(B0) allocs = %.2f want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		corpus.TopKTo(topIdx, topSc, mpq, 64)
	}); allocs != 0 {
		t.Fatalf("Matryoshka TopKTo allocs = %.2f want 0", allocs)
	}
}
