package turboquant

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

// BenchmarkNewQuantizer1536_8bit measures construction time at the largest
// curated dimension and bit width. Normal construction hits the embedded
// table (want under 1ms); BenchmarkNewQuantizer1536_8bitSolver forces the
// solver path (want under 50ms).
func BenchmarkNewQuantizer1536_8bit(b *testing.B) {
	for i := 0; i < b.N; i++ {
		NewWithSeed(1536, 8, int64(i))
	}
}

// BenchmarkNewQuantizer1536_8bitSolver measures the solver path directly,
// bypassing the embedded table.
func BenchmarkNewQuantizer1536_8bitSolver(b *testing.B) {
	for i := 0; i < b.N; i++ {
		computeCodebook(1536, 8)
	}
}

func BenchmarkQuantize384_2bit(b *testing.B) {
	q := NewWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Quantize(x)
	}
}

func BenchmarkHadamardQuantize384_2bit(b *testing.B) {
	q := NewHadamardWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Quantize(x)
	}
}

func BenchmarkHadamardQuantizeTo384_2bit(b *testing.B) {
	q := NewHadamardWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	dst := make([]byte, PackedSize(q.Dim(), q.BitWidth()))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.QuantizeTo(dst, x)
	}
}

func BenchmarkDequantize384_2bit(b *testing.B) {
	q := NewWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	packed, _ := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Dequantize(packed)
	}
}

func BenchmarkHadamardDequantize384_2bit(b *testing.B) {
	q := NewHadamardWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	packed, _ := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Dequantize(packed)
	}
}

func BenchmarkHadamardDequantizeTo384_2bit(b *testing.B) {
	q := NewHadamardWithSeed(384, 2, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	packed, _ := q.Quantize(x)
	dst := make([]float32, q.Dim())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.DequantizeTo(dst, packed)
	}
}

func BenchmarkMSEInnerProduct384_2bit(b *testing.B) {
	q := NewWithSeed(384, 2, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	packed, norm := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProduct(packed, norm, y)
	}
}

func BenchmarkHadamardMSEInnerProduct384_2bit(b *testing.B) {
	q := NewHadamardWithSeed(384, 2, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	packed, norm := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProduct(packed, norm, y)
	}
}

func BenchmarkIPQuantize384_3bit(b *testing.B) {
	q := NewIPWithSeed(384, 3, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Quantize(x)
	}
}

func BenchmarkIPHadamardQuantize384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.Quantize(x)
	}
}

func BenchmarkIPInnerProduct384_3bit(b *testing.B) {
	q := NewIPWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProduct(qx, y)
	}
}

func BenchmarkIPHadamardInnerProduct384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProduct(qx, y)
	}
}

func BenchmarkIPPreparedQuery384_3bit(b *testing.B) {
	q := NewIPWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	pq := q.PrepareQuery(y)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPrepared(qx, pq)
	}
}

func BenchmarkIPHadamardPreparedQuery384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	pq := q.PrepareQuery(y)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPrepared(qx, pq)
	}
}

func BenchmarkIPHadamardPreparedQueryTrusted384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	pq := q.PrepareQuery(y)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPreparedTrusted(qx, pq)
	}
}

func BenchmarkIPHadamardPreparedBatchTrusted384_3bitx4(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	queries := [][]float32{
		randomUnitVector(384, rng),
		randomUnitVector(384, rng),
		randomUnitVector(384, rng),
		randomUnitVector(384, rng),
	}
	pqs := make([]PreparedQuery, len(queries))
	for i := range queries {
		pqs[i] = q.PrepareQuery(queries[i])
	}
	qx := q.Quantize(x)
	dst := make([]float32, len(pqs))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPreparedBatchToTrusted(dst, qx, pqs)
	}
}

func BenchmarkIPHadamardPreparedQueryTrustedLegacy384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	pq := AllocPreparedQuery(q.Dim())
	q.PrepareQueryTo(&pq, y)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPreparedTrusted(qx, pq)
	}
}

func BenchmarkIPHadamardPrepareQueryTo384_3bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 3, 42)
	y := randomUnitVector(384, rand.New(rand.NewSource(99)))
	pq := q.AllocPreparedQuery()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.PrepareQueryTo(&pq, y)
	}
}

func BenchmarkIPHadamardPrepareQueryTo384_2bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 2, 42)
	y := randomUnitVector(384, rand.New(rand.NewSource(99)))
	pq := q.AllocPreparedQuery()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.PrepareQueryTo(&pq, y)
	}
}

func BenchmarkIPHadamardPreparedQueryTrusted384_4bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(99))
	x := randomUnitVector(384, rng)
	y := randomUnitVector(384, rng)
	qx := q.Quantize(x)
	pq := q.PrepareQuery(y)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.InnerProductPreparedTrusted(qx, pq)
	}
}

func BenchmarkIPHadamardQuantizeTo384_4bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 4, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	qx := AllocIPQuantized(q.Dim(), q.BitWidth())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.QuantizeTo(&qx, x)
	}
}

func BenchmarkIPHadamardPrepareQueryTo384_4bit(b *testing.B) {
	q := NewIPHadamardWithSeed(384, 4, 42)
	y := randomUnitVector(384, rand.New(rand.NewSource(99)))
	pq := q.AllocPreparedQuery()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.PrepareQueryTo(&pq, y)
	}
}

func BenchmarkIPHadamardCorpusScan10K_384_4bit_Serial(b *testing.B) {
	const count = 10000
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(99))
	corpus := make([]IPQuantized, count)
	for i := range corpus {
		corpus[i] = q.Quantize(randomUnitVector(384, rng))
	}
	y := randomUnitVector(384, rng)
	pq := q.PrepareQuery(y)
	scores := make([]float32, count)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := range corpus {
			scores[j] = q.InnerProductPreparedTrusted(corpus[j], pq)
		}
	}
}

func BenchmarkIPHadamardCorpusScan10K_384_4bit_Parallel(b *testing.B) {
	const count = 10000
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(99))
	corpus := make([]IPQuantized, count)
	for i := range corpus {
		corpus[i] = q.Quantize(randomUnitVector(384, rng))
	}
	y := randomUnitVector(384, rng)
	pq := q.PrepareQuery(y)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		var sink float32
		for pb.Next() {
			for j := range corpus {
				sink += q.InnerProductPreparedTrusted(corpus[j], pq)
			}
		}
		_ = sink
	})
}

func BenchmarkFastScanCorpus10K_384_4bit_Serial(b *testing.B) {
	const count = 10000
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(99))
	vecs := make([]IPQuantized, count)
	for i := range vecs {
		vecs[i] = q.Quantize(randomUnitVector(384, rng))
	}
	corpus := q.NewFastScanCorpus(vecs)
	y := randomUnitVector(384, rng)
	fq := q.PrepareFastScanQuery(y)
	scores := make([]float32, count)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		corpus.ScorePreparedTo(scores, fq)
	}
}

func BenchmarkFastScanCorpus10K_384_4bit_Parallel(b *testing.B) {
	const count = 10000
	q := NewIPHadamardWithSeed(384, 4, 42)
	rng := rand.New(rand.NewSource(99))
	vecs := make([]IPQuantized, count)
	for i := range vecs {
		vecs[i] = q.Quantize(randomUnitVector(384, rng))
	}
	corpus := q.NewFastScanCorpus(vecs)
	y := randomUnitVector(384, rng)
	fq := q.PrepareFastScanQuery(y)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		scores := make([]float32, count)
		for pb.Next() {
			corpus.ScorePreparedTo(scores, fq)
		}
	})
}

func BenchmarkIPSRHTQuantizeTo384_4bit(b *testing.B) {
	q := NewIPSRHTWithSeed(384, 4, 42)
	x := randomUnitVector(384, rand.New(rand.NewSource(99)))
	qx := AllocIPQuantized(q.Dim(), q.BitWidth())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.QuantizeTo(&qx, x)
	}
}

func BenchmarkIPSRHTPrepareQueryTo384_4bit(b *testing.B) {
	q := NewIPSRHTWithSeed(384, 4, 42)
	y := randomUnitVector(384, rand.New(rand.NewSource(99)))
	pq := q.AllocPreparedQuery()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.PrepareQueryTo(&pq, y)
	}
}

func BenchmarkIPSRHTPrepareFastScanQueryTo384_4bit(b *testing.B) {
	q := NewIPSRHTWithSeed(384, 4, 42)
	y := randomUnitVector(384, rand.New(rand.NewSource(99)))
	fq := q.AllocFastScanQuery()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q.PrepareFastScanQueryTo(&fq, y)
	}
}

func BenchmarkNewIPHadamard384_4bit(b *testing.B) {
	for i := 0; i < b.N; i++ {
		NewIPHadamardWithSeed(384, 4, int64(i))
	}
}

func BenchmarkNewIPSRHT384_4bit(b *testing.B) {
	for i := 0; i < b.N; i++ {
		NewIPSRHTWithSeed(384, 4, int64(i))
	}
}

func BenchmarkMatryoshkaB0Scan10K_64of384_4422(b *testing.B) {
	const count = 10000
	spec := MatryoshkaSpec{BandDims: []int{64, 64, 128, 128}, BandBits: []int{4, 4, 2, 2}}
	q := NewMatryoshkaIPWithSeed(spec, 42)
	rng := rand.New(rand.NewSource(99))
	corpus := NewMatryoshkaCorpusCap(q, count)
	for i := 0; i < count; i++ {
		corpus.AppendVec(randomUnitVector(384, rng))
	}
	mpq := q.PrepareQuery(randomUnitVector(384, rng))
	scores := make([]float32, count)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		corpus.ScorePrefixTo(scores, mpq, 1)
	}
}

func BenchmarkMatryoshkaTwoStageTopK10K_384_4422(b *testing.B) {
	const count = 10000
	spec := MatryoshkaSpec{BandDims: []int{64, 64, 128, 128}, BandBits: []int{4, 4, 2, 2}}
	q := NewMatryoshkaIPWithSeed(spec, 42)
	rng := rand.New(rand.NewSource(99))
	corpus := NewMatryoshkaCorpusCap(q, count)
	for i := 0; i < count; i++ {
		corpus.AppendVec(randomUnitVector(384, rng))
	}
	mpq := q.PrepareQuery(randomUnitVector(384, rng))
	idx := make([]uint32, 10)
	scores := make([]float32, 10)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		corpus.TopKTo(idx, scores, mpq, 64)
	}
}

func BenchmarkMatryoshkaFullFastScan10K_384_4422(b *testing.B) {
	const count = 10000
	spec := MatryoshkaSpec{BandDims: []int{64, 64, 128, 128}, BandBits: []int{4, 4, 2, 2}}
	q := NewMatryoshkaIPWithSeed(spec, 42)
	rng := rand.New(rand.NewSource(99))
	corpus := NewMatryoshkaCorpusCap(q, count)
	for i := 0; i < count; i++ {
		corpus.AppendVec(randomUnitVector(384, rng))
	}
	mpq := q.PrepareQuery(randomUnitVector(384, rng))
	scores := make([]float32, count)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		corpus.ScorePrefixTo(scores, mpq, 4)
	}
}

func TestQuantizerConcurrency(t *testing.T) {
	q := NewWithSeed(128, 2, 42)
	rng := rand.New(rand.NewSource(99))
	vecs := make([][]float32, 100)
	for i := range vecs {
		vecs[i] = randomUnitVector(128, rng)
	}
	var wg sync.WaitGroup
	for g := 0; g < 10; g++ {
		wg.Add(1)
		go func(offset int) {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				packed, norm := q.Quantize(vecs[offset+i])
				recon := q.Dequantize(packed)
				if len(recon) != 128 {
					t.Errorf("bad recon len %d", len(recon))
				}
				_ = norm
			}
		}(g * 10)
	}
	wg.Wait()
}

func TestIPQuantizerConcurrency(t *testing.T) {
	q := NewIPWithSeed(128, 3, 42)
	rng := rand.New(rand.NewSource(99))
	vecs := make([][]float32, 100)
	for i := range vecs {
		vecs[i] = randomUnitVector(128, rng)
	}
	y := randomUnitVector(128, rng)
	var wg sync.WaitGroup
	for g := 0; g < 10; g++ {
		wg.Add(1)
		go func(offset int) {
			defer wg.Done()
			for i := 0; i < 10; i++ {
				qx := q.Quantize(vecs[offset+i])
				_ = q.InnerProduct(qx, y)
			}
		}(g * 10)
	}
	wg.Wait()
}

func TestDequantizedUnitNorm(t *testing.T) {
	q := NewWithSeed(384, 2, 42)
	rng := rand.New(rand.NewSource(99))
	for trial := 0; trial < 100; trial++ {
		x := randomUnitVector(384, rng)
		packed, _ := q.Quantize(x)
		recon := q.Dequantize(packed)
		var normSq float64
		for _, v := range recon {
			normSq += float64(v) * float64(v)
		}
		norm := math.Sqrt(normSq)
		if math.Abs(norm-1.0) > 0.2 {
			t.Errorf("trial %d: dequantized norm %.4f, want ≈ 1.0", trial, norm)
		}
	}
}
