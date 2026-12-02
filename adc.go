package turboquant

import (
	"fmt"
	"math"
	"unsafe"
)

// FastScanBlockSize is the number of quantized vectors transposed together into
// one SIMD-friendly columnar block (32 bytes = one 256-bit AVX2 register or two
// 128-bit NEON registers).
const FastScanBlockSize = 32

// FastScanHit holds one (index, score) result returned by FastScan top-k scans.
type FastScanHit struct {
	Index int
	Score float32
}

// FastScanQuery holds quantized uint8 nibble lookup tables (~6 KB at 384d, b=4)
// that stay L1-resident across an entire corpus scan.
type FastScanQuery struct {
	dim           int
	bitWidth      uint8
	mseBitWidth   uint8
	mseTables     int
	msePairSteps  int
	signTables    int
	signPairSteps int

	mseLUT    []byte // msePairSteps * 32 bytes (low 16B + high 16B per step)
	signLUT   []byte // signPairSteps * 32 bytes (low 16B + high 16B per step)
	mseBias   float32
	mseScale  float32
	signBias  float32
	signScale float32

	// fallback is populated only for MSE stage widths 5/6/7 (IP bitWidth 6/7/8),
	// which exceed a single 4-bit nibble per coordinate.
	fallback *PreparedQuery
}

// LUTBytes returns the total byte size of the quantized SIMD lookup tables.
func (fq FastScanQuery) LUTBytes() int {
	return len(fq.mseLUT) + len(fq.signLUT)
}

func fastScanNibbleSupported(mseBitWidth int) bool {
	return mseBitWidth >= 0 && mseBitWidth <= 4
}

func fastScanShape(dim, mseBitWidth int) (mseTables, msePairSteps, signTables, signPairSteps int) {
	switch mseBitWidth {
	case 0:
		mseTables = 0
	case 1:
		mseTables = (dim + 3) / 4
	case 2:
		mseTables = (dim + 1) / 2
	case 3, 4:
		mseTables = dim
	}
	msePairSteps = (mseTables + 1) / 2
	signTables = (dim + 3) / 4
	signPairSteps = (signTables + 1) / 2
	return mseTables, msePairSteps, signTables, signPairSteps
}

// AllocFastScanQuery allocates reusable storage for a FastScan query of this
// quantizer's dimension and bit width.
func (q *IPQuantizer) AllocFastScanQuery() FastScanQuery {
	mseBits := q.mseStageBits()
	fq := FastScanQuery{
		dim:         q.dim,
		bitWidth:    uint8(q.bitWidth),
		mseBitWidth: uint8(mseBits),
	}
	if !fastScanNibbleSupported(mseBits) {
		pq := q.AllocPreparedQuery()
		fq.fallback = &pq
		return fq
	}
	mseTables, msePairSteps, signTables, signPairSteps := fastScanShape(q.dim, mseBits)
	fq.mseTables = mseTables
	fq.msePairSteps = msePairSteps
	fq.signTables = signTables
	fq.signPairSteps = signPairSteps
	if msePairSteps > 0 {
		fq.mseLUT = make([]byte, msePairSteps*32)
	}
	if signPairSteps > 0 {
		fq.signLUT = make([]byte, signPairSteps*32)
	}
	return fq
}

// PrepareFastScanQuery quantizes query lookup tables for L1-resident SIMD batch
// scoring against a FastScanCorpus.
func (q *IPQuantizer) PrepareFastScanQuery(y []float32) FastScanQuery {
	fq := q.AllocFastScanQuery()
	q.PrepareFastScanQueryTo(&fq, y)
	return fq
}

// PrepareFastScanQueryTo precomputes quantized FastScan lookup tables into
// caller-owned storage without heap allocations.
func (q *IPQuantizer) PrepareFastScanQueryTo(dst *FastScanQuery, y []float32) {
	if dst == nil {
		panic("(*IPQuantizer).PrepareFastScanQueryTo: turboquant: nil destination")
	}
	panicOnInvalid("(*IPQuantizer).PrepareFastScanQuery", ValidateVector(q.dim, y))
	if dst.dim != q.dim || int(dst.bitWidth) != q.bitWidth {
		panic("(*IPQuantizer).PrepareFastScanQueryTo: turboquant: query buffer shape mismatch")
	}
	q.PrepareFastScanQueryToTrusted(dst, y)
}

// PrepareFastScanQueryToTrusted precomputes quantized FastScan lookup tables
// without revalidating y or dst.
func (q *IPQuantizer) PrepareFastScanQueryToTrusted(dst *FastScanQuery, y []float32) {
	mseBits := q.mseStageBits()
	if !fastScanNibbleSupported(mseBits) {
		if dst.fallback == nil {
			pq := q.AllocPreparedQuery()
			dst.fallback = &pq
		}
		q.PrepareQueryToTrusted(dst.fallback, y)
		return
	}

	ipBuf := q.pool.Get().(*ipScratch)
	defer q.pool.Put(ipBuf)

	var mseBuf *scratchBuf
	var rotY []float32
	if q.mse != nil {
		mseBuf = q.mse.pool.Get().(*scratchBuf)
		defer q.mse.pool.Put(mseBuf)
		q.mse.rotation.apply(mseBuf.rotated, y, mseBuf.work)
		rotY = mseBuf.rotated
	}

	// Compute QJL query projections once into ipBuf.qjlDots.
	q.projectQJLQueryDots(ipBuf.qjlDots, y, rotY, ipBuf.work)

	// Quantize QJL 4-sign nibble tables to uint8.
	dst.signBias, dst.signScale = quantizeSignNibbleLUT(dst.signLUT, ipBuf.qjlDots, q.dim, dst.signTables)

	// Quantize MSE nibble tables to uint8.
	if mseBits == 0 || dst.mseTables == 0 {
		dst.mseBias = 0
		dst.mseScale = 0
		return
	}
	dst.mseBias, dst.mseScale = quantizeMSENibbleLUT(dst.mseLUT, q.mse.cb.centroids, rotY, q.dim, mseBits, dst.mseTables)
}

func (q *IPQuantizer) projectQJLQueryDots(dstDots, y, rotY, work []float32) {
	if q.srht != nil {
		src := y
		if rotY != nil {
			src = rotY
		}
		q.srht.projectQuery(dstDots, src, work)
		return
	}
	fullBytes := q.dim / 8
	for byteIdx := 0; byteIdx < fullBytes; byteIdx++ {
		base := byteIdx * 8
		var dots [8]float32
		if len(q.proj8) != 0 {
			block := q.proj8[byteIdx*q.dim*8 : (byteIdx+1)*q.dim*8]
			dotFloat32Rows8Blocked(&dots, block, y)
		} else {
			dotFloat32Rows8(&dots, q.proj[base*q.dim:(base+8)*q.dim], y)
		}
		copy(dstDots[base:base+8], dots[:])
	}
	for i := fullBytes * 8; i < q.dim; i++ {
		row := i * q.dim
		dstDots[i] = DotFloat32s(q.proj[row:row+q.dim], y)
	}
}

func evalSignNibbleTable(dst *[16]float32, qjlDots []float32, dim, tableIdx int) {
	base := tableIdx * 4
	if base+4 <= dim {
		buildSignedNibbleTable4(dst, qjlDots[base], qjlDots[base+1], qjlDots[base+2], qjlDots[base+3])
		return
	}
	rem := dim - base
	if rem < 0 {
		rem = 0
	}
	buildSignedNibbleTable(dst, qjlDots[base:base+rem])
}

func quantizeSignNibbleLUT(dst []byte, qjlDots []float32, dim, signTables int) (bias, scale float32) {
	var totalBias float32
	var maxRange float32

	for m := 0; m < signTables; m++ {
		base := m * 4
		end := base + 4
		if end > dim {
			end = dim
		}
		var mx float32
		for i := base; i < end; i++ {
			v := qjlDots[i]
			if v < 0 {
				v = -v
			}
			mx += v
		}
		mn := -mx
		totalBias += mn
		if r := mx - mn; r > maxRange {
			maxRange = r
		}
	}

	if maxRange <= 0 {
		clear(dst)
		return totalBias, 0
	}
	scale = maxRange / 255.0
	invScale := float32(255.0) / maxRange

	var tbl [16]float32
	for m := 0; m < signTables; m++ {
		evalSignNibbleTable(&tbl, qjlDots, dim, m)
		mn := tbl[0]
		for v := 1; v < 16; v++ {
			if tbl[v] < mn {
				mn = tbl[v]
			}
		}
		slot := dst[m*16 : m*16+16]
		for v := 0; v < 16; v++ {
			q := int((tbl[v]-mn)*invScale + 0.5)
			if q > 255 {
				q = 255
			}
			slot[v] = byte(q)
		}
	}
	if signTables%2 == 1 {
		clear(dst[signTables*16 : (signTables+1)*16])
	}
	return totalBias, scale
}

func evalMSENibbleTable(dst *[16]float32, centroids, rotY []float32, dim, mseBits, tableIdx int) int {
	switch mseBits {
	case 1:
		base := tableIdx * 4
		if base+4 <= dim {
			buildBinaryNibbleTable4(dst, centroids, rotY[base], rotY[base+1], rotY[base+2], rotY[base+3])
		} else {
			count := dim - base
			if count < 0 {
				count = 0
			}
			buildPackedNibbleTable(dst, centroids, rotY, base, count, 1)
		}
		return 16
	case 2:
		base := tableIdx * 2
		if base+2 <= dim {
			buildTwoBitNibbleTable2(dst, centroids, rotY[base], rotY[base+1])
		} else {
			count := dim - base
			if count < 0 {
				count = 0
			}
			buildPackedNibbleTable(dst, centroids, rotY, base, count, 2)
		}
		return 16
	case 3:
		y := rotY[tableIdx]
		for v := 0; v < 8; v++ {
			dst[v] = centroids[v] * y
		}
		for v := 8; v < 16; v++ {
			dst[v] = 0
		}
		return 8
	case 4:
		buildFourBitNibbleTable1(dst, centroids, rotY[tableIdx])
		return 16
	default:
		panic(fmt.Sprintf("turboquant: unsupported FastScan MSE bit width %d", mseBits))
	}
}

func quantizeMSENibbleLUT(dst []byte, centroids, rotY []float32, dim, mseBits, mseTables int) (bias, scale float32) {
	var totalBias float32
	var maxRange float32
	cMin := centroids[0]
	cMax := centroids[(1<<uint(mseBits))-1]

	if mseBits == 3 || mseBits == 4 {
		for m := 0; m < mseTables; m++ {
			y := rotY[m]
			a, b := cMin*y, cMax*y
			mn, mx := a, b
			if b < a {
				mn, mx = b, a
			}
			totalBias += mn
			if r := mx - mn; r > maxRange {
				maxRange = r
			}
		}
	} else {
		group := 4
		if mseBits == 2 {
			group = 2
		}
		for m := 0; m < mseTables; m++ {
			base := m * group
			end := base + group
			if end > dim {
				end = dim
			}
			var mn, mx float32
			for i := base; i < end; i++ {
				y := rotY[i]
				a, b := cMin*y, cMax*y
				if a < b {
					mn += a
					mx += b
				} else {
					mn += b
					mx += a
				}
			}
			totalBias += mn
			if r := mx - mn; r > maxRange {
				maxRange = r
			}
		}
	}

	if maxRange <= 0 {
		clear(dst)
		return totalBias, 0
	}
	scale = maxRange / 255.0
	invScale := float32(255.0) / maxRange

	if mseBits == 3 {
		for m := 0; m < mseTables; m++ {
			y := rotY[m]
			mn := cMin * y
			if b := cMax * y; b < mn {
				mn = b
			}
			slot := dst[m*16 : m*16+16]
			for v := 0; v < 8; v++ {
				q := int((centroids[v]*y-mn)*invScale + 0.5)
				if q < 0 {
					q = 0
				} else if q > 255 {
					q = 255
				}
				slot[v] = byte(q)
			}
			clear(slot[8:16])
		}
		if mseTables%2 == 1 {
			clear(dst[mseTables*16 : (mseTables+1)*16])
		}
		return totalBias, scale
	}

	var tbl [16]float32
	for m := 0; m < mseTables; m++ {
		valid := evalMSENibbleTable(&tbl, centroids, rotY, dim, mseBits, m)
		mn := tbl[0]
		for v := 1; v < valid; v++ {
			if tbl[v] < mn {
				mn = tbl[v]
			}
		}
		slot := dst[m*16 : m*16+16]
		for v := 0; v < valid; v++ {
			q := int((tbl[v]-mn)*invScale + 0.5)
			if q < 0 {
				q = 0
			} else if q > 255 {
				q = 255
			}
			slot[v] = byte(q)
		}
		for v := valid; v < 16; v++ {
			slot[v] = 0
		}
	}
	if mseTables%2 == 1 {
		clear(dst[mseTables*16 : (mseTables+1)*16])
	}
	return totalBias, scale
}

// FastScanCorpus stores a corpus of IP-quantized vectors in 32-vector
// transposed nibble blocks for high-throughput AVX2 VPSHUFB / NEON VTBL ADC
// scanning. Safe for concurrent reads after construction.
type FastScanCorpus struct {
	q             *IPQuantizer
	dim           int
	bitWidth      int
	mseBitWidth   int
	count         int
	numBlocks     int
	msePairSteps  int
	signPairSteps int
	qjlConst      float32

	// Contiguous transposed 32-vector blocks:
	// block b occupies [b*msePairSteps*32 : (b+1)*msePairSteps*32].
	mseBlocks  []byte
	signBlocks []byte
	norms      []float32 // padded to numBlocks * 32
	qjlScales  []float32 // Norm * (sqrt(pi/2)/d) * ResNorm, padded to numBlocks * 32

	// fallbackVectors is populated only for MSE stage widths 5/6/7.
	fallbackVectors []IPQuantized
}

// NewFastScanCorpus packs vectors into a transposed 32-vector columnar corpus.
func NewFastScanCorpus(q *IPQuantizer, vectors []IPQuantized) *FastScanCorpus {
	if q == nil {
		panic("turboquant.NewFastScanCorpus: nil quantizer")
	}
	c := NewFastScanCorpusCap(q, len(vectors))
	for i := range vectors {
		c.Append(vectors[i])
	}
	return c
}

// NewFastScanCorpus packs vectors into a transposed 32-vector columnar corpus
// bound to q.
func (q *IPQuantizer) NewFastScanCorpus(vectors []IPQuantized) *FastScanCorpus {
	return NewFastScanCorpus(q, vectors)
}

// NewFastScanCorpusCap allocates an empty FastScanCorpus with preallocated
// capacity for up to capVectors quantized vectors.
func NewFastScanCorpusCap(q *IPQuantizer, capVectors int) *FastScanCorpus {
	if q == nil {
		panic("turboquant.NewFastScanCorpusCap: nil quantizer")
	}
	if capVectors < 0 {
		capVectors = 0
	}
	mseBits := q.mseStageBits()
	_, msePairSteps, _, signPairSteps := fastScanShape(q.dim, mseBits)
	capBlocks := (capVectors + FastScanBlockSize - 1) / FastScanBlockSize
	c := &FastScanCorpus{
		q:             q,
		dim:           q.dim,
		bitWidth:      q.bitWidth,
		mseBitWidth:   mseBits,
		msePairSteps:  msePairSteps,
		signPairSteps: signPairSteps,
		qjlConst:      float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim),
	}
	if !fastScanNibbleSupported(mseBits) {
		c.fallbackVectors = make([]IPQuantized, 0, capVectors)
		return c
	}
	if capBlocks > 0 {
		c.mseBlocks = make([]byte, 0, capBlocks*msePairSteps*FastScanBlockSize)
		c.signBlocks = make([]byte, 0, capBlocks*signPairSteps*FastScanBlockSize)
		c.norms = make([]float32, 0, capBlocks*FastScanBlockSize)
		c.qjlScales = make([]float32, 0, capBlocks*FastScanBlockSize)
	}
	return c
}

// Len returns the number of vectors in the corpus.
func (c *FastScanCorpus) Len() int {
	if c == nil {
		return 0
	}
	return c.count
}

// NumBlocks returns the number of 32-vector SIMD blocks in the corpus.
func (c *FastScanCorpus) NumBlocks() int {
	if c == nil {
		return 0
	}
	return c.numBlocks
}

// Dim returns the vector dimension.
func (c *FastScanCorpus) Dim() int { return c.dim }

// BitWidth returns the IP quantizer bit width.
func (c *FastScanCorpus) BitWidth() int { return c.bitWidth }

// Quantizer returns the bound IPQuantizer.
func (c *FastScanCorpus) Quantizer() *IPQuantizer { return c.q }

// BytesAllocated returns the byte footprint of the corpus's backing buffers.
func (c *FastScanCorpus) BytesAllocated() int {
	if c == nil {
		return 0
	}
	return len(c.mseBlocks) + len(c.signBlocks) + (len(c.norms)+len(c.qjlScales))*4
}

// Append adds one quantized vector into the transposed columnar corpus.
func (c *FastScanCorpus) Append(qx IPQuantized) {
	panicOnInvalid("(*FastScanCorpus).Append", ValidateIPQuantized(c.dim, c.bitWidth, qx))
	if !fastScanNibbleSupported(c.mseBitWidth) {
		cp := AllocIPQuantized(c.dim, c.bitWidth)
		copy(cp.MSE, qx.MSE)
		copy(cp.Signs, qx.Signs)
		cp.Norm = qx.Norm
		cp.ResNorm = qx.ResNorm
		c.fallbackVectors = append(c.fallbackVectors, cp)
		c.count++
		c.numBlocks = (c.count + FastScanBlockSize - 1) / FastScanBlockSize
		return
	}

	idx := c.count
	blockIdx := idx / FastScanBlockSize
	lane := idx % FastScanBlockSize
	if lane == 0 {
		c.mseBlocks = append(c.mseBlocks, make([]byte, c.msePairSteps*FastScanBlockSize)...)
		c.signBlocks = append(c.signBlocks, make([]byte, c.signPairSteps*FastScanBlockSize)...)
		c.norms = append(c.norms, make([]float32, FastScanBlockSize)...)
		c.qjlScales = append(c.qjlScales, make([]float32, FastScanBlockSize)...)
		c.numBlocks++
	}
	c.count++

	c.norms[idx] = qx.Norm
	c.qjlScales[idx] = qx.Norm * c.qjlConst * qx.ResNorm

	// Transpose sign bytes: each byte of qx.Signs already holds 2 4-bit sign nibbles!
	signBlock := c.signBlocks[blockIdx*c.signPairSteps*FastScanBlockSize : (blockIdx+1)*c.signPairSteps*FastScanBlockSize]
	for s := 0; s < c.signPairSteps; s++ {
		var b byte
		if s < len(qx.Signs) {
			b = qx.Signs[s]
		}
		signBlock[s*FastScanBlockSize+lane] = b
	}

	if c.msePairSteps == 0 {
		return
	}
	mseBlock := c.mseBlocks[blockIdx*c.msePairSteps*FastScanBlockSize : (blockIdx+1)*c.msePairSteps*FastScanBlockSize]
	switch c.mseBitWidth {
	case 1, 2, 4:
		// Packed MSE bytes already hold two 4-bit nibble groups (low & high)!
		for s := 0; s < c.msePairSteps; s++ {
			var b byte
			if s < len(qx.MSE) {
				b = qx.MSE[s]
			}
			mseBlock[s*FastScanBlockSize+lane] = b
		}
	case 3:
		// Unpack pairs of 3-bit indices into (low nibble = c_{2s}, high nibble = c_{2s+1}).
		fullGroups := c.dim / 8
		for g := 0; g < fullGroups; g++ {
			off := g * 3
			w := uint32(qx.MSE[off]) | (uint32(qx.MSE[off+1]) << 8) | (uint32(qx.MSE[off+2]) << 16)
			stepBase := g * 4
			mseBlock[(stepBase+0)*FastScanBlockSize+lane] = byte(w&7) | byte(((w>>3)&7)<<4)
			mseBlock[(stepBase+1)*FastScanBlockSize+lane] = byte((w>>6)&7) | byte(((w>>9)&7)<<4)
			mseBlock[(stepBase+2)*FastScanBlockSize+lane] = byte((w>>12)&7) | byte(((w>>15)&7)<<4)
			mseBlock[(stepBase+3)*FastScanBlockSize+lane] = byte((w>>18)&7) | byte(((w>>21)&7)<<4)
		}
		if rem := c.dim - fullGroups*8; rem > 0 {
			off := fullGroups * 3
			var w uint32
			for b := 0; off+b < len(qx.MSE); b++ {
				w |= uint32(qx.MSE[off+b]) << uint(b*8)
			}
			remPairs := (rem + 1) / 2
			stepBase := fullGroups * 4
			for p := 0; p < remPairs; p++ {
				c0 := byte((w >> uint((2*p)*3)) & 7)
				var c1 byte
				if 2*p+1 < rem {
					c1 = byte((w >> uint((2*p+1)*3)) & 7)
				}
				mseBlock[(stepBase+p)*FastScanBlockSize+lane] = c0 | (c1 << 4)
			}
		}
	}
}

func (c *FastScanCorpus) validateQuery(fq FastScanQuery) {
	if c == nil {
		panic("turboquant: nil FastScanCorpus")
	}
	if fq.dim != c.dim || int(fq.bitWidth) != c.bitWidth {
		panic(fmt.Sprintf("turboquant: FastScanQuery shape (%d, %d-bit) does not match corpus (%d, %d-bit)", fq.dim, fq.bitWidth, c.dim, c.bitWidth))
	}
}

// ScoreQuery prepares y and scores all vectors in the corpus.
func (c *FastScanCorpus) ScoreQuery(y []float32) []float32 {
	fq := c.q.PrepareFastScanQuery(y)
	return c.ScorePrepared(fq)
}

// ScoreQueryTo prepares y and writes all corpus scores into dst (len == c.Len()).
func (c *FastScanCorpus) ScoreQueryTo(dst []float32, y []float32) {
	fq := c.q.PrepareFastScanQuery(y)
	c.ScorePreparedTo(dst, fq)
}

// ScorePrepared scores all vectors in the corpus using a precomputed FastScanQuery.
func (c *FastScanCorpus) ScorePrepared(fq FastScanQuery) []float32 {
	dst := make([]float32, c.count)
	c.ScorePreparedTo(dst, fq)
	return dst
}

// ScorePreparedTo scores all vectors into caller-owned dst (len == c.Len()) with
// zero heap allocations.
func (c *FastScanCorpus) ScorePreparedTo(dst []float32, fq FastScanQuery) {
	c.validateQuery(fq)
	if len(dst) != c.count {
		panic(fmt.Sprintf("(*FastScanCorpus).ScorePreparedTo: destination length %d, want %d", len(dst), c.count))
	}
	if c.count == 0 {
		return
	}
	c.ScoreRangeTo(dst, fq, 0, c.numBlocks)
}

// ScoreRangeTo scores blocks [startBlock, endBlock) into dst, whose length must
// equal the number of valid corpus vectors in that block range. Safe for
// concurrent multi-core shard execution with zero shared mutable state.
func (c *FastScanCorpus) ScoreRangeTo(dst []float32, fq FastScanQuery, startBlock, endBlock int) {
	c.validateQuery(fq)
	if startBlock < 0 || endBlock < startBlock || endBlock > c.numBlocks {
		panic(fmt.Sprintf("(*FastScanCorpus).ScoreRangeTo: invalid block range [%d, %d) for %d blocks", startBlock, endBlock, c.numBlocks))
	}
	startIdx := startBlock * FastScanBlockSize
	endIdx := endBlock * FastScanBlockSize
	if endIdx > c.count {
		endIdx = c.count
	}
	if startIdx >= endIdx {
		return
	}
	if len(dst) != endIdx-startIdx {
		panic(fmt.Sprintf("(*FastScanCorpus).ScoreRangeTo: destination length %d, want %d", len(dst), endIdx-startIdx))
	}

	if !fastScanNibbleSupported(c.mseBitWidth) {
		pq := *fq.fallback
		for i := startIdx; i < endIdx; i++ {
			dst[i-startIdx] = c.q.InnerProductPreparedTrusted(c.fallbackVectors[i], pq)
		}
		return
	}

	var accMSE [FastScanBlockSize]uint32
	var accSign [FastScanBlockSize]uint32
	mseStride := c.msePairSteps * FastScanBlockSize
	signStride := c.signPairSteps * FastScanBlockSize
	mseBias, mseScale := fq.mseBias, fq.mseScale
	signBias, signScale := fq.signBias, fq.signScale

	outOff := 0
	for b := startBlock; b < endBlock; b++ {
		if c.msePairSteps > 0 {
			adcAccumulateBlock32(&accMSE, &c.mseBlocks[b*mseStride], &fq.mseLUT[0], c.msePairSteps)
		}
		if c.signPairSteps > 0 {
			adcAccumulateBlock32(&accSign, &c.signBlocks[b*signStride], &fq.signLUT[0], c.signPairSteps)
		}

		base := b * FastScanBlockSize
		valid := c.count - base
		if valid > FastScanBlockSize {
			valid = FastScanBlockSize
		}
		norms := c.norms[base : base+valid]
		qjlScales := c.qjlScales[base : base+valid]
		out := dst[outOff : outOff+valid]
		if c.msePairSteps > 0 {
			for lane := 0; lane < valid; lane++ {
				mseVal := mseBias + mseScale*float32(accMSE[lane])
				signVal := signBias + signScale*float32(accSign[lane])
				out[lane] = norms[lane]*mseVal + qjlScales[lane]*signVal
			}
		} else {
			for lane := 0; lane < valid; lane++ {
				signVal := signBias + signScale*float32(accSign[lane])
				out[lane] = qjlScales[lane] * signVal
			}
		}
		outOff += valid
	}
}

// ScoreBatch prepares and scores multiple queries against the corpus.
func (c *FastScanCorpus) ScoreBatch(queries [][]float32) [][]float32 {
	out := make([][]float32, len(queries))
	if len(queries) == 0 {
		return out
	}
	fq := c.q.AllocFastScanQuery()
	for qi, y := range queries {
		c.q.PrepareFastScanQueryTo(&fq, y)
		out[qi] = c.ScorePrepared(fq)
	}
	return out
}

// ScoreBatchTo scores multiple precomputed FastScan queries into a flat dst
// buffer of length len(fqs) * c.Len() (query-major: query q occupies
// dst[q*c.Len() : (q+1)*c.Len()]). Cache-blocks over corpus chunks so L2/L3
// corpus blocks are reused across queries.
func (c *FastScanCorpus) ScoreBatchTo(dst []float32, fqs []FastScanQuery) {
	if len(dst) != len(fqs)*c.count {
		panic(fmt.Sprintf("(*FastScanCorpus).ScoreBatchTo: destination length %d, want %d", len(dst), len(fqs)*c.count))
	}
	if len(fqs) == 0 || c.count == 0 {
		return
	}
	for i := range fqs {
		c.validateQuery(fqs[i])
	}
	const tileBlocks = 64 // 2048 vectors per cache tile
	for tileStart := 0; tileStart < c.numBlocks; tileStart += tileBlocks {
		tileEnd := tileStart + tileBlocks
		if tileEnd > c.numBlocks {
			tileEnd = c.numBlocks
		}
		startIdx := tileStart * FastScanBlockSize
		endIdx := tileEnd * FastScanBlockSize
		if endIdx > c.count {
			endIdx = c.count
		}
		for qi := range fqs {
			c.ScoreRangeTo(dst[qi*c.count+startIdx:qi*c.count+endIdx], fqs[qi], tileStart, tileEnd)
		}
	}
}

// TopK returns up to k highest-scoring hits sorted by descending score (with
// ascending index tie-break).
func (c *FastScanCorpus) TopK(fq FastScanQuery, k int) []FastScanHit {
	return c.TopKFiltered(fq, k, nil)
}

// TopKFiltered returns up to k highest-scoring hits among corpus indices where
// accept(i) is true (nil accept accepts all vectors), sorted by descending
// score and ascending index tie-break.
func (c *FastScanCorpus) TopKFiltered(fq FastScanQuery, k int, accept func(index int) bool) []FastScanHit {
	c.validateQuery(fq)
	if k <= 0 || c.count == 0 {
		return nil
	}
	if k > c.count {
		k = c.count
	}

	hits := make([]FastScanHit, 0, k)
	if !fastScanNibbleSupported(c.mseBitWidth) {
		pq := *fq.fallback
		for i := 0; i < c.count; i++ {
			if accept != nil && !accept(i) {
				continue
			}
			score := c.q.InnerProductPreparedTrusted(c.fallbackVectors[i], pq)
			hits = pushFastScanHeap(hits, k, i, score)
		}
		sortFastScanHits(hits)
		return hits
	}

	var accMSE [FastScanBlockSize]uint32
	var accSign [FastScanBlockSize]uint32
	var blockScores [FastScanBlockSize]float32
	mseStride := c.msePairSteps * FastScanBlockSize
	signStride := c.signPairSteps * FastScanBlockSize
	mseBias, mseScale := fq.mseBias, fq.mseScale
	signBias, signScale := fq.signBias, fq.signScale

	for b := 0; b < c.numBlocks; b++ {
		base := b * FastScanBlockSize
		valid := c.count - base
		if valid > FastScanBlockSize {
			valid = FastScanBlockSize
		}

		var acceptMask uint32 = 0xFFFFFFFF
		if accept != nil {
			acceptMask = 0
			for lane := 0; lane < valid; lane++ {
				if accept(base + lane) {
					acceptMask |= 1 << uint(lane)
				}
			}
			if acceptMask == 0 {
				continue
			}
		}

		if c.msePairSteps > 0 {
			adcAccumulateBlock32(&accMSE, &c.mseBlocks[b*mseStride], &fq.mseLUT[0], c.msePairSteps)
		}
		if c.signPairSteps > 0 {
			adcAccumulateBlock32(&accSign, &c.signBlocks[b*signStride], &fq.signLUT[0], c.signPairSteps)
		}

		norms := c.norms[base : base+valid]
		qjlScales := c.qjlScales[base : base+valid]
		if c.msePairSteps > 0 {
			for lane := 0; lane < valid; lane++ {
				mseVal := mseBias + mseScale*float32(accMSE[lane])
				signVal := signBias + signScale*float32(accSign[lane])
				blockScores[lane] = norms[lane]*mseVal + qjlScales[lane]*signVal
			}
		} else {
			for lane := 0; lane < valid; lane++ {
				signVal := signBias + signScale*float32(accSign[lane])
				blockScores[lane] = qjlScales[lane] * signVal
			}
		}

		if accept == nil {
			for lane := 0; lane < valid; lane++ {
				score := blockScores[lane]
				if len(hits) == k && score < hits[0].Score {
					continue
				}
				hits = pushFastScanHeap(hits, k, base+lane, score)
			}
		} else {
			for lane := 0; lane < valid; lane++ {
				if acceptMask&(1<<uint(lane)) == 0 {
					continue
				}
				score := blockScores[lane]
				if len(hits) == k && score < hits[0].Score {
					continue
				}
				hits = pushFastScanHeap(hits, k, base+lane, score)
			}
		}
	}

	sortFastScanHits(hits)
	return hits
}

// TopKTo writes the top len(indices) results into caller-owned indices and
// scores slices without allocating when len(indices) <= 64.
func (c *FastScanCorpus) TopKTo(indices []uint32, scores []float32, fq FastScanQuery) {
	c.validateQuery(fq)
	k := len(indices)
	if len(scores) != k {
		panic(fmt.Sprintf("(*FastScanCorpus).TopKTo: length mismatch %d indices vs %d scores", k, len(scores)))
	}
	if k == 0 {
		return
	}
	var stackHits [64]FastScanHit
	var hits []FastScanHit
	if k <= len(stackHits) {
		hits = stackHits[:0]
	} else {
		hits = make([]FastScanHit, 0, k)
	}
	hits = c.topKIntoSlice(hits, fq, k)
	for i := 0; i < k; i++ {
		if i < len(hits) {
			indices[i] = uint32(hits[i].Index)
			scores[i] = hits[i].Score
		} else {
			indices[i] = 0
			scores[i] = 0
		}
	}
}

func (c *FastScanCorpus) topKIntoSlice(hits []FastScanHit, fq FastScanQuery, k int) []FastScanHit {
	if c.count == 0 || k <= 0 {
		return hits[:0]
	}
	if k > c.count {
		k = c.count
	}
	if !fastScanNibbleSupported(c.mseBitWidth) {
		pq := *fq.fallback
		for i := 0; i < c.count; i++ {
			score := c.q.InnerProductPreparedTrusted(c.fallbackVectors[i], pq)
			hits = pushFastScanHeap(hits, k, i, score)
		}
		sortFastScanHits(hits)
		return hits
	}

	var accMSE [FastScanBlockSize]uint32
	var accSign [FastScanBlockSize]uint32
	mseStride := c.msePairSteps * FastScanBlockSize
	signStride := c.signPairSteps * FastScanBlockSize
	mseBias, mseScale := fq.mseBias, fq.mseScale
	signBias, signScale := fq.signBias, fq.signScale

	for b := 0; b < c.numBlocks; b++ {
		if c.msePairSteps > 0 {
			adcAccumulateBlock32(&accMSE, &c.mseBlocks[b*mseStride], &fq.mseLUT[0], c.msePairSteps)
		}
		if c.signPairSteps > 0 {
			adcAccumulateBlock32(&accSign, &c.signBlocks[b*signStride], &fq.signLUT[0], c.signPairSteps)
		}
		base := b * FastScanBlockSize
		valid := c.count - base
		if valid > FastScanBlockSize {
			valid = FastScanBlockSize
		}
		norms := c.norms[base : base+valid]
		qjlScales := c.qjlScales[base : base+valid]
		for lane := 0; lane < valid; lane++ {
			var score float32
			if c.msePairSteps > 0 {
				mseVal := mseBias + mseScale*float32(accMSE[lane])
				signVal := signBias + signScale*float32(accSign[lane])
				score = norms[lane]*mseVal + qjlScales[lane]*signVal
			} else {
				signVal := signBias + signScale*float32(accSign[lane])
				score = qjlScales[lane] * signVal
			}
			if len(hits) == k && score < hits[0].Score {
				continue
			}
			hits = pushFastScanHeap(hits, k, base+lane, score)
		}
	}
	sortFastScanHits(hits)
	return hits
}

// TopKBatch returns top-k hits for each prepared FastScanQuery in fqs.
func (c *FastScanCorpus) TopKBatch(fqs []FastScanQuery, k int) [][]FastScanHit {
	out := make([][]FastScanHit, len(fqs))
	for qi := range fqs {
		out[qi] = c.TopK(fqs[qi], k)
	}
	return out
}

// TopKBatchTo writes top-k indices and scores for each query in fqs into flat
// caller-owned slices of length len(fqs)*k.
func (c *FastScanCorpus) TopKBatchTo(indices []uint32, scores []float32, fqs []FastScanQuery, k int) {
	if len(indices) != len(fqs)*k || len(scores) != len(fqs)*k {
		panic("(*FastScanCorpus).TopKBatchTo: destination slice length mismatch")
	}
	if k == 0 || len(fqs) == 0 {
		return
	}
	for qi := range fqs {
		c.TopKTo(indices[qi*k:(qi+1)*k], scores[qi*k:(qi+1)*k], fqs[qi])
	}
}

func betterFastScanHit(a, b FastScanHit) bool {
	if a.Score != b.Score {
		return a.Score > b.Score
	}
	return a.Index < b.Index
}

func pushFastScanHeap(h []FastScanHit, k, idx int, score float32) []FastScanHit {
	cand := FastScanHit{Index: idx, Score: score}
	if len(h) < k {
		h = append(h, cand)
		siftFastScanWorstUp(h, len(h)-1)
		return h
	}
	if !betterFastScanHit(cand, h[0]) {
		return h
	}
	h[0] = cand
	siftFastScanWorstDown(h, 0)
	return h
}

func siftFastScanWorstUp(h []FastScanHit, i int) {
	for i > 0 {
		parent := (i - 1) / 2
		if !betterFastScanHit(h[parent], h[i]) {
			return
		}
		h[parent], h[i] = h[i], h[parent]
		i = parent
	}
}

func siftFastScanWorstDown(h []FastScanHit, i int) {
	n := len(h)
	for {
		left := 2*i + 1
		if left >= n {
			return
		}
		worst := left
		right := left + 1
		if right < n && betterFastScanHit(h[left], h[right]) {
			worst = right
		}
		if !betterFastScanHit(h[i], h[worst]) {
			return
		}
		h[i], h[worst] = h[worst], h[i]
		i = worst
	}
}

func sortFastScanHits(h []FastScanHit) {
	for i := 1; i < len(h); i++ {
		cur := h[i]
		j := i - 1
		for ; j >= 0 && betterFastScanHit(cur, h[j]); j-- {
			h[j+1] = h[j]
		}
		h[j+1] = cur
	}
}

func unsafeByteSlice(ptr *byte, n int) []byte {
	return unsafe.Slice(ptr, n)
}

func adcAccumulateBlock32Scalar(dst *[32]uint32, codes *byte, luts *byte, pairSteps int) {
	if pairSteps <= 0 {
		*dst = [32]uint32{}
		return
	}
	codeSlice := unsafeByteSlice(codes, pairSteps*32)
	lutSlice := unsafeByteSlice(luts, pairSteps*32)
	var sums [32]uint32
	for s := 0; s < pairSteps; s++ {
		cBlock := codeSlice[s*32 : s*32+32]
		lutLo := lutSlice[s*32 : s*32+16]
		lutHi := lutSlice[s*32+16 : s*32+32]
		for i := 0; i < 32; i++ {
			b := cBlock[i]
			sums[i] += uint32(lutLo[b&0x0F]) + uint32(lutHi[b>>4])
		}
	}
	*dst = sums
}
