package turboquant

import (
	"crypto/rand"
	"encoding/binary"
	"math"
	mrand "math/rand"
	"sync"
)

// IPQuantizer provides unbiased inner-product-preserving quantization.
// Uses TurboQuant_mse at bit-width (b-1) + 1-bit QJL on the residual.
// Safe for concurrent use after construction.
type IPQuantizer struct {
	dim      int
	bitWidth int
	seed     int64
	mse      *Quantizer
	proj     []float32 // d×d Gaussian matrix for QJL
	proj8    []float32 // 8-row blocked projection for grouped QJL kernels
	srht     *srhtQJL  // structured O(d log d) SRHT QJL when enabled
	pool     sync.Pool
}

// IPQuantized holds the two-stage quantization result.
//
// Norm is the L2 norm of the original input vector (0 for the zero vector).
// Every inner-product estimate and reconstruction is rescaled by it, per the
// paper's norm-storage note for non-unit inputs. Values decoded from legacy
// payloads that predate the field default to Norm = 1, which preserves their
// old unit-space semantics; a hand-built IPQuantized with a zero Norm scores
// as the zero vector.
type IPQuantized struct {
	MSE     []byte  // packed MSE indices (b-1 bits per coordinate)
	Signs   []byte  // packed QJL sign bits (1 bit per coordinate)
	ResNorm float32 // L2 norm of the unit-space MSE residual
	Norm    float32 // L2 norm of the original input vector
}

// PreparedQuery precomputes S^T * y for amortized IP queries.
type PreparedQuery struct {
	signLUT []float32 // per-sign-byte QJL contribution table
	mseLUT  []float32 // per-packed-byte MSE contribution table when supported
	rotY    []float32 // y rotated into the MSE domain once

	mseBitWidth uint8

	// bound is the memoized state for ScoreUpperBound. boundComputed guards the
	// one-time O(LUT-bytes) pass that derives boundA (= Σ_b max_v signLUT) and
	// boundB (= Σ_b max_v mseLUT); both are query constants. Stored behind a
	// pointer so the zero PreparedQuery value and value copies share one cache.
	bound *scoreBoundCache
}

type scoreBoundCache struct {
	once     sync.Once
	a        float32 // Σ_b max_v signLUT[b*256+v] = ||S·y||_1
	b        float32 // Σ_b max_v mseLUT[b*256+v]  (only meaningful when prunable)
	prunable bool    // true iff an MSE LUT exists for this bit width
}

type ipScratch struct {
	residual []float32
	qjlDots  []float32
	work     []float32
}

// IPQuantizedSizes returns the byte lengths required for the MSE and sign
// payloads of an IP-quantized vector.
func IPQuantizedSizes(dim, bitWidth int) (mseBytes, signBytes int) {
	panicOnInvalid("turboquant.IPQuantizedSizes", validateDim(dim))
	panicOnInvalid("turboquant.IPQuantizedSizes", validateIPBitWidth(bitWidth))
	return PackedSize(dim, bitWidth-1), (dim + 7) / 8
}

// AllocIPQuantized allocates a reusable storage buffer for a single IP-quantized
// vector. The returned struct owns a single backing allocation shared by MSE and
// Signs.
func AllocIPQuantized(dim, bitWidth int) IPQuantized {
	mseBytes, signBytes := IPQuantizedSizes(dim, bitWidth)
	storage := make([]byte, mseBytes+signBytes)
	return IPQuantized{
		MSE:   storage[:mseBytes],
		Signs: storage[mseBytes:],
		// Default to unit norm so a hand-filled buffer (MSE/Signs/ResNorm set
		// from external storage, Norm left untouched) scores in unit space
		// rather than as the zero vector. QuantizeTo overwrites Norm on every
		// path, so this costs nothing for the normal flow.
		Norm: 1,
	}
}

// NewIP creates an inner-product-optimal quantizer with random seed.
// The default constructor uses the fast structured Walsh-Hadamard rotation in
// the MSE stage.
func NewIP(dim, bitWidth int) *IPQuantizer {
	var seedBytes [8]byte
	rand.Read(seedBytes[:])
	seed := int64(binary.LittleEndian.Uint64(seedBytes[:]))
	return NewIPHadamardWithSeed(dim, bitWidth, seed)
}

// NewIPHadamard creates an inner-product-optimal quantizer whose MSE stage uses
// a structured Walsh-Hadamard rotation.
func NewIPHadamard(dim, bitWidth int) *IPQuantizer {
	var seedBytes [8]byte
	rand.Read(seedBytes[:])
	seed := int64(binary.LittleEndian.Uint64(seedBytes[:]))
	return NewIPHadamardWithSeed(dim, bitWidth, seed)
}

// NewIPDense creates an inner-product-optimal quantizer with the legacy dense
// QR rotation in the MSE stage.
func NewIPDense(dim, bitWidth int) *IPQuantizer {
	var seedBytes [8]byte
	rand.Read(seedBytes[:])
	seed := int64(binary.LittleEndian.Uint64(seedBytes[:]))
	return NewIPDenseWithSeed(dim, bitWidth, seed)
}

// NewIPWithSeed creates a deterministic inner-product-optimal quantizer using
// the default fast structured Walsh-Hadamard rotation in the MSE stage.
func NewIPWithSeed(dim, bitWidth int, seed int64) *IPQuantizer {
	return NewIPHadamardWithSeed(dim, bitWidth, seed)
}

// NewIPDenseWithSeed creates a deterministic inner-product-optimal quantizer
// with the legacy dense QR rotation in the MSE stage. A bit width of 1 has no
// MSE stage and quantizes with the pure QJL sign estimator.
func NewIPDenseWithSeed(dim, bitWidth int, seed int64) *IPQuantizer {
	panicOnInvalid("turboquant.NewIPDense", validateDim(dim))
	panicOnInvalid("turboquant.NewIPDense", validateIPBitWidth(bitWidth))
	var mseQ *Quantizer
	if bitWidth >= 2 {
		mseQ = NewDenseWithSeed(dim, bitWidth-1, seed)
	}
	return newIPQuantizer(dim, bitWidth, seed, mseQ)
}

// NewIPHadamardWithSeed creates a deterministic inner-product-optimal quantizer
// whose MSE stage uses a structured Walsh-Hadamard rotation. A bit width of 1
// has no MSE stage and quantizes with the pure QJL sign estimator.
func NewIPHadamardWithSeed(dim, bitWidth int, seed int64) *IPQuantizer {
	panicOnInvalid("turboquant.NewIPHadamard", validateDim(dim))
	panicOnInvalid("turboquant.NewIPHadamard", validateIPBitWidth(bitWidth))
	var mseQ *Quantizer
	if bitWidth >= 2 {
		mseQ = NewHadamardWithSeed(dim, bitWidth-1, seed)
	}
	return newIPQuantizer(dim, bitWidth, seed, mseQ)
}

// NewIPHadamardRoundsWithSeed creates a deterministic inner-product-optimal
// quantizer with an explicit structured Walsh-Hadamard round count in the MSE
// stage. rounds must be 1-8. A bit width of 1 has no MSE stage and quantizes
// with the pure QJL sign estimator.
func NewIPHadamardRoundsWithSeed(dim, bitWidth, rounds int, seed int64) *IPQuantizer {
	panicOnInvalid("turboquant.NewIPHadamardRounds", validateDim(dim))
	panicOnInvalid("turboquant.NewIPHadamardRounds", validateIPBitWidth(bitWidth))
	panicOnInvalid("turboquant.NewIPHadamardRounds", validateRounds(rounds))
	var mseQ *Quantizer
	if bitWidth >= 2 {
		mseQ = NewHadamardRoundsWithSeed(dim, bitWidth-1, rounds, seed)
	}
	return newIPQuantizer(dim, bitWidth, seed, mseQ)
}

// IPOption configures an IPQuantizer constructed via NewIPWithOptions.
type IPOption func(*ipOptions)

type ipOptions struct {
	hasSeed  bool
	seed     int64
	rounds   int
	useSRHT  bool
	useDense bool
}

// WithIPSeed sets the deterministic RNG seed for NewIPWithOptions.
func WithIPSeed(seed int64) IPOption {
	return func(o *ipOptions) {
		o.hasSeed = true
		o.seed = seed
	}
}

// WithSRHTQJL configures the QJL stage to use a structured O(d log d)
// Walsh-Hadamard SRHT projection and rotated-space MSE residual instead of an
// O(d^2) dense Gaussian matrix.
func WithSRHTQJL() IPOption {
	return func(o *ipOptions) {
		o.useSRHT = true
	}
}

// WithHadamardRounds sets the structured Walsh-Hadamard round count (1-8) for
// NewIPWithOptions.
func WithHadamardRounds(rounds int) IPOption {
	return func(o *ipOptions) {
		o.rounds = rounds
	}
}

// NewIPWithOptions constructs an IPQuantizer with functional options.
func NewIPWithOptions(dim, bitWidth int, opts ...IPOption) *IPQuantizer {
	cfg := ipOptions{rounds: DefaultHadamardRounds}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	seed := cfg.seed
	if !cfg.hasSeed {
		var seedBytes [8]byte
		_, _ = rand.Read(seedBytes[:])
		seed = int64(binary.LittleEndian.Uint64(seedBytes[:]))
	}
	if cfg.useSRHT {
		return NewIPSRHTRoundsWithSeed(dim, bitWidth, cfg.rounds, seed)
	}
	if cfg.useDense {
		return NewIPDenseWithSeed(dim, bitWidth, seed)
	}
	return NewIPHadamardRoundsWithSeed(dim, bitWidth, cfg.rounds, seed)
}

// NewIPSRHT creates an inner-product-optimal quantizer whose MSE and QJL stages
// both use structured O(d log d) Walsh-Hadamard transforms, eliminating the
// O(d^2) dense QJL matrix and computing the MSE residual directly in rotated space.
func NewIPSRHT(dim, bitWidth int) *IPQuantizer {
	var seedBytes [8]byte
	_, _ = rand.Read(seedBytes[:])
	seed := int64(binary.LittleEndian.Uint64(seedBytes[:]))
	return NewIPSRHTWithSeed(dim, bitWidth, seed)
}

// NewIPSRHTWithSeed creates a deterministic inner-product-optimal quantizer
// backed by structured O(d log d) Walsh-Hadamard MSE and SRHT QJL transforms.
func NewIPSRHTWithSeed(dim, bitWidth int, seed int64) *IPQuantizer {
	return NewIPSRHTRoundsWithSeed(dim, bitWidth, DefaultHadamardRounds, seed)
}

// NewIPSRHTRoundsWithSeed creates a deterministic inner-product-optimal
// quantizer backed by structured O(d log d) Walsh-Hadamard MSE and SRHT QJL
// transforms with an explicit round count (1-8).
func NewIPSRHTRoundsWithSeed(dim, bitWidth, rounds int, seed int64) *IPQuantizer {
	panicOnInvalid("turboquant.NewIPSRHTRounds", validateDim(dim))
	panicOnInvalid("turboquant.NewIPSRHTRounds", validateIPBitWidth(bitWidth))
	panicOnInvalid("turboquant.NewIPSRHTRounds", validateRounds(rounds))
	var mseQ *Quantizer
	if bitWidth >= 2 {
		mseQ = NewHadamardRoundsWithSeed(dim, bitWidth-1, rounds, seed)
	}
	qjlSeed := seed ^ 0x5DEECE66D
	qjlRng := mrand.New(mrand.NewSource(qjlSeed))
	srht := newSRHTQJL(dim, rounds, qjlRng)
	return newIPQuantizerWithSRHT(dim, bitWidth, seed, mseQ, srht)
}

func newIPQuantizerWithSRHT(dim, bitWidth int, seed int64, mseQ *Quantizer, srht *srhtQJL) *IPQuantizer {
	q := &IPQuantizer{
		dim:      dim,
		bitWidth: bitWidth,
		seed:     seed,
		mse:      mseQ,
		srht:     srht,
	}
	q.pool.New = func() any {
		return &ipScratch{
			residual: make([]float32, dim),
			qjlDots:  make([]float32, dim),
			work:     make([]float32, dim),
		}
	}
	return q
}

func newIPQuantizer(dim, bitWidth int, seed int64, mseQ *Quantizer) *IPQuantizer {
	panicOnInvalid("turboquant.NewIP", validateDim(dim))
	panicOnInvalid("turboquant.NewIP", validateIPBitWidth(bitWidth))
	// CRITICAL: MSE rotation and QJL projection must be independent.
	qjlSeed := seed ^ 0x5DEECE66D
	qjlRng := mrand.New(mrand.NewSource(qjlSeed))
	proj := generateGaussianMatrix(dim, qjlRng)
	return newIPQuantizerWithProjection(dim, bitWidth, seed, mseQ, proj)
}

func newIPQuantizerWithProjection(dim, bitWidth int, seed int64, mseQ *Quantizer, proj []float32) *IPQuantizer {
	q := &IPQuantizer{
		dim:      dim,
		bitWidth: bitWidth,
		seed:     seed,
		mse:      mseQ,
		proj:     proj,
		proj8:    blockProjectionRows8(proj, dim),
	}
	q.pool.New = func() any {
		return &ipScratch{
			residual: make([]float32, dim),
			qjlDots:  make([]float32, dim),
			work:     make([]float32, dim),
		}
	}
	return q
}

func (q *IPQuantizer) Dim() int      { return q.dim }
func (q *IPQuantizer) BitWidth() int { return q.bitWidth }
func (q *IPQuantizer) Seed() int64   { return q.seed }
func (q *IPQuantizer) RotationKind() string {
	if q.mse == nil {
		return "none"
	}
	return q.mse.RotationKind()
}

// QJLKind returns the QJL projection family ("gaussian" or "srht").
func (q *IPQuantizer) QJLKind() string {
	if q.srht != nil {
		return "srht"
	}
	return "gaussian"
}

// mseStageBits returns the MSE-stage bit width, or 0 when bitWidth == 1
// (pure QJL, no MSE stage).
func (q *IPQuantizer) mseStageBits() int {
	if q.mse == nil {
		return 0
	}
	return q.mse.bitWidth
}

// Quantize returns the two-stage quantization result.
func (q *IPQuantizer) Quantize(vec []float32) IPQuantized {
	qx := AllocIPQuantized(q.dim, q.bitWidth)
	q.QuantizeTo(&qx, vec)
	return qx
}

// QuantizeTo compresses vec into caller-owned storage. dst must have been
// allocated for this quantizer's dimension and bit width.
func (q *IPQuantizer) QuantizeTo(dst *IPQuantized, vec []float32) {
	if dst == nil {
		panic("(*IPQuantizer).QuantizeTo: turboquant: nil destination")
	}
	panicOnInvalid("(*IPQuantizer).QuantizeTo", ValidateVector(q.dim, vec))
	panicOnInvalid("(*IPQuantizer).QuantizeTo", ValidateIPQuantized(q.dim, q.bitWidth, *dst))

	buf := q.pool.Get().(*ipScratch)
	defer q.pool.Put(buf)

	if q.mse == nil {
		// b=1: no MSE stage. The residual is the unit-normalized input, so
		// ResNorm is exactly 1 (0 for the zero vector) and the signs encode
		// the pure QJL estimator.
		norm := vecNorm(vec)
		dst.Norm = norm
		scale := float32(1.0)
		if norm > 1e-12 {
			scale = 1.0 / norm
		}
		for i := range vec {
			buf.residual[i] = vec[i] * scale
		}
		if q.srht != nil {
			dst.ResNorm = q.srht.projectSigns(dst.Signs, buf.residual, buf.work, buf.qjlDots)
			return
		}
		dst.ResNorm = qjlProjectBlocked(dst.Signs, buf.residual, q.proj, q.proj8, q.dim)
		return
	}

	mseBuf := q.mse.pool.Get().(*scratchBuf)
	defer q.mse.pool.Put(mseBuf)

	mseNorm := q.mse.quantizeToBuf(dst.MSE, vec, mseBuf)
	dst.Norm = mseNorm

	if q.srht != nil {
		// Rotated-space residual: mseBuf.rotated already holds R*(vec/norm) and
		// mseBuf.indices holds the quantized codebook indices. Compute the unit-space
		// residual directly in the rotated domain without unpacking or running R^-1.
		for i := 0; i < q.dim; i++ {
			buf.residual[i] = mseBuf.rotated[i] - q.mse.cb.centroidValue(mseBuf.indices[i])
		}
		dst.ResNorm = q.srht.projectSigns(dst.Signs, buf.residual, mseBuf.work, buf.qjlDots)
		return
	}

	q.mse.dequantizeToBuf(buf.residual, dst.MSE, mseBuf)

	scale := float32(1.0)
	if mseNorm > 1e-12 {
		scale = 1.0 / mseNorm
	}
	for i := range vec {
		buf.residual[i] = vec[i]*scale - buf.residual[i]
	}

	dst.ResNorm = qjlProjectBlocked(dst.Signs, buf.residual, q.proj, q.proj8, q.dim)
}

// Dequantize reconstructs an approximate vector at the original input scale.
func (q *IPQuantizer) Dequantize(qx IPQuantized) []float32 {
	panicOnInvalid("(*IPQuantizer).Dequantize", ValidateIPQuantized(q.dim, q.bitWidth, qx))
	if q.srht != nil {
		recon := make([]float32, q.dim)
		buf := q.pool.Get().(*ipScratch)
		defer q.pool.Put(buf)
		if q.mse == nil {
			q.srht.dequantizeInto(recon, qx.Signs, qx.ResNorm, buf.work, buf.qjlDots)
			for i := range recon {
				recon[i] *= qx.Norm
			}
			return recon
		}
		mseBuf := q.mse.pool.Get().(*scratchBuf)
		defer q.mse.pool.Put(mseBuf)
		unpackIndices(mseBuf.indices, qx.MSE, q.dim, q.mse.bitWidth)
		q.srht.dequantizeInto(buf.residual, qx.Signs, qx.ResNorm, mseBuf.work, buf.qjlDots)
		for i := 0; i < q.dim; i++ {
			mseBuf.rotated[i] = q.mse.cb.centroidValue(mseBuf.indices[i]) + buf.residual[i]
		}
		q.mse.rotation.applyInverse(recon, mseBuf.rotated, mseBuf.work)
		for i := range recon {
			recon[i] *= qx.Norm
		}
		return recon
	}
	mseRecon := make([]float32, q.dim)
	if q.mse != nil {
		mseRecon = q.mse.Dequantize(qx.MSE)
	}
	// Add QJL reconstruction, then rescale by the stored input norm:
	// norm * (mse_recon + sqrt(pi/2)/d * resNorm * S^T * sign_vector)
	scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
	for i := 0; i < q.dim; i++ {
		var sum float32
		for j := 0; j < q.dim; j++ {
			signBit := qx.Signs[j/8] & (1 << uint(j%8))
			s := float32(-1.0)
			if signBit != 0 {
				s = 1.0
			}
			sum += q.proj[j*q.dim+i] * s // S^T[i][j] = S[j][i]
		}
		mseRecon[i] = qx.Norm * (mseRecon[i] + scale*sum)
	}
	return mseRecon
}

// InnerProduct estimates <x, y> from quantized x and raw y.
// Asymmetric: does NOT reconstruct the full vector.
// Unbiased: E[InnerProduct(Quantize(x), y)] = <x, y>
func (q *IPQuantizer) InnerProduct(qx IPQuantized, y []float32) float32 {
	panicOnInvalid("(*IPQuantizer).InnerProduct", ValidateIPQuantized(q.dim, q.bitWidth, qx))
	panicOnInvalid("(*IPQuantizer).InnerProduct", ValidateVector(q.dim, y))
	if q.srht != nil {
		buf := q.pool.Get().(*ipScratch)
		defer q.pool.Put(buf)
		if q.mse == nil {
			qjlDot := q.srht.innerProduct(qx.Signs, qx.ResNorm, y, buf.work, buf.qjlDots)
			return qx.Norm * qjlDot
		}
		mseBuf := q.mse.pool.Get().(*scratchBuf)
		defer q.mse.pool.Put(mseBuf)
		q.mse.rotation.apply(mseBuf.rotated, y, mseBuf.work)
		mseDot := q.mse.innerProductRotatedBuf(qx.MSE, 1, mseBuf.rotated, mseBuf.indices)
		qjlDot := q.srht.innerProduct(qx.Signs, qx.ResNorm, mseBuf.rotated, mseBuf.work, buf.qjlDots)
		return qx.Norm * (mseDot + qjlDot)
	}
	var mseDot float32
	if q.mse != nil {
		mseDot = q.mse.InnerProduct(qx.MSE, 1, y)
	}
	// QJL part
	qjlDot := qjlInnerProductBlocked(qx.Signs, qx.ResNorm, y, q.proj, q.proj8, q.dim)
	return qx.Norm * (mseDot + qjlDot)
}

// AllocPreparedQuery allocates reusable storage for a prepared query of the
// given dimension.
func AllocPreparedQuery(dim int) PreparedQuery {
	panicOnInvalid("turboquant.AllocPreparedQuery", validateDim(dim))
	return PreparedQuery{
		signLUT: make([]float32, preparedQuerySignLUTLen(dim)),
		rotY:    make([]float32, dim),
		bound:   &scoreBoundCache{},
	}
}

func preparedQuerySignLUTLen(dim int) int {
	return ((dim + 7) / 8) * 256
}

func buildSignedNibbleTable(dst *[16]float32, weights []float32) {
	size := 1 << len(weights)
	for value := 0; value < size; value++ {
		mask := value
		var sum float32
		for i := 0; i < len(weights); i++ {
			if mask&1 != 0 {
				sum += weights[i]
			} else {
				sum -= weights[i]
			}
			mask >>= 1
		}
		dst[value] = sum
	}
	for offset := size; offset < len(dst); offset += size {
		copy(dst[offset:offset+size], dst[:size])
	}
}

func buildSignedNibbleTable4(dst *[16]float32, w0, w1, w2, w3 float32) {
	var p0 [2]float32
	var p1 [2]float32
	var p2 [2]float32
	var p3 [2]float32
	p0[0], p0[1] = -w0, w0
	p1[0], p1[1] = -w1, w1
	p2[0], p2[1] = -w2, w2
	p3[0], p3[1] = -w3, w3
	for b3 := 0; b3 < 2; b3++ {
		v3 := p3[b3]
		base3 := b3 << 3
		for b2 := 0; b2 < 2; b2++ {
			v23 := v3 + p2[b2]
			base23 := base3 | (b2 << 2)
			for b1 := 0; b1 < 2; b1++ {
				v231 := v23 + p1[b1]
				base231 := base23 | (b1 << 1)
				dst[base231] = v231 + p0[0]
				dst[base231|1] = v231 + p0[1]
			}
		}
	}
}

func combineNibbleTables256(dst []float32, low, high *[16]float32) {
	for hi := 0; hi < 16; hi++ {
		highVal := high[hi]
		row := hi << 4
		for lo := 0; lo < 16; lo++ {
			dst[row|lo] = low[lo] + highVal
		}
	}
}

func fillPreparedSignTable(dst []float32, weights []float32) {
	if len(weights) == 8 {
		var low [16]float32
		var high [16]float32
		buildSignedNibbleTable4(&low, weights[0], weights[1], weights[2], weights[3])
		buildSignedNibbleTable4(&high, weights[4], weights[5], weights[6], weights[7])
		combineNibbleTables256(dst, &low, &high)
		return
	}
	var low [16]float32
	var high [16]float32
	lowCount := len(weights)
	if lowCount > 4 {
		lowCount = 4
	}
	buildSignedNibbleTable(&low, weights[:lowCount])
	if len(weights) > 4 {
		buildSignedNibbleTable(&high, weights[4:])
	} else {
		buildSignedNibbleTable(&high, nil)
	}
	combineNibbleTables256(dst, &low, &high)
}

func fillPreparedSignTable8(dst []float32, dots [8]float32) {
	var low [16]float32
	var high [16]float32
	buildSignedNibbleTable4(&low, dots[0], dots[1], dots[2], dots[3])
	buildSignedNibbleTable4(&high, dots[4], dots[5], dots[6], dots[7])
	combineNibbleTables256(dst, &low, &high)
}

func preparedQueryMSELUTLen(dim, bitWidth int) int {
	switch bitWidth {
	case 1, 2, 4, 8:
		return PackedSize(dim, bitWidth) * 256
	case 3:
		return ((dim + 1) / 2) * 64
	default:
		return 0
	}
}

// AllocPreparedQuery allocates reusable storage sized for this quantizer,
// including the fast prepared MSE lookup table when supported.
func (q *IPQuantizer) AllocPreparedQuery() PreparedQuery {
	pq := AllocPreparedQuery(q.dim)
	pq.mseBitWidth = uint8(q.mseStageBits())
	if n := preparedQueryMSELUTLen(q.dim, q.mseStageBits()); n > 0 {
		pq.mseLUT = make([]float32, n)
	}
	return pq
}

// PrepareQuery precomputes S^T * y for efficient repeated IP queries.
func (q *IPQuantizer) PrepareQuery(y []float32) PreparedQuery {
	pq := q.AllocPreparedQuery()
	q.PrepareQueryTo(&pq, y)
	return pq
}

// PrepareQueryTo precomputes query state into caller-owned storage.
func (q *IPQuantizer) PrepareQueryTo(dst *PreparedQuery, y []float32) {
	if dst == nil {
		panic("(*IPQuantizer).PrepareQueryTo: turboquant: nil destination")
	}
	panicOnInvalid("(*IPQuantizer).PrepareQuery", ValidateVector(q.dim, y))
	panicOnInvalid("(*IPQuantizer).PrepareQueryTo", ValidatePreparedQuery(q.dim, *dst))
	q.PrepareQueryToTrusted(dst, y)
}

// PrepareQueryToTrusted precomputes query state into caller-owned storage
// without revalidating dst. The caller must ensure dst matches this quantizer's
// shape and y has the correct dimension.
func (q *IPQuantizer) PrepareQueryToTrusted(dst *PreparedQuery, y []float32) {
	if dst == nil {
		panic("(*IPQuantizer).PrepareQueryToTrusted: turboquant: nil destination")
	}
	if dst.mseBitWidth != 0 && int(dst.mseBitWidth) != q.mseStageBits() {
		panic("(*IPQuantizer).PrepareQueryToTrusted: turboquant: prepared query buffer bit width mismatch")
	}
	if dst.bound != nil {
		*dst.bound = scoreBoundCache{}
	}
	signBytes := (q.dim + 7) / 8
	fullBytes := q.dim / 8
	if q.srht != nil {
		ipBuf := q.pool.Get().(*ipScratch)
		src := y
		if q.mse != nil {
			buf := q.mse.pool.Get().(*scratchBuf)
			q.mse.rotation.apply(dst.rotY, y, buf.work)
			q.mse.pool.Put(buf)
			if len(dst.mseLUT) != 0 {
				q.mse.buildPreparedDotLUT(dst.mseLUT, dst.rotY)
			}
			src = dst.rotY
		} else {
			clear(dst.rotY)
		}
		q.srht.projectQuery(ipBuf.qjlDots, src, ipBuf.work)
		for byteIdx := 0; byteIdx < fullBytes; byteIdx++ {
			base := byteIdx * 8
			var dots [8]float32
			copy(dots[:], ipBuf.qjlDots[base:base+8])
			fillPreparedSignTable8(dst.signLUT[byteIdx*256:(byteIdx+1)*256], dots)
		}
		for byteIdx := fullBytes; byteIdx < signBytes; byteIdx++ {
			base := byteIdx * 8
			width := q.dim - base
			if width <= 0 {
				break
			}
			fillPreparedSignTable(dst.signLUT[byteIdx*256:(byteIdx+1)*256], ipBuf.qjlDots[base:base+width])
		}
		q.pool.Put(ipBuf)
		return
	}
	for byteIdx := 0; byteIdx < fullBytes; byteIdx++ {
		base := byteIdx * 8
		var dots [8]float32
		if len(q.proj8) != 0 {
			block := q.proj8[byteIdx*q.dim*8 : (byteIdx+1)*q.dim*8]
			dotFloat32Rows8Blocked(&dots, block, y)
		} else {
			dotFloat32Rows8(&dots, q.proj[base*q.dim:(base+8)*q.dim], y)
		}
		table := dst.signLUT[byteIdx*256 : (byteIdx+1)*256]
		fillPreparedSignTable8(table, dots)
	}
	for byteIdx := fullBytes; byteIdx < signBytes; byteIdx++ {
		base := byteIdx * 8
		width := q.dim - base
		if width <= 0 {
			break
		}
		var dots [8]float32
		for bit := 0; bit < width; bit++ {
			row := (base + bit) * q.dim
			dots[bit] = DotFloat32s(q.proj[row:row+q.dim], y)
		}
		table := dst.signLUT[byteIdx*256 : (byteIdx+1)*256]
		fillPreparedSignTable(table, dots[:width])
	}
	if q.mse == nil {
		for i := range dst.rotY {
			dst.rotY[i] = 0
		}
		return
	}
	buf := q.mse.pool.Get().(*scratchBuf)
	q.mse.rotation.apply(dst.rotY, y, buf.work)
	q.mse.pool.Put(buf)
	if len(dst.mseLUT) != 0 {
		q.mse.buildPreparedDotLUT(dst.mseLUT, dst.rotY)
	}
}

// InnerProductPrepared estimates <x, y> using a precomputed query projection.
func (q *IPQuantizer) InnerProductPrepared(qx IPQuantized, pq PreparedQuery) float32 {
	panicOnInvalid("(*IPQuantizer).InnerProductPrepared", ValidateIPQuantized(q.dim, q.bitWidth, qx))
	panicOnInvalid("(*IPQuantizer).InnerProductPrepared", ValidatePreparedQuery(q.dim, pq))
	return q.innerProductPreparedTrusted(qx, pq)
}

// InnerProductPreparedTrusted estimates <x, y> using a precomputed query
// projection without revalidating qx or pq. The caller must ensure both values
// were produced for this quantizer's dimension and bit width.
func (q *IPQuantizer) InnerProductPreparedTrusted(qx IPQuantized, pq PreparedQuery) float32 {
	return q.innerProductPreparedTrusted(qx, pq)
}

// InnerProductPreparedBatchTo scores one quantized vector against multiple
// prepared queries into caller-owned storage. dst length must match len(pqs).
func (q *IPQuantizer) InnerProductPreparedBatchTo(dst []float32, qx IPQuantized, pqs []PreparedQuery) {
	if len(dst) != len(pqs) {
		panic("(*IPQuantizer).InnerProductPreparedBatchTo: turboquant: destination/query length mismatch")
	}
	panicOnInvalid("(*IPQuantizer).InnerProductPreparedBatchTo", ValidateIPQuantized(q.dim, q.bitWidth, qx))
	for i := range pqs {
		panicOnInvalid("(*IPQuantizer).InnerProductPreparedBatchTo", ValidatePreparedQuery(q.dim, pqs[i]))
	}
	q.InnerProductPreparedBatchToTrusted(dst, qx, pqs)
}

// InnerProductPreparedBatchToTrusted scores one quantized vector against
// multiple prepared queries into caller-owned storage without revalidating qx
// or pqs. The caller must ensure all values match this quantizer's shape.
func (q *IPQuantizer) InnerProductPreparedBatchToTrusted(dst []float32, qx IPQuantized, pqs []PreparedQuery) {
	if len(dst) != len(pqs) {
		panic("(*IPQuantizer).InnerProductPreparedBatchToTrusted: turboquant: destination/query length mismatch")
	}
	for i := range dst {
		dst[i] = 0
	}
	if len(pqs) == 0 {
		return
	}

	wantMSELUT := preparedQueryMSELUTLen(q.dim, q.mseStageBits())
	allFastMSE := wantMSELUT != 0
	for i := range pqs {
		if int(pqs[i].mseBitWidth) != q.mseStageBits() || len(pqs[i].mseLUT) != wantMSELUT {
			allFastMSE = false
			break
		}
	}

	switch len(pqs) {
	case 1:
		q.innerProductPreparedBatch1(dst, qx, pqs[0], allFastMSE)
	case 2:
		q.innerProductPreparedBatch2(dst, qx, pqs[0], pqs[1], allFastMSE)
	case 3:
		q.innerProductPreparedBatch3(dst, qx, pqs[0], pqs[1], pqs[2], allFastMSE)
	case 4:
		q.innerProductPreparedBatch4(dst, qx, pqs[0], pqs[1], pqs[2], pqs[3], allFastMSE)
	default:
		q.innerProductPreparedBatchN(dst, qx, pqs, allFastMSE)
	}
}

// ScoreUpperBound returns a provably-correct upper bound on the inner-product
// score for any corpus vector with the given input norm and residual norm:
//
//	bound = norm * (B + (sqrt(pi/2)/d) * resNorm * A)
//
// where B = Σ_b max_v mseLUT[b*256+v]  (MSE-stage upper component)
// and   A = Σ_b max_v signLUT[b*256+v] = ||S·y||_1  (the all-aligned sign pattern).
//
// For every corpus vector c, InnerProductPrepared(c, pq) <= ScoreUpperBound(c.Norm, c.ResNorm):
// the unit-space MSE term Σ_b mseLUT[b*256+MSE_b] <= B byte-wise, the sign term
// scale·Σ_b signLUT[b*256+Signs_b] <= scale·A since each sign byte's table entry is
// at most that byte's all-aligned maximum and scale = sqrt(pi/2)/d·resNorm >= 0,
// and norm >= 0 scales both sides equally.
//
// prunable is false when there is no MSE LUT for this bit width (MSE stage 3/5/6/7),
// in which case bound is meaningless and callers MUST NOT prune: scale·A alone would
// ignore the MSE-stage contribution and over-prune.
//
// A and B are query constants; they are computed once (O(num LUT bytes)) on the first
// call and memoized on the PreparedQuery, so per-candidate cost is a multiply-add.
func (pq PreparedQuery) ScoreUpperBound(norm, resNorm float32) (bound float32, prunable bool) {
	a, b, ok := pq.boundConstants()
	if !ok {
		return 0, false
	}
	d := float32(len(pq.rotY))
	scale := float32(math.Sqrt(math.Pi/2.0)) / d * resNorm
	return norm * (b + scale*a), true
}

// boundConstants returns the memoized A/B query constants and whether the prepared
// query supports pruning (has an MSE LUT). When the prepared query carries no cache
// pointer (e.g. a caller-allocated legacy buffer), the constants are recomputed each
// call without memoization, which is still correct.
func (pq PreparedQuery) boundConstants() (a, b float32, prunable bool) {
	if pq.bound == nil {
		a, b, prunable = pq.computeBoundConstants()
		return a, b, prunable
	}
	pq.bound.once.Do(func() {
		pq.bound.a, pq.bound.b, pq.bound.prunable = pq.computeBoundConstants()
	})
	return pq.bound.a, pq.bound.b, pq.bound.prunable
}

func (pq PreparedQuery) computeBoundConstants() (a, b float32, prunable bool) {
	a = sumPerTableMax(pq.signLUT, 256)
	if len(pq.mseLUT) != 0 {
		stride := 256
		if pq.mseBitWidth == 3 {
			stride = 64
		}
		return a, sumPerTableMax(pq.mseLUT, stride), true
	}
	if pq.mseBitWidth == 0 {
		// No MSE stage (b=1 pure QJL): the MSE upper component is exactly 0,
		// so norm*scale*A is a valid bound on its own and pruning is safe.
		return a, 0, true
	}
	// An MSE stage exists but has no LUT (stage widths 5/6/7):
	// its contribution is not bounded here, so callers must not prune.
	return a, 0, false
}

// sumPerTableMax returns Σ_t max_{v∈0..stride-1} lut[t*stride+v] over each
// fixed-stride sub-table (stride=256 per byte, or stride=64 per 6-bit pair for
// 3-bit MSE).
func sumPerTableMax(lut []float32, stride int) float32 {
	var total float32
	for base := 0; base+stride <= len(lut); base += stride {
		table := lut[base : base+stride]
		max := table[0]
		for _, v := range table[1:] {
			if v > max {
				max = v
			}
		}
		total += max
	}
	return total
}

func (q *IPQuantizer) innerProductPreparedTrusted(qx IPQuantized, pq PreparedQuery) float32 {
	var mseDot float32
	if q.mse != nil {
		mseDot = q.mse.innerProductPrepared(qx.MSE, 1, pq.rotY, pq.mseLUT, int(pq.mseBitWidth))
	}
	// QJL part using precomputed projections
	scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
	var sum float32
	for i, signByte := range qx.Signs {
		sum += pq.signLUT[i*256+int(signByte)]
	}
	return qx.Norm * (mseDot + scale*sum)
}

func (q *IPQuantizer) innerProductPreparedBatch1(dst []float32, qx IPQuantized, pq0 PreparedQuery, fastMSE bool) {
	if fastMSE {
		var score0 float32
		if q.mseStageBits() == 3 {
			score0 = mseDotPrepared3Bit(qx.MSE, q.dim, pq0.mseLUT)
		} else {
			for i, packedByte := range qx.MSE {
				score0 += pq0.mseLUT[i*256+int(packedByte)]
			}
		}
		scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
		for i, signByte := range qx.Signs {
			score0 += scale * pq0.signLUT[i*256+int(signByte)]
		}
		dst[0] = qx.Norm * score0
		return
	}
	dst[0] = q.innerProductPreparedTrusted(qx, pq0)
}

func (q *IPQuantizer) innerProductPreparedBatch2(dst []float32, qx IPQuantized, pq0, pq1 PreparedQuery, fastMSE bool) {
	if fastMSE {
		var score0, score1 float32
		if q.mseStageBits() == 3 {
			fullGroups := q.dim / 8
			for g := 0; g < fullGroups; g++ {
				off := g * 3
				w := uint32(qx.MSE[off]) | (uint32(qx.MSE[off+1]) << 8) | (uint32(qx.MSE[off+2]) << 16)
				b0 := g*256 + int(w&63)
				b1 := g*256 + 64 + int((w>>6)&63)
				b2 := g*256 + 128 + int((w>>12)&63)
				b3 := g*256 + 192 + int((w>>18)&63)
				score0 += pq0.mseLUT[b0] + pq0.mseLUT[b1] + pq0.mseLUT[b2] + pq0.mseLUT[b3]
				score1 += pq1.mseLUT[b0] + pq1.mseLUT[b1] + pq1.mseLUT[b2] + pq1.mseLUT[b3]
			}
			if rem := q.dim - fullGroups*8; rem > 0 {
				off := fullGroups * 3
				var w uint32
				for b := 0; off+b < len(qx.MSE); b++ {
					w |= uint32(qx.MSE[off+b]) << uint(b*8)
				}
				remPairs := (rem + 1) / 2
				pairBase := fullGroups * 4
				for p := 0; p < remPairs; p++ {
					idx := (pairBase+p)*64 + int((w>>uint(p*6))&63)
					score0 += pq0.mseLUT[idx]
					score1 += pq1.mseLUT[idx]
				}
			}
		} else {
			for i, packedByte := range qx.MSE {
				offset := i*256 + int(packedByte)
				score0 += pq0.mseLUT[offset]
				score1 += pq1.mseLUT[offset]
			}
		}
		scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
		for i, signByte := range qx.Signs {
			offset := i*256 + int(signByte)
			score0 += scale * pq0.signLUT[offset]
			score1 += scale * pq1.signLUT[offset]
		}
		dst[0], dst[1] = qx.Norm*score0, qx.Norm*score1
		return
	}
	dst[0] = q.innerProductPreparedTrusted(qx, pq0)
	dst[1] = q.innerProductPreparedTrusted(qx, pq1)
}

func (q *IPQuantizer) innerProductPreparedBatch3(dst []float32, qx IPQuantized, pq0, pq1, pq2 PreparedQuery, fastMSE bool) {
	if fastMSE {
		var score0, score1, score2 float32
		if q.mseStageBits() == 3 {
			fullGroups := q.dim / 8
			for g := 0; g < fullGroups; g++ {
				off := g * 3
				w := uint32(qx.MSE[off]) | (uint32(qx.MSE[off+1]) << 8) | (uint32(qx.MSE[off+2]) << 16)
				b0 := g*256 + int(w&63)
				b1 := g*256 + 64 + int((w>>6)&63)
				b2 := g*256 + 128 + int((w>>12)&63)
				b3 := g*256 + 192 + int((w>>18)&63)
				score0 += pq0.mseLUT[b0] + pq0.mseLUT[b1] + pq0.mseLUT[b2] + pq0.mseLUT[b3]
				score1 += pq1.mseLUT[b0] + pq1.mseLUT[b1] + pq1.mseLUT[b2] + pq1.mseLUT[b3]
				score2 += pq2.mseLUT[b0] + pq2.mseLUT[b1] + pq2.mseLUT[b2] + pq2.mseLUT[b3]
			}
			if rem := q.dim - fullGroups*8; rem > 0 {
				off := fullGroups * 3
				var w uint32
				for b := 0; off+b < len(qx.MSE); b++ {
					w |= uint32(qx.MSE[off+b]) << uint(b*8)
				}
				remPairs := (rem + 1) / 2
				pairBase := fullGroups * 4
				for p := 0; p < remPairs; p++ {
					idx := (pairBase+p)*64 + int((w>>uint(p*6))&63)
					score0 += pq0.mseLUT[idx]
					score1 += pq1.mseLUT[idx]
					score2 += pq2.mseLUT[idx]
				}
			}
		} else {
			for i, packedByte := range qx.MSE {
				offset := i*256 + int(packedByte)
				score0 += pq0.mseLUT[offset]
				score1 += pq1.mseLUT[offset]
				score2 += pq2.mseLUT[offset]
			}
		}
		scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
		for i, signByte := range qx.Signs {
			offset := i*256 + int(signByte)
			score0 += scale * pq0.signLUT[offset]
			score1 += scale * pq1.signLUT[offset]
			score2 += scale * pq2.signLUT[offset]
		}
		dst[0], dst[1], dst[2] = qx.Norm*score0, qx.Norm*score1, qx.Norm*score2
		return
	}
	dst[0] = q.innerProductPreparedTrusted(qx, pq0)
	dst[1] = q.innerProductPreparedTrusted(qx, pq1)
	dst[2] = q.innerProductPreparedTrusted(qx, pq2)
}

func (q *IPQuantizer) innerProductPreparedBatch4(dst []float32, qx IPQuantized, pq0, pq1, pq2, pq3 PreparedQuery, fastMSE bool) {
	if fastMSE {
		var score0, score1, score2, score3 float32
		if q.mseStageBits() == 3 {
			fullGroups := q.dim / 8
			for g := 0; g < fullGroups; g++ {
				off := g * 3
				w := uint32(qx.MSE[off]) | (uint32(qx.MSE[off+1]) << 8) | (uint32(qx.MSE[off+2]) << 16)
				b0 := g*256 + int(w&63)
				b1 := g*256 + 64 + int((w>>6)&63)
				b2 := g*256 + 128 + int((w>>12)&63)
				b3 := g*256 + 192 + int((w>>18)&63)
				score0 += pq0.mseLUT[b0] + pq0.mseLUT[b1] + pq0.mseLUT[b2] + pq0.mseLUT[b3]
				score1 += pq1.mseLUT[b0] + pq1.mseLUT[b1] + pq1.mseLUT[b2] + pq1.mseLUT[b3]
				score2 += pq2.mseLUT[b0] + pq2.mseLUT[b1] + pq2.mseLUT[b2] + pq2.mseLUT[b3]
				score3 += pq3.mseLUT[b0] + pq3.mseLUT[b1] + pq3.mseLUT[b2] + pq3.mseLUT[b3]
			}
			if rem := q.dim - fullGroups*8; rem > 0 {
				off := fullGroups * 3
				var w uint32
				for b := 0; off+b < len(qx.MSE); b++ {
					w |= uint32(qx.MSE[off+b]) << uint(b*8)
				}
				remPairs := (rem + 1) / 2
				pairBase := fullGroups * 4
				for p := 0; p < remPairs; p++ {
					idx := (pairBase+p)*64 + int((w>>uint(p*6))&63)
					score0 += pq0.mseLUT[idx]
					score1 += pq1.mseLUT[idx]
					score2 += pq2.mseLUT[idx]
					score3 += pq3.mseLUT[idx]
				}
			}
		} else {
			for i, packedByte := range qx.MSE {
				offset := i*256 + int(packedByte)
				score0 += pq0.mseLUT[offset]
				score1 += pq1.mseLUT[offset]
				score2 += pq2.mseLUT[offset]
				score3 += pq3.mseLUT[offset]
			}
		}
		scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
		for i, signByte := range qx.Signs {
			offset := i*256 + int(signByte)
			score0 += scale * pq0.signLUT[offset]
			score1 += scale * pq1.signLUT[offset]
			score2 += scale * pq2.signLUT[offset]
			score3 += scale * pq3.signLUT[offset]
		}
		dst[0], dst[1], dst[2], dst[3] = qx.Norm*score0, qx.Norm*score1, qx.Norm*score2, qx.Norm*score3
		return
	}
	dst[0] = q.innerProductPreparedTrusted(qx, pq0)
	dst[1] = q.innerProductPreparedTrusted(qx, pq1)
	dst[2] = q.innerProductPreparedTrusted(qx, pq2)
	dst[3] = q.innerProductPreparedTrusted(qx, pq3)
}

func (q *IPQuantizer) innerProductPreparedBatchN(dst []float32, qx IPQuantized, pqs []PreparedQuery, fastMSE bool) {
	if fastMSE {
		if q.mseStageBits() == 3 {
			fullGroups := q.dim / 8
			for g := 0; g < fullGroups; g++ {
				off := g * 3
				w := uint32(qx.MSE[off]) | (uint32(qx.MSE[off+1]) << 8) | (uint32(qx.MSE[off+2]) << 16)
				b0 := g*256 + int(w&63)
				b1 := g*256 + 64 + int((w>>6)&63)
				b2 := g*256 + 128 + int((w>>12)&63)
				b3 := g*256 + 192 + int((w>>18)&63)
				for j := range pqs {
					lut := pqs[j].mseLUT
					dst[j] += lut[b0] + lut[b1] + lut[b2] + lut[b3]
				}
			}
			if rem := q.dim - fullGroups*8; rem > 0 {
				off := fullGroups * 3
				var w uint32
				for b := 0; off+b < len(qx.MSE); b++ {
					w |= uint32(qx.MSE[off+b]) << uint(b*8)
				}
				remPairs := (rem + 1) / 2
				pairBase := fullGroups * 4
				for p := 0; p < remPairs; p++ {
					idx := (pairBase+p)*64 + int((w>>uint(p*6))&63)
					for j := range pqs {
						dst[j] += pqs[j].mseLUT[idx]
					}
				}
			}
		} else {
			for i, packedByte := range qx.MSE {
				offset := i*256 + int(packedByte)
				for j := range pqs {
					dst[j] += pqs[j].mseLUT[offset]
				}
			}
		}
		scale := float32(math.Sqrt(math.Pi/2.0)) / float32(q.dim) * qx.ResNorm
		for i, signByte := range qx.Signs {
			offset := i*256 + int(signByte)
			for j := range pqs {
				dst[j] += scale * pqs[j].signLUT[offset]
			}
		}
		for j := range dst {
			dst[j] *= qx.Norm
		}
		return
	}
	for j := range pqs {
		dst[j] = q.innerProductPreparedTrusted(qx, pqs[j])
	}
}
