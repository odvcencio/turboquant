package turboquant

import (
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"sync"
)

// splitOutlierSeedMix decorrelates the outlier-side sub-quantizer's
// randomness from the regular side's. Never change this constant: split
// quantizers are reconstructed from (dim, spec, seed) alone.
const splitOutlierSeedMix = 0x517cc1b727220a95

// SplitSpec partitions vector channels into an outlier set quantized at
// OutlierBits and a regular remainder quantized at RegularBits. Two
// independent TurboQuant instances cover the two sets, which realizes the
// paper's section 4.3 mixed-precision scheme and its fractional effective
// bit widths (for example 32 channels at 4 bits plus 96 channels at 2 bits
// over dimension 128 is the 2.5-bit KV configuration).
//
// An empty outlier set selects a single uniform instance at RegularBits;
// OutlierBits must then be 0.
type SplitSpec struct {
	Outliers    []int // sorted, unique channel indices
	OutlierBits int
	RegularBits int
}

// EffectiveBits returns the average code bits per channel for dimension dim.
// Norm and sign side-band storage is not included; it is the same per-vector
// overhead the uniform quantizers carry.
func (s SplitSpec) EffectiveBits(dim int) float64 {
	n := len(s.Outliers)
	return (float64(n)*float64(s.OutlierBits) + float64(dim-n)*float64(s.RegularBits)) / float64(dim)
}

// validateSplitSpec checks the channel partition. Bit-width validation stays
// with the caller because the IP and MSE ranges differ.
func validateSplitSpec(dim int, spec SplitSpec) error {
	n := len(spec.Outliers)
	if n == 0 {
		if spec.OutlierBits != 0 {
			return fmt.Errorf("turboquant: split spec has no outlier channels; OutlierBits must be 0, got %d", spec.OutlierBits)
		}
		return nil
	}
	if n < 2 || dim-n < 2 {
		return fmt.Errorf("turboquant: split spec needs at least 2 outlier and 2 regular channels, got %d outlier / %d regular", n, dim-n)
	}
	prev := -1
	for _, ch := range spec.Outliers {
		if ch < 0 || ch >= dim {
			return fmt.Errorf("turboquant: split outlier channel %d out of range [0,%d)", ch, dim)
		}
		if ch <= prev {
			return fmt.Errorf("turboquant: split outlier channels must be sorted and unique")
		}
		prev = ch
	}
	return nil
}

func cloneSplitSpec(spec SplitSpec) SplitSpec {
	return SplitSpec{
		Outliers:    append([]int(nil), spec.Outliers...),
		OutlierBits: spec.OutlierBits,
		RegularBits: spec.RegularBits,
	}
}

func splitComplement(dim int, outliers []int) []int {
	member := make([]bool, dim)
	for _, ch := range outliers {
		member[ch] = true
	}
	out := make([]int, 0, dim-len(outliers))
	for ch := range dim {
		if !member[ch] {
			out = append(out, ch)
		}
	}
	return out
}

func gatherInto(dst, src []float32, idx []int) {
	for i, ch := range idx {
		dst[i] = src[ch]
	}
}

func scatterInto(dst, src []float32, idx []int) {
	for i, ch := range idx {
		dst[ch] = src[i]
	}
}

// SelectOutlierChannels ranks channels by mean absolute magnitude over the
// calibration samples and returns the count highest-magnitude channel
// indices in ascending order. This is the light-touch outlier detection the
// paper's KV experiments rely on; the quantizers themselves stay
// data-oblivious.
func SelectOutlierChannels(samples [][]float32, count int) []int {
	if len(samples) == 0 || count <= 0 {
		return nil
	}
	dim := len(samples[0])
	if count > dim {
		count = dim
	}
	scores := make([]float64, dim)
	for _, s := range samples {
		if len(s) != dim {
			panic(fmt.Sprintf("turboquant.SelectOutlierChannels: sample length %d, want %d", len(s), dim))
		}
		for i, v := range s {
			if v < 0 {
				v = -v
			}
			scores[i] += float64(v)
		}
	}
	order := make([]int, dim)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		return scores[order[a]] > scores[order[b]]
	})
	selected := append([]int(nil), order[:count]...)
	sort.Ints(selected)
	return selected
}

type splitScratch struct {
	out []float32
	reg []float32
}

// SplitIPQuantizer runs two independent IPQuantizer instances over disjoint
// channel subsets. The composed inner-product estimator is the sum of the
// two sub-estimates, so it stays unbiased, and the effective code rate is
// SplitSpec.EffectiveBits.
type SplitIPQuantizer struct {
	dim    int
	seed   int64
	spec   SplitSpec
	outIdx []int
	regIdx []int
	out    *IPQuantizer // nil when the spec has no outlier channels
	reg    *IPQuantizer
	pool   sync.Pool
}

// SplitIPQuantized holds the two sub-quantizations. Out is the zero value
// when the spec has no outlier channels.
type SplitIPQuantized struct {
	Out IPQuantized
	Reg IPQuantized
}

// SplitPreparedQuery holds per-side prepared query state.
type SplitPreparedQuery struct {
	Out PreparedQuery
	Reg PreparedQuery
}

// NewSplitIP creates a split inner-product quantizer with a random seed.
func NewSplitIP(dim int, spec SplitSpec) *SplitIPQuantizer {
	var seedBytes [8]byte
	_, _ = rand.Read(seedBytes[:])
	return NewSplitIPWithSeed(dim, spec, int64(binary.LittleEndian.Uint64(seedBytes[:])))
}

// NewSplitIPWithSeed creates a deterministic split inner-product quantizer.
// Two quantizers with identical (dim, spec, seed) produce identical output.
func NewSplitIPWithSeed(dim int, spec SplitSpec, seed int64) *SplitIPQuantizer {
	panicOnInvalid("turboquant.NewSplitIP", validateDim(dim))
	panicOnInvalid("turboquant.NewSplitIP", validateSplitSpec(dim, spec))
	panicOnInvalid("turboquant.NewSplitIP", validateIPBitWidth(spec.RegularBits))
	stored := cloneSplitSpec(spec)
	q := &SplitIPQuantizer{
		dim:    dim,
		seed:   seed,
		spec:   stored,
		outIdx: stored.Outliers,
		regIdx: splitComplement(dim, stored.Outliers),
	}
	if len(q.outIdx) > 0 {
		panicOnInvalid("turboquant.NewSplitIP", validateIPBitWidth(spec.OutlierBits))
		q.out = NewIPHadamardWithSeed(len(q.outIdx), spec.OutlierBits, seed^splitOutlierSeedMix)
	}
	q.reg = NewIPHadamardWithSeed(len(q.regIdx), spec.RegularBits, seed)
	outLen, regLen := len(q.outIdx), len(q.regIdx)
	q.pool.New = func() any {
		return &splitScratch{out: make([]float32, outLen), reg: make([]float32, regLen)}
	}
	return q
}

// Dim returns the full vector dimension.
func (q *SplitIPQuantizer) Dim() int { return q.dim }

// Seed returns the seed used to construct this quantizer.
func (q *SplitIPQuantizer) Seed() int64 { return q.seed }

// Spec returns a copy of the channel split specification.
func (q *SplitIPQuantizer) Spec() SplitSpec { return cloneSplitSpec(q.spec) }

// EffectiveBits returns the average code bits per channel.
func (q *SplitIPQuantizer) EffectiveBits() float64 { return q.spec.EffectiveBits(q.dim) }

// OutlierQuantizer returns the outlier-side sub-quantizer, or nil when the
// spec has no outlier channels.
func (q *SplitIPQuantizer) OutlierQuantizer() *IPQuantizer { return q.out }

// RegularQuantizer returns the regular-side sub-quantizer.
func (q *SplitIPQuantizer) RegularQuantizer() *IPQuantizer { return q.reg }

// AllocQuantized allocates storage shaped for this quantizer.
func (q *SplitIPQuantizer) AllocQuantized() SplitIPQuantized {
	var qx SplitIPQuantized
	if q.out != nil {
		qx.Out = AllocIPQuantized(len(q.outIdx), q.spec.OutlierBits)
	}
	qx.Reg = AllocIPQuantized(len(q.regIdx), q.spec.RegularBits)
	return qx
}

// Quantize compresses vec with both sub-quantizers.
func (q *SplitIPQuantizer) Quantize(vec []float32) SplitIPQuantized {
	qx := q.AllocQuantized()
	q.QuantizeTo(&qx, vec)
	return qx
}

// QuantizeTo compresses vec into caller-owned storage.
func (q *SplitIPQuantizer) QuantizeTo(dst *SplitIPQuantized, vec []float32) {
	if dst == nil {
		panic("(*SplitIPQuantizer).QuantizeTo: turboquant: nil destination")
	}
	panicOnInvalid("(*SplitIPQuantizer).QuantizeTo", ValidateVector(q.dim, vec))
	buf := q.pool.Get().(*splitScratch)
	defer q.pool.Put(buf)
	if q.out != nil {
		gatherInto(buf.out, vec, q.outIdx)
		q.out.QuantizeTo(&dst.Out, buf.out)
	}
	gatherInto(buf.reg, vec, q.regIdx)
	q.reg.QuantizeTo(&dst.Reg, buf.reg)
}

// InnerProduct estimates <x, y> as the sum of the two unbiased sub-estimates.
func (q *SplitIPQuantizer) InnerProduct(qx SplitIPQuantized, y []float32) float32 {
	panicOnInvalid("(*SplitIPQuantizer).InnerProduct", ValidateVector(q.dim, y))
	buf := q.pool.Get().(*splitScratch)
	defer q.pool.Put(buf)
	gatherInto(buf.reg, y, q.regIdx)
	est := q.reg.InnerProduct(qx.Reg, buf.reg)
	if q.out != nil {
		gatherInto(buf.out, y, q.outIdx)
		est += q.out.InnerProduct(qx.Out, buf.out)
	}
	return est
}

// PrepareQuery precomputes per-side query state for repeated lookups.
func (q *SplitIPQuantizer) PrepareQuery(y []float32) SplitPreparedQuery {
	panicOnInvalid("(*SplitIPQuantizer).PrepareQuery", ValidateVector(q.dim, y))
	buf := q.pool.Get().(*splitScratch)
	defer q.pool.Put(buf)
	var spq SplitPreparedQuery
	if q.out != nil {
		gatherInto(buf.out, y, q.outIdx)
		spq.Out = q.out.PrepareQuery(buf.out)
	}
	gatherInto(buf.reg, y, q.regIdx)
	spq.Reg = q.reg.PrepareQuery(buf.reg)
	return spq
}

// validatePreparedQuery checks that spq's per-side prepared queries match this
// quantizer's sub-quantizer dimensions.
func (q *SplitIPQuantizer) validatePreparedQuery(spq SplitPreparedQuery) error {
	if err := ValidatePreparedQuery(len(q.regIdx), spq.Reg); err != nil {
		return fmt.Errorf("turboquant: split regular prepared query: %w", err)
	}
	if q.out != nil {
		if err := ValidatePreparedQuery(len(q.outIdx), spq.Out); err != nil {
			return fmt.Errorf("turboquant: split outlier prepared query: %w", err)
		}
	}
	return nil
}

// InnerProductPrepared estimates <x, y> using per-side prepared query state.
func (q *SplitIPQuantizer) InnerProductPrepared(qx SplitIPQuantized, spq SplitPreparedQuery) float32 {
	est := q.reg.InnerProductPrepared(qx.Reg, spq.Reg)
	if q.out != nil {
		est += q.out.InnerProductPrepared(qx.Out, spq.Out)
	}
	return est
}

// Dequantize reconstructs an approximate vector at the original input scale
// by scattering the per-side reconstructions back to their channels.
func (q *SplitIPQuantizer) Dequantize(qx SplitIPQuantized) []float32 {
	recon := make([]float32, q.dim)
	scatterInto(recon, q.reg.Dequantize(qx.Reg), q.regIdx)
	if q.out != nil {
		scatterInto(recon, q.out.Dequantize(qx.Out), q.outIdx)
	}
	return recon
}

// SplitQuantizer runs two independent MSE-optimal Quantizer instances over
// disjoint channel subsets (the value-side counterpart of SplitIPQuantizer).
type SplitQuantizer struct {
	dim    int
	seed   int64
	spec   SplitSpec
	outIdx []int
	regIdx []int
	out    *Quantizer // nil when the spec has no outlier channels
	reg    *Quantizer
	pool   sync.Pool
}

// SplitQuantized holds the packed codes and per-side norms.
type SplitQuantized struct {
	Out     []byte
	OutNorm float32
	Reg     []byte
	RegNorm float32
}

// NewSplitMSE creates a split MSE quantizer with a random seed.
func NewSplitMSE(dim int, spec SplitSpec) *SplitQuantizer {
	var seedBytes [8]byte
	_, _ = rand.Read(seedBytes[:])
	return NewSplitMSEWithSeed(dim, spec, int64(binary.LittleEndian.Uint64(seedBytes[:])))
}

// NewSplitMSEWithSeed creates a deterministic split MSE quantizer.
func NewSplitMSEWithSeed(dim int, spec SplitSpec, seed int64) *SplitQuantizer {
	panicOnInvalid("turboquant.NewSplitMSE", validateDim(dim))
	panicOnInvalid("turboquant.NewSplitMSE", validateSplitSpec(dim, spec))
	panicOnInvalid("turboquant.NewSplitMSE", validateBitWidth(spec.RegularBits))
	stored := cloneSplitSpec(spec)
	q := &SplitQuantizer{
		dim:    dim,
		seed:   seed,
		spec:   stored,
		outIdx: stored.Outliers,
		regIdx: splitComplement(dim, stored.Outliers),
	}
	if len(q.outIdx) > 0 {
		panicOnInvalid("turboquant.NewSplitMSE", validateBitWidth(spec.OutlierBits))
		q.out = NewHadamardWithSeed(len(q.outIdx), spec.OutlierBits, seed^splitOutlierSeedMix)
	}
	q.reg = NewHadamardWithSeed(len(q.regIdx), spec.RegularBits, seed)
	outLen, regLen := len(q.outIdx), len(q.regIdx)
	q.pool.New = func() any {
		return &splitScratch{out: make([]float32, outLen), reg: make([]float32, regLen)}
	}
	return q
}

// Dim returns the full vector dimension.
func (q *SplitQuantizer) Dim() int { return q.dim }

// Seed returns the seed used to construct this quantizer.
func (q *SplitQuantizer) Seed() int64 { return q.seed }

// Spec returns a copy of the channel split specification.
func (q *SplitQuantizer) Spec() SplitSpec { return cloneSplitSpec(q.spec) }

// EffectiveBits returns the average code bits per channel.
func (q *SplitQuantizer) EffectiveBits() float64 { return q.spec.EffectiveBits(q.dim) }

// OutlierQuantizer returns the outlier-side sub-quantizer, or nil when the
// spec has no outlier channels.
func (q *SplitQuantizer) OutlierQuantizer() *Quantizer { return q.out }

// RegularQuantizer returns the regular-side sub-quantizer.
func (q *SplitQuantizer) RegularQuantizer() *Quantizer { return q.reg }

// AllocQuantized allocates storage shaped for this quantizer.
func (q *SplitQuantizer) AllocQuantized() SplitQuantized {
	var qx SplitQuantized
	if q.out != nil {
		qx.Out = make([]byte, PackedSize(len(q.outIdx), q.spec.OutlierBits))
	}
	qx.Reg = make([]byte, PackedSize(len(q.regIdx), q.spec.RegularBits))
	return qx
}

// Quantize compresses vec with both sub-quantizers.
func (q *SplitQuantizer) Quantize(vec []float32) SplitQuantized {
	qx := q.AllocQuantized()
	q.QuantizeTo(&qx, vec)
	return qx
}

// QuantizeTo compresses vec into caller-owned storage.
func (q *SplitQuantizer) QuantizeTo(dst *SplitQuantized, vec []float32) {
	if dst == nil {
		panic("(*SplitQuantizer).QuantizeTo: turboquant: nil destination")
	}
	panicOnInvalid("(*SplitQuantizer).QuantizeTo", ValidateVector(q.dim, vec))
	buf := q.pool.Get().(*splitScratch)
	defer q.pool.Put(buf)
	if q.out != nil {
		gatherInto(buf.out, vec, q.outIdx)
		dst.OutNorm = q.out.QuantizeTo(dst.Out, buf.out)
	}
	gatherInto(buf.reg, vec, q.regIdx)
	dst.RegNorm = q.reg.QuantizeTo(dst.Reg, buf.reg)
}

// Dequantize reconstructs an approximate vector at the original input scale.
func (q *SplitQuantizer) Dequantize(qx SplitQuantized) []float32 {
	recon := make([]float32, q.dim)
	q.DequantizeTo(recon, qx)
	return recon
}

// DequantizeTo reconstructs into caller-owned storage of length Dim().
func (q *SplitQuantizer) DequantizeTo(dst []float32, qx SplitQuantized) {
	if len(dst) != q.dim {
		panic(fmt.Sprintf("(*SplitQuantizer).DequantizeTo: turboquant: expected destination length %d, got %d", q.dim, len(dst)))
	}
	buf := q.pool.Get().(*splitScratch)
	defer q.pool.Put(buf)
	q.reg.DequantizeTo(buf.reg, qx.Reg)
	for i, ch := range q.regIdx {
		dst[ch] = qx.RegNorm * buf.reg[i]
	}
	if q.out != nil {
		q.out.DequantizeTo(buf.out, qx.Out)
		for i, ch := range q.outIdx {
			dst[ch] = qx.OutNorm * buf.out[i]
		}
	}
}

const (
	matryoshkaBandSeedStride uint64 = 0x9e3779b97f4a7c15
	matryoshkaQuantMagic            = "TQMK"
	matryoshkaQuantVersion   byte   = 1
	matryoshkaWireMagic             = "MW"
	matryoshkaWireVersion    byte   = 1
)

// MatryoshkaBandSeed returns the deterministic RNG seed derived for band m.
// Band 0 uses seed unchanged.
func MatryoshkaBandSeed(seed int64, band int) int64 {
	return seed ^ int64(uint64(band)*matryoshkaBandSeedStride)
}

// MatryoshkaSpec partitions a vector into M contiguous prefix-nested bands
// (for example BandDims: []int{64, 64, 128, 128} for cumulative Matryoshka
// prefixes [64, 128, 256, 384]). Each band runs an independent block-local
// Walsh-Hadamard (FWHT) MSE rotation + structured O(d_m log d_m) SRHT QJL
// quantizer with its own Norm and ResNorm, preserving unbiasedness at every
// Matryoshka prefix and enabling asymmetric bit allocation (e.g. [4, 4, 2, 2]).
type MatryoshkaSpec struct {
	BandDims    []int // per-band dimensions [d_0, d_1, ..., d_{M-1}], each >= 2
	BandBits    []int // per-band IP bit widths (len M, len 1, or empty when UniformBits > 0)
	UniformBits int   // fallback uniform IP bit width when BandBits is empty
	Rounds      int   // Hadamard/SRHT rounds per band (0 -> DefaultHadamardRounds)
}

// MatryoshkaSpecFromPrefixes constructs a MatryoshkaSpec from strictly
// increasing cumulative prefix dimensions (e.g. [64, 128, 256, 384]) and
// per-band (or single uniform) bit widths (e.g. [4, 4, 2, 2]).
func MatryoshkaSpecFromPrefixes(prefixes []int, bandBits []int) MatryoshkaSpec {
	if len(prefixes) == 0 {
		panic("turboquant.MatryoshkaSpecFromPrefixes: prefixes must be non-empty")
	}
	dims := make([]int, len(prefixes))
	prev := 0
	for i, p := range prefixes {
		if p <= prev {
			panic(fmt.Sprintf("turboquant.MatryoshkaSpecFromPrefixes: prefixes must be strictly increasing, got %v", prefixes))
		}
		dims[i] = p - prev
		prev = p
	}
	return MatryoshkaSpec{
		BandDims: dims,
		BandBits: append([]int(nil), bandBits...),
	}
}

// NumBands returns the number of nested bands M.
func (s MatryoshkaSpec) NumBands() int { return len(s.BandDims) }

// Dim returns the full vector dimension across all bands.
func (s MatryoshkaSpec) Dim() int {
	total := 0
	for _, d := range s.BandDims {
		total += d
	}
	return total
}

// PrefixDims returns the cumulative prefix dimensions [D_0, D_1, ..., D_{M-1}].
func (s MatryoshkaSpec) PrefixDims() []int {
	out := make([]int, len(s.BandDims))
	sum := 0
	for i, d := range s.BandDims {
		sum += d
		out[i] = sum
	}
	return out
}

// PrefixBandCount maps a cumulative prefix dimension (such as 64, 128, 256, 384)
// to the number of bands covering it.
func (s MatryoshkaSpec) PrefixBandCount(prefixDim int) (int, bool) {
	sum := 0
	for i, d := range s.BandDims {
		sum += d
		if sum == prefixDim {
			return i + 1, true
		}
	}
	return 0, false
}

// ResolvedBits returns the length-M slice of per-band IP bit widths.
func (s MatryoshkaSpec) ResolvedBits() ([]int, error) {
	m := len(s.BandDims)
	if m == 0 {
		return nil, fmt.Errorf("turboquant: MatryoshkaSpec requires at least one band")
	}
	bits := make([]int, m)
	switch {
	case len(s.BandBits) == m:
		copy(bits, s.BandBits)
	case len(s.BandBits) == 1:
		for i := range bits {
			bits[i] = s.BandBits[0]
		}
	case len(s.BandBits) == 0 && s.UniformBits > 0:
		for i := range bits {
			bits[i] = s.UniformBits
		}
	default:
		return nil, fmt.Errorf("turboquant: MatryoshkaSpec BandBits length %d must match BandDims length %d (or be 1)", len(s.BandBits), m)
	}
	for i, bw := range bits {
		if err := validateIPBitWidth(bw); err != nil {
			return nil, fmt.Errorf("band %d: %w", i, err)
		}
	}
	return bits, nil
}

// EffectiveBits returns the dimension-weighted average IP bit width across bands.
func (s MatryoshkaSpec) EffectiveBits() float64 {
	bits, err := s.ResolvedBits()
	if err != nil {
		return 0
	}
	totalDim := 0
	weighted := 0
	for i, d := range s.BandDims {
		totalDim += d
		weighted += d * bits[i]
	}
	if totalDim == 0 {
		return 0
	}
	return float64(weighted) / float64(totalDim)
}

func validateMatryoshkaSpec(spec MatryoshkaSpec) ([]int, int, error) {
	if len(spec.BandDims) == 0 {
		return nil, 0, fmt.Errorf("turboquant: MatryoshkaSpec requires at least one band")
	}
	for i, d := range spec.BandDims {
		if err := validateDim(d); err != nil {
			return nil, 0, fmt.Errorf("turboquant: Matryoshka band %d: %w", i, err)
		}
	}
	bits, err := spec.ResolvedBits()
	if err != nil {
		return nil, 0, err
	}
	rounds := spec.Rounds
	if rounds == 0 {
		rounds = DefaultHadamardRounds
	}
	if err := validateRounds(rounds); err != nil {
		return nil, 0, err
	}
	return bits, rounds, nil
}

// MatryoshkaIPQuantized holds per-band quantized codes and norms.
type MatryoshkaIPQuantized struct {
	Bands []IPQuantized
}

// MatryoshkaPreparedQuery holds per-band exact float32 and FastScan LUTs.
type MatryoshkaPreparedQuery struct {
	Bands         []PreparedQuery
	BandFast      []FastScanQuery
	PreparedBands int
}

// ScoreUpperBound returns a provable upper bound on InnerProductPreparedPrefix
// across the query's PreparedBands.
func (mpq MatryoshkaPreparedQuery) ScoreUpperBound(qx MatryoshkaIPQuantized) (float32, bool) {
	if mpq.PreparedBands <= 0 || len(qx.Bands) < mpq.PreparedBands || len(mpq.Bands) < mpq.PreparedBands {
		return 0, false
	}
	var total float32
	for m := 0; m < mpq.PreparedBands; m++ {
		b, ok := mpq.Bands[m].ScoreUpperBound(qx.Bands[m].Norm, qx.Bands[m].ResNorm)
		if !ok {
			return 0, false
		}
		total += b
	}
	return total, true
}

// MatryoshkaIPQuantizer generalizes SplitIPQuantizer to M contiguous
// prefix-nested Matryoshka bands, each backed by block-local FWHT MSE +
// structured SRHT QJL. Safe for concurrent use after construction.
type MatryoshkaIPQuantizer struct {
	dim         int
	seed        int64
	rounds      int
	bandDims    []int
	bandOffsets []int
	prefixDims  []int
	bandBits    []int
	bands       []*IPQuantizer
	mseSizes    []int
	signSizes   []int
	payloadSize int
}

// NewMatryoshkaIP creates a prefix-nested Matryoshka IP quantizer with a random seed.
func NewMatryoshkaIP(spec MatryoshkaSpec) *MatryoshkaIPQuantizer {
	var seedBytes [8]byte
	_, _ = rand.Read(seedBytes[:])
	return NewMatryoshkaIPWithSeed(spec, int64(binary.LittleEndian.Uint64(seedBytes[:])))
}

// NewMatryoshkaIPWithSeed creates a deterministic prefix-nested Matryoshka IP quantizer.
func NewMatryoshkaIPWithSeed(spec MatryoshkaSpec, seed int64) *MatryoshkaIPQuantizer {
	bits, rounds, err := validateMatryoshkaSpec(spec)
	panicOnInvalid("turboquant.NewMatryoshkaIP", err)

	m := len(spec.BandDims)
	bandDims := append([]int(nil), spec.BandDims...)
	bandOffsets := make([]int, m)
	prefixDims := make([]int, m)
	bands := make([]*IPQuantizer, m)
	mseSizes := make([]int, m)
	signSizes := make([]int, m)

	offset := 0
	payloadSize := 0
	for i, d := range bandDims {
		bandOffsets[i] = offset
		offset += d
		prefixDims[i] = offset
		bands[i] = NewIPSRHTRoundsWithSeed(d, bits[i], rounds, MatryoshkaBandSeed(seed, i))
		mseBytes, signBytes := IPQuantizedSizes(d, bits[i])
		mseSizes[i] = mseBytes
		signSizes[i] = signBytes
		payloadSize += mseBytes + signBytes
	}

	return &MatryoshkaIPQuantizer{
		dim:         offset,
		seed:        seed,
		rounds:      rounds,
		bandDims:    bandDims,
		bandOffsets: bandOffsets,
		prefixDims:  prefixDims,
		bandBits:    bits,
		bands:       bands,
		mseSizes:    mseSizes,
		signSizes:   signSizes,
		payloadSize: payloadSize,
	}
}

// Dim returns the full vector dimension across all bands.
func (q *MatryoshkaIPQuantizer) Dim() int { return q.dim }

// NumBands returns the number of nested Matryoshka bands.
func (q *MatryoshkaIPQuantizer) NumBands() int { return len(q.bands) }

// Seed returns the root seed used to construct this quantizer.
func (q *MatryoshkaIPQuantizer) Seed() int64 { return q.seed }

// Rounds returns the Hadamard/SRHT round count per band.
func (q *MatryoshkaIPQuantizer) Rounds() int { return q.rounds }

// BandDims returns a copy of the per-band dimensions.
func (q *MatryoshkaIPQuantizer) BandDims() []int { return append([]int(nil), q.bandDims...) }

// PrefixDims returns a copy of the cumulative Matryoshka prefix dimensions.
func (q *MatryoshkaIPQuantizer) PrefixDims() []int { return append([]int(nil), q.prefixDims...) }

// BandBits returns a copy of the per-band IP bit widths.
func (q *MatryoshkaIPQuantizer) BandBits() []int { return append([]int(nil), q.bandBits...) }

// Spec returns a copy of the MatryoshkaSpec describing this quantizer.
func (q *MatryoshkaIPQuantizer) Spec() MatryoshkaSpec {
	return MatryoshkaSpec{
		BandDims: append([]int(nil), q.bandDims...),
		BandBits: append([]int(nil), q.bandBits...),
		Rounds:   q.rounds,
	}
}

// EffectiveBits returns the dimension-weighted average IP bit width.
func (q *MatryoshkaIPQuantizer) EffectiveBits() float64 {
	weighted := 0
	for i, d := range q.bandDims {
		weighted += d * q.bandBits[i]
	}
	return float64(weighted) / float64(q.dim)
}

// BandQuantizer returns the sub-quantizer for band m.
func (q *MatryoshkaIPQuantizer) BandQuantizer(band int) *IPQuantizer {
	return q.bands[band]
}

// PrefixBandCount maps a cumulative prefix dimension (e.g. 64, 128, 256, 384)
// to the number of bands covering it.
func (q *MatryoshkaIPQuantizer) PrefixBandCount(prefixDim int) (int, bool) {
	for i, pd := range q.prefixDims {
		if pd == prefixDim {
			return i + 1, true
		}
	}
	return 0, false
}

// AllocQuantized allocates a single contiguous backing buffer partitioned
// across all M bands.
func (q *MatryoshkaIPQuantizer) AllocQuantized() MatryoshkaIPQuantized {
	storage := make([]byte, q.payloadSize)
	bands := make([]IPQuantized, len(q.bands))
	off := 0
	for i := range bands {
		mseLen := q.mseSizes[i]
		signLen := q.signSizes[i]
		bands[i] = IPQuantized{
			MSE:   storage[off : off+mseLen],
			Signs: storage[off+mseLen : off+mseLen+signLen],
			Norm:  1,
		}
		off += mseLen + signLen
	}
	return MatryoshkaIPQuantized{Bands: bands}
}

// Quantize compresses vec across all M Matryoshka bands.
func (q *MatryoshkaIPQuantizer) Quantize(vec []float32) MatryoshkaIPQuantized {
	qx := q.AllocQuantized()
	q.QuantizeTo(&qx, vec)
	return qx
}

// QuantizeTo compresses vec into caller-owned storage with zero heap allocations.
func (q *MatryoshkaIPQuantizer) QuantizeTo(dst *MatryoshkaIPQuantized, vec []float32) {
	if dst == nil {
		panic("(*MatryoshkaIPQuantizer).QuantizeTo: turboquant: nil destination")
	}
	panicOnInvalid("(*MatryoshkaIPQuantizer).QuantizeTo", ValidateVector(q.dim, vec))
	if len(dst.Bands) != len(q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).QuantizeTo: expected %d bands, got %d", len(q.bands), len(dst.Bands)))
	}
	for i, bq := range q.bands {
		start := q.bandOffsets[i]
		end := start + q.bandDims[i]
		bq.QuantizeTo(&dst.Bands[i], vec[start:end])
	}
}

// Dequantize reconstructs an approximate full-dimension vector.
func (q *MatryoshkaIPQuantizer) Dequantize(qx MatryoshkaIPQuantized) []float32 {
	return q.DequantizePrefix(qx, len(q.bands))
}

// DequantizePrefix reconstructs the cumulative prefix covering the first
// numBands bands (1 <= numBands <= NumBands()).
func (q *MatryoshkaIPQuantizer) DequantizePrefix(qx MatryoshkaIPQuantized, numBands int) []float32 {
	if numBands < 1 || numBands > len(q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).DequantizePrefix: invalid numBands %d", numBands))
	}
	if len(qx.Bands) < numBands {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).DequantizePrefix: quantized vector has %d bands, need %d", len(qx.Bands), numBands))
	}
	out := make([]float32, q.prefixDims[numBands-1])
	for i := 0; i < numBands; i++ {
		sub := q.bands[i].Dequantize(qx.Bands[i])
		copy(out[q.bandOffsets[i]:q.bandOffsets[i]+q.bandDims[i]], sub)
	}
	return out
}

// InnerProduct estimates <x, y> across all M bands (or across a matching
// Matryoshka prefix if len(y) equals one of PrefixDims()).
func (q *MatryoshkaIPQuantizer) InnerProduct(qx MatryoshkaIPQuantized, y []float32) float32 {
	numBands, ok := q.PrefixBandCount(len(y))
	if !ok {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProduct: query length %d does not match any prefix dim %v", len(y), q.prefixDims))
	}
	return q.InnerProductPrefix(qx, y, numBands)
}

// InnerProductPrefix estimates the inner product over the first numBands bands.
func (q *MatryoshkaIPQuantizer) InnerProductPrefix(qx MatryoshkaIPQuantized, yPrefix []float32, numBands int) float32 {
	if numBands < 1 || numBands > len(q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProductPrefix: invalid numBands %d", numBands))
	}
	wantDim := q.prefixDims[numBands-1]
	if len(yPrefix) < wantDim {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProductPrefix: query length %d < prefix dim %d", len(yPrefix), wantDim))
	}
	panicOnInvalid("(*MatryoshkaIPQuantizer).InnerProductPrefix", ValidateVector(wantDim, yPrefix[:wantDim]))
	if len(qx.Bands) < numBands {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProductPrefix: quantized vector has %d bands, need %d", len(qx.Bands), numBands))
	}
	var sum float32
	for i := 0; i < numBands; i++ {
		start := q.bandOffsets[i]
		end := start + q.bandDims[i]
		sum += q.bands[i].InnerProduct(qx.Bands[i], yPrefix[start:end])
	}
	return sum
}

// AllocPreparedQuery allocates reusable per-band prepared query state (both
// exact float32 LUTs and L1-resident FastScan uint8 LUTs).
func (q *MatryoshkaIPQuantizer) AllocPreparedQuery() MatryoshkaPreparedQuery {
	m := len(q.bands)
	pqs := make([]PreparedQuery, m)
	fqs := make([]FastScanQuery, m)
	for i, bq := range q.bands {
		pqs[i] = bq.AllocPreparedQuery()
		fqs[i] = bq.AllocFastScanQuery()
	}
	return MatryoshkaPreparedQuery{
		Bands:         pqs,
		BandFast:      fqs,
		PreparedBands: m,
	}
}

// PrepareQuery precomputes query state for y (which may have full Dim() or any
// valid cumulative dimension in PrefixDims()).
func (q *MatryoshkaIPQuantizer) PrepareQuery(y []float32) MatryoshkaPreparedQuery {
	mpq := q.AllocPreparedQuery()
	q.PrepareQueryTo(&mpq, y)
	return mpq
}

// PrepareQueryTo precomputes per-band query state into caller-owned storage
// with zero heap allocations.
func (q *MatryoshkaIPQuantizer) PrepareQueryTo(dst *MatryoshkaPreparedQuery, y []float32) {
	if dst == nil {
		panic("(*MatryoshkaIPQuantizer).PrepareQueryTo: turboquant: nil destination")
	}
	numBands, ok := q.PrefixBandCount(len(y))
	if !ok {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).PrepareQueryTo: query length %d does not match any prefix dim %v", len(y), q.prefixDims))
	}
	panicOnInvalid("(*MatryoshkaIPQuantizer).PrepareQueryTo", ValidateVector(len(y), y))
	if len(dst.Bands) < numBands || len(dst.BandFast) < numBands {
		panic("(*MatryoshkaIPQuantizer).PrepareQueryTo: destination prepared query has insufficient bands")
	}
	for i := 0; i < numBands; i++ {
		start := q.bandOffsets[i]
		end := start + q.bandDims[i]
		sub := y[start:end]
		q.bands[i].PrepareQueryToTrusted(&dst.Bands[i], sub)
		q.bands[i].PrepareFastScanQueryToTrusted(&dst.BandFast[i], sub)
	}
	dst.PreparedBands = numBands
}

// InnerProductPrepared estimates <x, y> across all bands prepared in mpq.
func (q *MatryoshkaIPQuantizer) InnerProductPrepared(qx MatryoshkaIPQuantized, mpq MatryoshkaPreparedQuery) float32 {
	return q.InnerProductPreparedPrefix(qx, mpq, mpq.PreparedBands)
}

// InnerProductPreparedPrefix estimates <x, y> across the first numBands bands
// using precomputed LUTs.
func (q *MatryoshkaIPQuantizer) InnerProductPreparedPrefix(qx MatryoshkaIPQuantized, mpq MatryoshkaPreparedQuery, numBands int) float32 {
	if numBands < 1 || numBands > mpq.PreparedBands || numBands > len(q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProductPreparedPrefix: invalid numBands %d (prepared %d)", numBands, mpq.PreparedBands))
	}
	if len(qx.Bands) < numBands {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).InnerProductPreparedPrefix: quantized vector has %d bands, need %d", len(qx.Bands), numBands))
	}
	var sum float32
	for i := 0; i < numBands; i++ {
		sum += q.bands[i].InnerProductPreparedTrusted(qx.Bands[i], mpq.Bands[i])
	}
	return sum
}

// EncodedSize returns the exact byte length of a wire-encoded MatryoshkaIPQuantized
// produced by this quantizer: 4B header ("MW", version, numBands) + 8B*M
// (Norm + ResNorm per band) + packed MSE/Signs across all M bands.
func (q *MatryoshkaIPQuantizer) EncodedSize() int {
	return 4 + len(q.bands)*8 + q.payloadSize
}

// Encode serializes qx into a compact binary record.
func (q *MatryoshkaIPQuantizer) Encode(qx MatryoshkaIPQuantized) []byte {
	buf := make([]byte, q.EncodedSize())
	q.EncodeTo(buf, qx)
	return buf
}

// EncodeTo serializes qx into caller-owned dst (len == q.EncodedSize()).
func (q *MatryoshkaIPQuantizer) EncodeTo(dst []byte, qx MatryoshkaIPQuantized) {
	if len(dst) != q.EncodedSize() {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).EncodeTo: dst len %d, want %d", len(dst), q.EncodedSize()))
	}
	if len(qx.Bands) != len(q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaIPQuantizer).EncodeTo: band count %d, want %d", len(qx.Bands), len(q.bands)))
	}
	dst[0], dst[1] = matryoshkaWireMagic[0], matryoshkaWireMagic[1]
	dst[2] = matryoshkaWireVersion
	dst[3] = byte(len(q.bands))
	off := 4
	for i, b := range qx.Bands {
		panicOnInvalid("(*MatryoshkaIPQuantizer).EncodeTo", ValidateIPQuantized(q.bandDims[i], q.bandBits[i], b))
		binary.LittleEndian.PutUint32(dst[off:off+4], math.Float32bits(b.Norm))
		binary.LittleEndian.PutUint32(dst[off+4:off+8], math.Float32bits(b.ResNorm))
		off += 8
	}
	for _, b := range qx.Bands {
		copy(dst[off:off+len(b.MSE)], b.MSE)
		off += len(b.MSE)
		copy(dst[off:off+len(b.Signs)], b.Signs)
		off += len(b.Signs)
	}
}

// Decode deserializes a compact binary MatryoshkaIPQuantized record.
func (q *MatryoshkaIPQuantizer) Decode(data []byte) (MatryoshkaIPQuantized, error) {
	qx := q.AllocQuantized()
	if err := q.DecodeTo(&qx, data); err != nil {
		return MatryoshkaIPQuantized{}, err
	}
	return qx, nil
}

// DecodeTo deserializes data into caller-owned dst without allocating.
func (q *MatryoshkaIPQuantizer) DecodeTo(dst *MatryoshkaIPQuantized, data []byte) error {
	if dst == nil || len(dst.Bands) != len(q.bands) {
		return fmt.Errorf("turboquant: invalid MatryoshkaIPQuantized destination")
	}
	if len(data) != q.EncodedSize() {
		return fmt.Errorf("turboquant: Matryoshka wire length %d, want %d", len(data), q.EncodedSize())
	}
	if data[0] != matryoshkaWireMagic[0] || data[1] != matryoshkaWireMagic[1] {
		return fmt.Errorf("turboquant: invalid Matryoshka wire magic %q", data[0:2])
	}
	if data[2] != matryoshkaWireVersion {
		return fmt.Errorf("turboquant: unsupported Matryoshka wire version %d", data[2])
	}
	if int(data[3]) != len(q.bands) {
		return fmt.Errorf("turboquant: Matryoshka wire band count %d, want %d", data[3], len(q.bands))
	}
	off := 4
	for i := range dst.Bands {
		norm := math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
		resNorm := math.Float32frombits(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		if math.IsNaN(float64(norm)) || math.IsInf(float64(norm), 0) || norm < 0 {
			return fmt.Errorf("turboquant: invalid band %d norm %v", i, norm)
		}
		if math.IsNaN(float64(resNorm)) || math.IsInf(float64(resNorm), 0) || resNorm < 0 {
			return fmt.Errorf("turboquant: invalid band %d residual norm %v", i, resNorm)
		}
		dst.Bands[i].Norm = norm
		dst.Bands[i].ResNorm = resNorm
		off += 8
	}
	for i := range dst.Bands {
		mseLen := q.mseSizes[i]
		signLen := q.signSizes[i]
		copy(dst.Bands[i].MSE, data[off:off+mseLen])
		off += mseLen
		copy(dst.Bands[i].Signs, data[off:off+signLen])
		off += signLen
	}
	return nil
}

// MarshalMatryoshkaIPQuantizer serializes a MatryoshkaIPQuantizer configuration
// (seed, rounds, band dimensions, and per-band bit widths) into a compact header.
func MarshalMatryoshkaIPQuantizer(q *MatryoshkaIPQuantizer) ([]byte, error) {
	if q == nil {
		return nil, fmt.Errorf("turboquant: nil MatryoshkaIPQuantizer")
	}
	m := len(q.bands)
	if m > 255 {
		return nil, fmt.Errorf("turboquant: too many Matryoshka bands (%d)", m)
	}
	buf := make([]byte, 16+m*5)
	copy(buf[0:4], matryoshkaQuantMagic)
	buf[4] = matryoshkaQuantVersion
	buf[5] = byte(q.rounds)
	buf[6] = byte(m)
	buf[7] = 0
	binary.LittleEndian.PutUint64(buf[8:16], uint64(q.seed))
	off := 16
	for i := 0; i < m; i++ {
		binary.LittleEndian.PutUint32(buf[off:off+4], uint32(q.bandDims[i]))
		buf[off+4] = byte(q.bandBits[i])
		off += 5
	}
	return buf, nil
}

// UnmarshalMatryoshkaIPQuantizer reconstructs a MatryoshkaIPQuantizer from bytes.
func UnmarshalMatryoshkaIPQuantizer(data []byte) (*MatryoshkaIPQuantizer, error) {
	if len(data) < 16 {
		return nil, fmt.Errorf("turboquant: Matryoshka quantizer header too short (%d bytes)", len(data))
	}
	if string(data[0:4]) != matryoshkaQuantMagic {
		return nil, fmt.Errorf("turboquant: invalid Matryoshka quantizer magic %q", data[0:4])
	}
	if data[4] != matryoshkaQuantVersion {
		return nil, fmt.Errorf("turboquant: unsupported Matryoshka quantizer version %d", data[4])
	}
	rounds := int(data[5])
	m := int(data[6])
	if m == 0 || len(data) != 16+m*5 {
		return nil, fmt.Errorf("turboquant: invalid Matryoshka quantizer payload length %d for %d bands", len(data), m)
	}
	seed := int64(binary.LittleEndian.Uint64(data[8:16]))
	dims := make([]int, m)
	bits := make([]int, m)
	off := 16
	for i := 0; i < m; i++ {
		dims[i] = int(binary.LittleEndian.Uint32(data[off : off+4]))
		bits[i] = int(data[off+4])
		off += 5
	}
	spec := MatryoshkaSpec{
		BandDims: dims,
		BandBits: bits,
		Rounds:   rounds,
	}
	if _, _, err := validateMatryoshkaSpec(spec); err != nil {
		return nil, err
	}
	return NewMatryoshkaIPWithSeed(spec, seed), nil
}

// MatryoshkaCorpus stores quantized Matryoshka vectors in columnar band-major
// layout: each band has a transposed 32-vector FastScanCorpus for L1-resident
// SIMD prefix scanning (ScorePrefix on B0) plus contiguous flat exact buffers
// for zero-pointer Stage-2 refinement (ExpandTopK across B1..Bm).
type MatryoshkaCorpus struct {
	q     *MatryoshkaIPQuantizer
	count int

	bandFast     []*FastScanCorpus
	bandMSE      [][]byte
	bandSigns    [][]byte
	bandNorms    [][]float32
	bandResNorms [][]float32
}

// NewMatryoshkaCorpus builds a columnar band-major corpus from vectors.
func NewMatryoshkaCorpus(q *MatryoshkaIPQuantizer, vectors []MatryoshkaIPQuantized) *MatryoshkaCorpus {
	c := NewMatryoshkaCorpusCap(q, len(vectors))
	for i := range vectors {
		c.Append(vectors[i])
	}
	return c
}

// NewCorpus builds a columnar band-major corpus bound to q.
func (q *MatryoshkaIPQuantizer) NewCorpus(vectors []MatryoshkaIPQuantized) *MatryoshkaCorpus {
	return NewMatryoshkaCorpus(q, vectors)
}

// NewMatryoshkaCorpusCap allocates an empty columnar band-major corpus with
// preallocated capacity for capVectors vectors.
func NewMatryoshkaCorpusCap(q *MatryoshkaIPQuantizer, capVectors int) *MatryoshkaCorpus {
	if q == nil {
		panic("turboquant.NewMatryoshkaCorpusCap: nil quantizer")
	}
	if capVectors < 0 {
		capVectors = 0
	}
	m := len(q.bands)
	c := &MatryoshkaCorpus{
		q:            q,
		bandFast:     make([]*FastScanCorpus, m),
		bandMSE:      make([][]byte, m),
		bandSigns:    make([][]byte, m),
		bandNorms:    make([][]float32, m),
		bandResNorms: make([][]float32, m),
	}
	for b := 0; b < m; b++ {
		c.bandFast[b] = NewFastScanCorpusCap(q.bands[b], capVectors)
		if capVectors > 0 {
			c.bandMSE[b] = make([]byte, 0, capVectors*q.mseSizes[b])
			c.bandSigns[b] = make([]byte, 0, capVectors*q.signSizes[b])
			c.bandNorms[b] = make([]float32, 0, capVectors)
			c.bandResNorms[b] = make([]float32, 0, capVectors)
		}
	}
	return c
}

// Len returns the number of vectors stored in the corpus.
func (c *MatryoshkaCorpus) Len() int {
	if c == nil {
		return 0
	}
	return c.count
}

// Quantizer returns the bound MatryoshkaIPQuantizer.
func (c *MatryoshkaCorpus) Quantizer() *MatryoshkaIPQuantizer { return c.q }

// BandFastScan returns the underlying FastScanCorpus for band m (e.g. band 0
// for direct shard-parallel B0 scanning).
func (c *MatryoshkaCorpus) BandFastScan(band int) *FastScanCorpus {
	return c.bandFast[band]
}

// Append inserts one quantized Matryoshka vector into all band columns.
func (c *MatryoshkaCorpus) Append(qx MatryoshkaIPQuantized) {
	if len(qx.Bands) != len(c.q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaCorpus).Append: expected %d bands, got %d", len(c.q.bands), len(qx.Bands)))
	}
	for b := range c.q.bands {
		sub := qx.Bands[b]
		c.bandFast[b].Append(sub)
		c.bandMSE[b] = append(c.bandMSE[b], sub.MSE...)
		c.bandSigns[b] = append(c.bandSigns[b], sub.Signs...)
		c.bandNorms[b] = append(c.bandNorms[b], sub.Norm)
		c.bandResNorms[b] = append(c.bandResNorms[b], sub.ResNorm)
	}
	c.count++
}

// AppendVec quantizes vec and appends it to the corpus.
func (c *MatryoshkaCorpus) AppendVec(vec []float32) {
	qx := c.q.Quantize(vec)
	c.Append(qx)
}

func (c *MatryoshkaCorpus) bandCodeAt(band, idx int) IPQuantized {
	mseLen := c.q.mseSizes[band]
	signLen := c.q.signSizes[band]
	var mse []byte
	if mseLen > 0 {
		mse = c.bandMSE[band][idx*mseLen : (idx+1)*mseLen]
	}
	return IPQuantized{
		MSE:     mse,
		Signs:   c.bandSigns[band][idx*signLen : (idx+1)*signLen],
		Norm:    c.bandNorms[band][idx],
		ResNorm: c.bandResNorms[band][idx],
	}
}

// ScorePrefix scores the first prefixBands bands (e.g. prefixBands=1 for B0)
// across all corpus vectors using SIMD FastScan.
func (c *MatryoshkaCorpus) ScorePrefix(mpq MatryoshkaPreparedQuery, prefixBands int) []float32 {
	dst := make([]float32, c.count)
	c.ScorePrefixTo(dst, mpq, prefixBands)
	return dst
}

// ScorePrefixTo writes SIMD FastScan prefix scores over B_0..B_{prefixBands-1}
// into caller-owned dst (len == c.Len()). When prefixBands == 1, it scans B_0
// directly with zero extra allocations.
func (c *MatryoshkaCorpus) ScorePrefixTo(dst []float32, mpq MatryoshkaPreparedQuery, prefixBands int) {
	if prefixBands < 1 || prefixBands > mpq.PreparedBands || prefixBands > len(c.q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaCorpus).ScorePrefixTo: invalid prefixBands %d (prepared %d)", prefixBands, mpq.PreparedBands))
	}
	if len(dst) != c.count {
		panic(fmt.Sprintf("(*MatryoshkaCorpus).ScorePrefixTo: dst len %d, want %d", len(dst), c.count))
	}
	if c.count == 0 {
		return
	}
	c.bandFast[0].ScorePreparedTo(dst, mpq.BandFast[0])
	if prefixBands == 1 {
		return
	}
	const tileBlocks = 32
	var tileBuf [tileBlocks * FastScanBlockSize]float32
	numBlocks := c.bandFast[0].NumBlocks()
	for b := 1; b < prefixBands; b++ {
		bf := c.bandFast[b]
		fq := mpq.BandFast[b]
		for sb := 0; sb < numBlocks; sb += tileBlocks {
			eb := sb + tileBlocks
			if eb > numBlocks {
				eb = numBlocks
			}
			startIdx := sb * FastScanBlockSize
			endIdx := eb * FastScanBlockSize
			if endIdx > c.count {
				endIdx = c.count
			}
			n := endIdx - startIdx
			tmp := tileBuf[:n]
			bf.ScoreRangeTo(tmp, fq, sb, eb)
			subDst := dst[startIdx:endIdx]
			for i := 0; i < n; i++ {
				subDst[i] += tmp[i]
			}
		}
	}
}

// ShortlistPrefix returns the top shortlistK candidates scored over the first
// prefixBands bands (typically prefixBands=1 for B0).
func (c *MatryoshkaCorpus) ShortlistPrefix(mpq MatryoshkaPreparedQuery, prefixBands, shortlistK int) []FastScanHit {
	return c.ShortlistPrefixFiltered(mpq, prefixBands, shortlistK, nil)
}

// ShortlistPrefixFiltered returns the top shortlistK candidates matching accept
// (nil accepts all) scored over B_0..B_{prefixBands-1}.
func (c *MatryoshkaCorpus) ShortlistPrefixFiltered(mpq MatryoshkaPreparedQuery, prefixBands, shortlistK int, accept func(index int) bool) []FastScanHit {
	if prefixBands < 1 || prefixBands > mpq.PreparedBands || prefixBands > len(c.q.bands) {
		panic(fmt.Sprintf("(*MatryoshkaCorpus).ShortlistPrefixFiltered: invalid prefixBands %d", prefixBands))
	}
	if shortlistK <= 0 || c.count == 0 {
		return nil
	}
	if prefixBands == 1 {
		return c.bandFast[0].TopKFiltered(mpq.BandFast[0], shortlistK, accept)
	}
	scores := c.ScorePrefix(mpq, prefixBands)
	if shortlistK > c.count {
		shortlistK = c.count
	}
	hits := make([]FastScanHit, 0, shortlistK)
	for i, sc := range scores {
		if accept != nil && !accept(i) {
			continue
		}
		if len(hits) == shortlistK && sc < hits[0].Score {
			continue
		}
		hits = pushFastScanHeap(hits, shortlistK, i, sc)
	}
	sortFastScanHits(hits)
	return hits
}

// ExpandTopK takes Stage-1 shortlisted candidates (e.g. from ShortlistPrefix on
// B0) and expands/refines them across all prepared bands B_0..B_{PreparedBands-1}
// using exact float32 prepared LUTs and progressive band-by-band ScoreUpperBound
// pruning, returning the exact top k hits.
func (c *MatryoshkaCorpus) ExpandTopK(candidates []FastScanHit, mpq MatryoshkaPreparedQuery, k int) []FastScanHit {
	if k <= 0 || len(candidates) == 0 || c.count == 0 {
		return nil
	}
	if k > len(candidates) {
		k = len(candidates)
	}
	hits := make([]FastScanHit, 0, k)
	totalBands := mpq.PreparedBands
	if totalBands > len(c.q.bands) {
		totalBands = len(c.q.bands)
	}

	// Check which tail bands support ScoreUpperBound pruning.
	var prunableBand [16]bool
	canPruneTail := totalBands <= len(prunableBand)
	if canPruneTail {
		for b := 1; b < totalBands; b++ {
			_, ok := mpq.Bands[b].ScoreUpperBound(1, 1)
			prunableBand[b] = ok
			if !ok {
				canPruneTail = false
				break
			}
		}
	}

	for _, cand := range candidates {
		idx := cand.Index
		if idx < 0 || idx >= c.count {
			continue
		}
		score := c.q.bands[0].InnerProductPreparedTrusted(c.bandCodeAt(0, idx), mpq.Bands[0])
		pruned := false
		for b := 1; b < totalBands; b++ {
			if canPruneTail && len(hits) == k {
				var remBound float32
				for r := b; r < totalBands; r++ {
					ub, _ := mpq.Bands[r].ScoreUpperBound(c.bandNorms[r][idx], c.bandResNorms[r][idx])
					remBound += ub
				}
				if score+remBound <= hits[0].Score {
					pruned = true
					break
				}
			}
			score += c.q.bands[b].InnerProductPreparedTrusted(c.bandCodeAt(b, idx), mpq.Bands[b])
		}
		if pruned {
			continue
		}
		hits = pushFastScanHeap(hits, k, idx, score)
	}
	sortFastScanHits(hits)
	return hits
}

// TopK executes the two-stage Matryoshka funnel: Stage 1 scans B0 via SIMD
// FastScan to shortlist shortlistK candidates, and Stage 2 expands those
// candidates across B1..Bm with exact prepared LUTs to return the top k hits.
// If shortlistK <= 0, a default shortlist of max(k*8, 64) is used.
func (c *MatryoshkaCorpus) TopK(mpq MatryoshkaPreparedQuery, k, shortlistK int) []FastScanHit {
	return c.TopKFiltered(mpq, k, shortlistK, nil)
}

// TopKFiltered executes the two-stage Matryoshka funnel (B0 FastScan -> B1..Bm
// exact expansion) with pushed-down filter predicate accept (nil accepts all).
func (c *MatryoshkaCorpus) TopKFiltered(mpq MatryoshkaPreparedQuery, k, shortlistK int, accept func(index int) bool) []FastScanHit {
	if k <= 0 || c.count == 0 {
		return nil
	}
	if shortlistK <= 0 {
		shortlistK = k * 8
		if shortlistK < 64 {
			shortlistK = 64
		}
	}
	if shortlistK < k {
		shortlistK = k
	}
	if shortlistK > c.count {
		shortlistK = c.count
	}
	shortlist := c.ShortlistPrefixFiltered(mpq, 1, shortlistK, accept)
	return c.ExpandTopK(shortlist, mpq, k)
}

// TopKTo executes the two-stage B0 -> B1..Bm funnel into caller-owned indices
// and scores slices with zero heap allocations when len(indices) <= 64 and
// shortlistK <= 256.
func (c *MatryoshkaCorpus) TopKTo(indices []uint32, scores []float32, mpq MatryoshkaPreparedQuery, shortlistK int) {
	k := len(indices)
	if len(scores) != k {
		panic(fmt.Sprintf("(*MatryoshkaCorpus).TopKTo: length mismatch %d indices vs %d scores", k, len(scores)))
	}
	if k == 0 || c.count == 0 {
		return
	}
	if shortlistK <= 0 {
		shortlistK = k * 8
		if shortlistK < 64 {
			shortlistK = 64
		}
	}
	if shortlistK < k {
		shortlistK = k
	}
	if shortlistK > c.count {
		shortlistK = c.count
	}

	var stackShortlist [256]FastScanHit
	var shortlist []FastScanHit
	if shortlistK <= len(stackShortlist) {
		shortlist = c.bandFast[0].topKIntoSlice(stackShortlist[:0], mpq.BandFast[0], shortlistK)
	} else {
		shortlist = c.bandFast[0].TopK(mpq.BandFast[0], shortlistK)
	}

	var stackHits [64]FastScanHit
	var hits []FastScanHit
	if k <= len(stackHits) {
		hits = stackHits[:0]
	} else {
		hits = make([]FastScanHit, 0, k)
	}

	totalBands := mpq.PreparedBands
	if totalBands > len(c.q.bands) {
		totalBands = len(c.q.bands)
	}
	for _, cand := range shortlist {
		idx := cand.Index
		score := c.q.bands[0].InnerProductPreparedTrusted(c.bandCodeAt(0, idx), mpq.Bands[0])
		for b := 1; b < totalBands; b++ {
			score += c.q.bands[b].InnerProductPreparedTrusted(c.bandCodeAt(b, idx), mpq.Bands[b])
		}
		if len(hits) == k && score < hits[0].Score {
			continue
		}
		hits = pushFastScanHeap(hits, k, idx, score)
	}
	sortFastScanHits(hits)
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
