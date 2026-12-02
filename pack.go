package turboquant

// packedSize returns the number of bytes needed to store count b-bit indices.
func packedSize(count, bitWidth int) int {
	return (count*bitWidth + 7) / 8
}

// PackedSize returns the number of bytes needed to store dim coordinates at the
// given bit width.
func PackedSize(dim, bitWidth int) int {
	return packedSize(dim, bitWidth)
}

// packIndices packs count b-bit indices into dst.
func packIndices(dst []byte, indices []int, bitWidth int) {
	for i := range dst {
		dst[i] = 0
	}
	switch bitWidth {
	case 1:
		for i, idx := range indices {
			if idx != 0 {
				dst[i/8] |= 1 << uint(i%8)
			}
		}
	case 2:
		for i, idx := range indices {
			dst[i/4] |= byte(idx&3) << uint((i%4)*2)
		}
	case 3:
		fullGroups := len(indices) / 8
		for g := 0; g < fullGroups; g++ {
			base := g * 8
			w := uint32(indices[base]&7) |
				(uint32(indices[base+1]&7) << 3) |
				(uint32(indices[base+2]&7) << 6) |
				(uint32(indices[base+3]&7) << 9) |
				(uint32(indices[base+4]&7) << 12) |
				(uint32(indices[base+5]&7) << 15) |
				(uint32(indices[base+6]&7) << 18) |
				(uint32(indices[base+7]&7) << 21)
			off := g * 3
			dst[off] = byte(w)
			dst[off+1] = byte(w >> 8)
			dst[off+2] = byte(w >> 16)
		}
		if rem := len(indices) - fullGroups*8; rem > 0 {
			var w uint32
			base := fullGroups * 8
			for r := 0; r < rem; r++ {
				w |= uint32(indices[base+r]&7) << uint(r*3)
			}
			off := fullGroups * 3
			for b := 0; off+b < len(dst); b++ {
				dst[off+b] = byte(w >> uint(b*8))
			}
		}
	case 4:
		for i, idx := range indices {
			dst[i/2] |= byte(idx&15) << uint((i%2)*4)
		}
	case 8:
		for i, idx := range indices {
			dst[i] = byte(idx)
		}
	default:
		bitPos := 0
		for _, idx := range indices {
			val := idx
			for b := 0; b < bitWidth; b++ {
				if val&1 != 0 {
					dst[bitPos/8] |= 1 << uint(bitPos%8)
				}
				val >>= 1
				bitPos++
			}
		}
	}
}

// unpackIndices unpacks count b-bit indices from src.
func unpackIndices(indices []int, src []byte, count, bitWidth int) {
	switch bitWidth {
	case 1:
		for i := 0; i < count; i++ {
			indices[i] = int((src[i/8] >> uint(i%8)) & 1)
		}
	case 2:
		for i := 0; i < count; i++ {
			indices[i] = int((src[i/4] >> uint((i%4)*2)) & 3)
		}
	case 3:
		fullGroups := count / 8
		for g := 0; g < fullGroups; g++ {
			off := g * 3
			w := uint32(src[off]) | (uint32(src[off+1]) << 8) | (uint32(src[off+2]) << 16)
			base := g * 8
			indices[base] = int(w & 7)
			indices[base+1] = int((w >> 3) & 7)
			indices[base+2] = int((w >> 6) & 7)
			indices[base+3] = int((w >> 9) & 7)
			indices[base+4] = int((w >> 12) & 7)
			indices[base+5] = int((w >> 15) & 7)
			indices[base+6] = int((w >> 18) & 7)
			indices[base+7] = int((w >> 21) & 7)
		}
		if rem := count - fullGroups*8; rem > 0 {
			var w uint32
			off := fullGroups * 3
			for b := 0; off+b < len(src); b++ {
				w |= uint32(src[off+b]) << uint(b*8)
			}
			base := fullGroups * 8
			for r := 0; r < rem; r++ {
				indices[base+r] = int((w >> uint(r*3)) & 7)
			}
		}
	case 4:
		for i := 0; i < count; i++ {
			indices[i] = int((src[i/2] >> uint((i%2)*4)) & 15)
		}
	case 8:
		for i := 0; i < count; i++ {
			indices[i] = int(src[i])
		}
	default:
		bitPos := 0
		mask := (1 << uint(bitWidth)) - 1
		for i := 0; i < count; i++ {
			val := 0
			for b := 0; b < bitWidth; b++ {
				if src[bitPos/8]&(1<<uint(bitPos%8)) != 0 {
					val |= 1 << uint(b)
				}
				bitPos++
			}
			indices[i] = val & mask
		}
	}
}

// packSigns packs boolean signs (1 bit each) into dst.
func packSigns(dst []byte, signs []bool) {
	for i := range dst {
		dst[i] = 0
	}
	for i, s := range signs {
		if s {
			dst[i/8] |= 1 << uint(i%8)
		}
	}
}

// unpackSigns unpacks sign bits from src.
func unpackSigns(signs []bool, src []byte, count int) {
	for i := 0; i < count; i++ {
		signs[i] = src[i/8]&(1<<uint(i%8)) != 0
	}
}
