package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
)

// halfToFloat32 は IEEE 754 half (fp16) を float32 に変換する。
func halfToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)

	switch exp {
	case 0:
		if mant == 0 {
			// ±0
			return math.Float32frombits(sign)
		}
		// 非正規化数: 正規化し直す。
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		e := exp + (127 - 15)
		return math.Float32frombits(sign | e<<23 | mant<<13)
	case 0x1f:
		// Inf / NaN
		return math.Float32frombits(sign | 0xff<<23 | mant<<13)
	default:
		e := exp + (127 - 15)
		return math.Float32frombits(sign | e<<23 | mant<<13)
	}
}

// bf16ToFloat32 は bfloat16 を float32 に変換する（上位 16bit がそのまま指数・仮数）。
func bf16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// HalfToFloat32 は fp16 → float32 変換の公開ラッパ（行列演算で使う）。
func HalfToFloat32(h uint16) float32 { return halfToFloat32(h) }

// BF16ToFloat32 は bf16 → float32 変換の公開ラッパ。
func BF16ToFloat32(b uint16) float32 { return bf16ToFloat32(b) }

// Dequantize はテンソルを float32 スライスへ展開して返す。
// 教育目的のため、対応する全要素を一括で float32 化する素直な実装にしている。
func (f *File) Dequantize(name string) ([]float32, error) {
	t, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("gguf: テンソル %q が見つからない", name)
	}
	data, err := f.raw(t)
	if err != nil {
		return nil, err
	}
	n := int(t.ElemCount())
	out := make([]float32, n)

	switch t.Type {
	case GGMLTypeF32:
		for i := range n {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		}
	case GGMLTypeF16:
		for i := range n {
			out[i] = halfToFloat32(binary.LittleEndian.Uint16(data[i*2:]))
		}
	case GGMLTypeBF16:
		for i := range n {
			out[i] = bf16ToFloat32(binary.LittleEndian.Uint16(data[i*2:]))
		}
	case GGMLTypeQ8_0:
		dequantQ8_0(data, out)
	default:
		return nil, fmt.Errorf("gguf: 逆量子化未対応の型 %s (テンソル %q)", t.Type, name)
	}
	return out, nil
}

// dequantQ8_0 は Q8_0 ブロック列を逆量子化する。
//
// Q8_0 の 1 ブロック = 32 要素:
//
//	d : fp16 のスケール (2 byte)
//	qs: int8 量子化値 × 32 (32 byte)
//	値[i] = d * qs[i]
func dequantQ8_0(data []byte, out []float32) {
	const blockSize = 32
	const typeSize = 34
	nBlocks := len(out) / blockSize
	for b := range nBlocks {
		base := b * typeSize
		d := halfToFloat32(binary.LittleEndian.Uint16(data[base:]))
		qs := data[base+2 : base+2+blockSize]
		o := b * blockSize
		for i := range blockSize {
			out[o+i] = d * float32(int8(qs[i]))
		}
	}
}
