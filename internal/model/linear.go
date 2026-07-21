package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"go-qwen3.5/internal/gguf"
)

// Linear は重み行列を「量子化したまま」保持し、行列ベクトル積を行う。
//
// GGUF/ggml の重みは [in, out] の次元（in が最内側）で格納され、データは
// 行優先。すなわち出力ニューロン o の重みベクトル（長さ in）が連続して並ぶ。
//
//	y[o] = Σ_i W[o][i] * x[i]   (o = 0..out-1)
//
// 8GB を float32 に展開せず、mmap 上の生バイトから行単位で逐次復元して内積を取る。
type Linear struct {
	data  []byte
	typ   gguf.GGMLType
	inDim int
	out   int
}

// NewLinear は名前のテンソルから Linear を作る。dims=[in,out] を前提とする。
func NewLinear(f *gguf.File, name string) (*Linear, error) {
	data, t, err := f.TensorRaw(name)
	if err != nil {
		return nil, err
	}
	if len(t.Dims) != 2 {
		return nil, fmt.Errorf("linear %q: 2 次元テンソルが必要 (dims=%v)", name, t.Dims)
	}
	return &Linear{
		data:  data,
		typ:   t.Type,
		inDim: int(t.Dims[0]),
		out:   int(t.Dims[1]),
	}, nil
}

// In/Out は入出力次元。
func (l *Linear) In() int  { return l.inDim }
func (l *Linear) Out() int { return l.out }

// rowDot は出力行 o と x の内積を返す。x の長さは inDim。
func (l *Linear) rowDot(o int, x []float32) float32 {
	switch l.typ {
	case gguf.GGMLTypeQ8_0:
		return dotQ8_0Row(l.data, o, l.inDim, x)
	case gguf.GGMLTypeF32:
		base := o * l.inDim * 4
		var s float32
		for i := 0; i < l.inDim; i++ {
			w := bitsToF32(l.data[base+i*4:])
			s += w * x[i]
		}
		return s
	case gguf.GGMLTypeF16:
		base := o * l.inDim * 2
		var s float32
		for i := 0; i < l.inDim; i++ {
			w := gguf.HalfToFloat32(binary.LittleEndian.Uint16(l.data[base+i*2:]))
			s += w * x[i]
		}
		return s
	case gguf.GGMLTypeBF16:
		base := o * l.inDim * 2
		var s float32
		for i := 0; i < l.inDim; i++ {
			w := gguf.BF16ToFloat32(binary.LittleEndian.Uint16(l.data[base+i*2:]))
			s += w * x[i]
		}
		return s
	default:
		panic(fmt.Sprintf("linear: 未対応の型 %s", l.typ))
	}
}

// MatVec は y = W·x を計算する（y の長さは out）。出力行を goroutine で並列化する。
func (l *Linear) MatVec(x []float32) []float32 {
	if len(x) != l.inDim {
		panic(fmt.Sprintf("linear: 入力次元不一致 got %d want %d", len(x), l.inDim))
	}
	y := make([]float32, l.out)
	parallelFor(l.out, func(o int) {
		y[o] = l.rowDot(o, x)
	})
	return y
}

// Row は出力行 o の重みを float32 で復元する（埋め込みベクトル取得などに使う）。
func (l *Linear) Row(o int) []float32 {
	out := make([]float32, l.inDim)
	switch l.typ {
	case gguf.GGMLTypeQ8_0:
		dequantQ8_0Row(l.data, o, l.inDim, out)
	case gguf.GGMLTypeF32:
		base := o * l.inDim * 4
		for i := range out {
			out[i] = bitsToF32(l.data[base+i*4:])
		}
	case gguf.GGMLTypeF16:
		base := o * l.inDim * 2
		for i := range out {
			out[i] = gguf.HalfToFloat32(binary.LittleEndian.Uint16(l.data[base+i*2:]))
		}
	case gguf.GGMLTypeBF16:
		base := o * l.inDim * 2
		for i := range out {
			out[i] = gguf.BF16ToFloat32(binary.LittleEndian.Uint16(l.data[base+i*2:]))
		}
	default:
		panic(fmt.Sprintf("linear: 未対応の型 %s", l.typ))
	}
	return out
}

func bitsToF32(b []byte) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(b))
}

// dotQ8_0Row は Q8_0 で格納された行 o と x の内積。
// 行は inDim/32 ブロック、各ブロック = fp16 scale(2) + int8×32(32)。
func dotQ8_0Row(data []byte, o, inDim int, x []float32) float32 {
	const bs = 32
	const ts = 34
	nBlocks := inDim / bs
	rowBase := o * nBlocks * ts
	var sum float32
	for b := range nBlocks {
		base := rowBase + b*ts
		d := gguf.HalfToFloat32(binary.LittleEndian.Uint16(data[base:]))
		qs := data[base+2 : base+2+bs]
		xb := x[b*bs:]
		var acc float32
		for i := range bs {
			acc += float32(int8(qs[i])) * xb[i]
		}
		sum += d * acc
	}
	return sum
}

// dequantQ8_0Row は Q8_0 行 o を out へ復元する。
func dequantQ8_0Row(data []byte, o, inDim int, out []float32) {
	const bs = 32
	const ts = 34
	nBlocks := inDim / bs
	rowBase := o * nBlocks * ts
	for b := range nBlocks {
		base := rowBase + b*ts
		d := gguf.HalfToFloat32(binary.LittleEndian.Uint16(data[base:]))
		qs := data[base+2 : base+2+bs]
		o2 := b * bs
		for i := range bs {
			out[o2+i] = d * float32(int8(qs[i]))
		}
	}
}

// parallelFor は [0,n) を NumCPU 個の goroutine で分割実行する。
func parallelFor(n int, fn func(i int)) {
	workers := min(runtime.NumCPU(), n)
	if workers <= 1 {
		for i := range n {
			fn(i)
		}
		return
	}
	var wg sync.WaitGroup
	chunk := (n + workers - 1) / workers
	for w := 0; w < workers; w++ {
		start := w * chunk
		end := min(start+chunk, n)
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i++ {
				fn(i)
			}
		}(start, end)
	}
	wg.Wait()
}
