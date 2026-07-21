package model

import "math"

// rmsNorm は RMS 正規化を行い、新しいスライスを返す。
//
//	y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
func rmsNorm(x, weight []float32, eps float32) []float32 {
	out := make([]float32, len(x))
	rmsNormInto(out, x, weight, eps)
	return out
}

// rmsNormInto は RMS 正規化を出力先指定で行う（dst == x のその場正規化も可）。
func rmsNormInto(dst, x, weight []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	scale := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for i, v := range x {
		dst[i] = v * scale * weight[i]
	}
}

// l2NormInto は L2 正規化をその場で行う（ggml_l2_norm 準拠）。
//
//	y[i] = x[i] / max(sqrt(sum(x^2)), eps)
func l2NormInto(v []float32, eps float32) {
	var ss float64
	for _, x := range v {
		ss += float64(x) * float64(x)
	}
	denom := float32(math.Sqrt(ss))
	if denom < eps {
		denom = eps
	}
	inv := 1.0 / denom
	for i := range v {
		v[i] *= inv
	}
}

// softmaxInPlace は x をその場で softmax する（数値安定化のため最大値を引く）。
func softmaxInPlace(x []float32) {
	max := float32(math.Inf(-1))
	for _, v := range x {
		if v > max {
			max = v
		}
	}
	var sum float32
	for i, v := range x {
		e := float32(math.Exp(float64(v - max)))
		x[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := range x {
		x[i] *= inv
	}
}

// sigmoid は 1 / (1 + exp(-x))。
func sigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}

// silu は SiLU(x) = x * sigmoid(x)。
func silu(x float32) float32 {
	return x * sigmoid(x)
}

// softplus は log(1 + exp(x))（オーバーフローを避けた安定版）。
func softplus(x float32) float32 {
	xf := float64(x)
	if xf > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(xf)))
}

// dot は 2 ベクトルの内積。
func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// ropeNeoX は NeoX 形式の RoPE をベクトル v にその場で適用する（部分 RoPE 対応）。
//
// 次元 i と i+rotDim/2 をペアとして角度 theta = pos * base^(-2i/rotDim) で回転する。
// rotDim < len(v) の場合、残りの次元はそのまま通す（qwen35: rotDim=64 < headDim=256）。
//
// 注: qwen35 は本来 MRoPE（sections 付き）だが、テキストのみの推論では各位置成分が
// 等しくなるため、標準の 1 次元 NeoX RoPE と一致する。
func ropeNeoX(v []float32, pos int, base float32, rotDim int) {
	half := rotDim / 2
	for i := range half {
		freq := math.Pow(float64(base), -2.0*float64(i)/float64(rotDim))
		theta := float64(pos) * freq
		cos := float32(math.Cos(theta))
		sin := float32(math.Sin(theta))
		a := v[i]
		b := v[i+half]
		v[i] = a*cos - b*sin
		v[i+half] = a*sin + b*cos
	}
}
