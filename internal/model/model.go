package model

import (
	"fmt"
	"math"

	"go-qwen3.5/internal/gguf"
)

// layerWeights は 1 デコーダ層の重み（フル注意層 or 線形注意層）。
type layerWeights struct {
	recurrent    bool
	attnNorm     []float32 // 入力 RMSNorm
	postAttnNorm []float32 // FFN 前 RMSNorm

	// --- フル注意層 ---
	wq, wk, wv, wo *Linear   // wq は query+gate を出力（out = 2*headDim*nHead）
	qNorm, kNorm   []float32 // head_dim 次元

	// --- 線形注意層（Gated DeltaNet）---
	wqkv      *Linear   // q|k|v 融合射影（out = conv_dim）
	wqkvGate  *Linear   // ゲート z（out = value_dim）
	ssmOut    *Linear   // 出力射影（value_dim -> n_embd）
	ssmBeta   *Linear   // beta（out = num_v_heads）
	ssmAlpha  *Linear   // alpha（out = num_v_heads）
	ssmConv1d []float32 // [kernel, conv_dim]（F32, data[c*kernel + t]）
	ssmDt     []float32 // dt bias [num_v_heads]
	ssmA      []float32 // A [num_v_heads]（負値。decay = exp(A*softplus(...))）
	ssmNorm   []float32 // ゲート付き正規化の重み [head_v_dim]

	// --- FFN (SwiGLU) ---
	gate, up, down *Linear
}

// Model は qwen35 の重みとキャッシュを保持する。
// 重みは gguf.File の mmap 領域を参照するため、Model の利用中は
// File を Close してはならない。
type Model struct {
	Cfg *Config

	tokenEmbd  *Linear   // 埋め込み（行参照）兼 lm_head（tied）
	outputNorm []float32 // 最終 RMSNorm
	output     *Linear   // lm_head（tied なら tokenEmbd と同じ）
	layers     []layerWeights

	// フル注意層の KV キャッシュ: [layer][pos] = 連結ベクトル（nKV*headDim）。
	kCache [][][]float32
	vCache [][][]float32

	// 線形注意層の再帰状態。
	convState [][]float32 // [layer] = conv_dim*(kernel-1)（チャネルごとに kernel-1 個）
	ssmState  [][]float32 // [layer] = num_v_heads * state * state（S[i,j]=...）

	pos int // フル注意の位置（RoPE / KV インデックス）
}

// Load は GGUF からモデル重みを読み込む。
func Load(f *gguf.File) (*Model, error) {
	cfg, err := LoadConfig(f)
	if err != nil {
		return nil, err
	}
	m := &Model{Cfg: cfg}

	lin := func(name string) *Linear {
		if err != nil {
			return nil
		}
		var l *Linear
		l, err = NewLinear(f, name)
		return l
	}
	vec := func(name string) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		v, err = f.Dequantize(name)
		return v
	}

	m.tokenEmbd = lin("token_embd.weight")
	m.outputNorm = vec("output_norm.weight")
	if err != nil {
		return nil, err
	}
	// output.weight があれば使い、無ければ token_embd を共有（tied）。
	if _, ok := f.Tensors["output.weight"]; ok {
		m.output = lin("output.weight")
		if err != nil {
			return nil, err
		}
	} else {
		m.output = m.tokenEmbd
	}

	m.layers = make([]layerWeights, cfg.NumLayers)
	for i := range m.layers {
		p := fmt.Sprintf("blk.%d.", i)
		lw := &m.layers[i]
		lw.recurrent = cfg.IsRecurrent(i)
		lw.attnNorm = vec(p + "attn_norm.weight")
		lw.postAttnNorm = vec(p + "post_attention_norm.weight")
		lw.gate = lin(p + "ffn_gate.weight")
		lw.up = lin(p + "ffn_up.weight")
		lw.down = lin(p + "ffn_down.weight")

		if lw.recurrent {
			lw.wqkv = lin(p + "attn_qkv.weight")
			lw.wqkvGate = lin(p + "attn_gate.weight")
			lw.ssmOut = lin(p + "ssm_out.weight")
			lw.ssmBeta = lin(p + "ssm_beta.weight")
			lw.ssmAlpha = lin(p + "ssm_alpha.weight")
			lw.ssmConv1d = vec(p + "ssm_conv1d.weight")
			lw.ssmDt = vec(p + "ssm_dt.bias")
			lw.ssmA = vec(p + "ssm_a")
			lw.ssmNorm = vec(p + "ssm_norm.weight")
		} else {
			lw.wq = lin(p + "attn_q.weight")
			lw.wk = lin(p + "attn_k.weight")
			lw.wv = lin(p + "attn_v.weight")
			lw.wo = lin(p + "attn_output.weight")
			lw.qNorm = vec(p + "attn_q_norm.weight")
			lw.kNorm = vec(p + "attn_k_norm.weight")
		}
		if err != nil {
			return nil, fmt.Errorf("層 %d の読み込み失敗: %w", i, err)
		}
	}

	m.Reset()
	return m, nil
}

// Reset はキャッシュと位置をクリアする。
func (m *Model) Reset() {
	cfg := m.Cfg
	m.kCache = make([][][]float32, cfg.NumLayers)
	m.vCache = make([][][]float32, cfg.NumLayers)
	m.convState = make([][]float32, cfg.NumLayers)
	m.ssmState = make([][]float32, cfg.NumLayers)
	convDim := cfg.SSMConvDim()
	for i := range m.layers {
		if m.layers[i].recurrent {
			m.convState[i] = make([]float32, convDim*(cfg.SSMConvKernel-1))
			m.ssmState[i] = make([]float32, cfg.SSMDtRank*cfg.SSMDState*cfg.SSMDState)
		}
	}
	m.pos = 0
}

// Forward は 1 トークンを処理し、次トークンのロジット（語彙数）を返す。
func (m *Model) Forward(token int) []float32 {
	return m.output.MatVec(m.forwardHidden(token))
}

// Prefill は 1 トークンを処理して内部状態（KV キャッシュ・SSM 状態）のみ更新する。
// プロンプト消化では最後のトークン以外のロジットが不要なため、
// lm_head（embed_dim×vocab の最も重い MatVec）を省いて高速化できる。
func (m *Model) Prefill(token int) {
	m.forwardHidden(token)
}

// forwardHidden は 1 トークン分の全デコーダ層を通し、最終 RMSNorm 後の
// 隠れ状態（embed_dim）を返す。
func (m *Model) forwardHidden(token int) []float32 {
	cfg := m.Cfg
	eps := cfg.RMSEps

	x := m.tokenEmbd.Row(token) // 埋め込み（スケールなし）

	for L := range m.layers {
		lw := &m.layers[L]
		hn := rmsNorm(x, lw.attnNorm, eps)
		var attnOut []float32
		if lw.recurrent {
			attnOut = m.ssmLayer(L, hn)
		} else {
			attnOut = m.attnLayer(L, hn)
		}
		for i := range x {
			x[i] += attnOut[i] // 残差
		}
		// FFN（post_attention_norm を FFN 前 norm として使う）
		hn = rmsNorm(x, lw.postAttnNorm, eps)
		ff := m.ffn(lw, hn)
		for i := range x {
			x[i] += ff[i]
		}
	}

	m.pos++
	return rmsNorm(x, m.outputNorm, eps)
}

// ffn は SwiGLU フィードフォワード。
func (m *Model) ffn(lw *layerWeights, hn []float32) []float32 {
	g := lw.gate.MatVec(hn)
	u := lw.up.MatVec(hn)
	for i := range g {
		g[i] = silu(g[i]) * u[i]
	}
	return lw.down.MatVec(g)
}

// attnLayer はフル注意層（ゲート付き注意 + Q/K norm + 部分 RoPE + GQA）。
func (m *Model) attnLayer(L int, hn []float32) []float32 {
	cfg := m.Cfg
	lw := &m.layers[L]
	eps := cfg.RMSEps
	hd := cfg.HeadDim
	nH := cfg.NumHeads
	nKV := cfg.NumKVHeads
	group := nH / nKV
	pos := m.pos

	qfull := lw.wq.MatVec(hn) // nH*(2*hd): ヘッドごとに [query(hd) | gate(hd)]
	k := lw.wk.MatVec(hn)     // nKV*hd
	v := lw.wv.MatVec(hn)     // nKV*hd

	// Q: ヘッドごとに query 部分を取り出し、Q norm + RoPE。
	for h := range nH {
		qh := qfull[h*2*hd : h*2*hd+hd]
		rmsNormInto(qh, qh, lw.qNorm, eps)
		ropeNeoX(qh, pos, cfg.RopeBase, cfg.RopeDim)
	}
	for h := range nKV {
		kh := k[h*hd : (h+1)*hd]
		rmsNormInto(kh, kh, lw.kNorm, eps)
		ropeNeoX(kh, pos, cfg.RopeBase, cfg.RopeDim)
	}

	m.kCache[L] = append(m.kCache[L], k)
	m.vCache[L] = append(m.vCache[L], v)

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	attnOut := make([]float32, nH*hd)
	for h := range nH {
		kvh := h / group
		qh := qfull[h*2*hd : h*2*hd+hd]
		scores := make([]float32, pos+1)
		for j := 0; j <= pos; j++ {
			kj := m.kCache[L][j][kvh*hd : (kvh+1)*hd]
			scores[j] = dot(qh, kj) * scale
		}
		softmaxInPlace(scores)
		oh := attnOut[h*hd : (h+1)*hd]
		for j := 0; j <= pos; j++ {
			vj := m.vCache[L][j][kvh*hd : (kvh+1)*hd]
			w := scores[j]
			for d := range hd {
				oh[d] += w * vj[d]
			}
		}
		// ゲート: sigmoid(gate) を要素ごとに掛ける。
		gateh := qfull[h*2*hd+hd : h*2*hd+2*hd]
		for d := range hd {
			oh[d] *= sigmoid(gateh[d])
		}
	}
	return lw.wo.MatVec(attnOut)
}

// ssmLayer は線形注意層（Gated DeltaNet）を 1 トークン分（自己回帰）処理する。
func (m *Model) ssmLayer(L int, hn []float32) []float32 {
	cfg := m.Cfg
	lw := &m.layers[L]
	eps := cfg.RMSEps
	S := cfg.SSMDState   // 128（ヘッド次元）
	nKh := cfg.SSMNGroup // 16（k/q ヘッド数）
	nVh := cfg.SSMDtRank // 16（v ヘッド数, = dt rank）
	kernel := cfg.SSMConvKernel
	convDim := cfg.SSMConvDim() // 6144
	keyDim := cfg.SSMKeyDim()   // 2048

	qkv := lw.wqkv.MatVec(hn)     // [conv_dim]
	z := lw.wqkvGate.MatVec(hn)   // [value_dim = nVh*S]
	beta := lw.ssmBeta.MatVec(hn) // [nVh]
	alpha := lw.ssmAlpha.MatVec(hn)
	for h := range nVh {
		beta[h] = sigmoid(beta[h])
	}

	// 因果 depthwise conv1d + SiLU（チャネルごとに kernel-1 個の状態を持つ）。
	cs := m.convState[L]
	kw := lw.ssmConv1d // data[c*kernel + t]
	conv := make([]float32, convDim)
	km1 := kernel - 1
	for c := range convDim {
		base := c * kernel
		var acc float32
		// 過去 kernel-1 サンプル + 現在サンプル の窓。
		for t := range km1 {
			acc += cs[c*km1+t] * kw[base+t]
		}
		acc += qkv[c] * kw[base+km1]
		conv[c] = silu(acc)
		// 状態を 1 つシフト（最古を捨て、現在を末尾へ）。
		for t := 0; t < km1-1; t++ {
			cs[c*km1+t] = cs[c*km1+t+1]
		}
		cs[c*km1+km1-1] = qkv[c]
	}

	// q/k/v に分割（各 nKh/nVh ヘッド × S）。
	q := conv[0:keyDim]
	k := conv[keyDim : 2*keyDim]
	vv := conv[2*keyDim : 2*keyDim+nVh*S]

	// q/k をヘッドごとに L2 正規化。
	qscale := float32(1.0 / math.Sqrt(float64(S)))
	for h := range nKh {
		l2NormInto(q[h*S:(h+1)*S], eps)
		l2NormInto(k[h*S:(h+1)*S], eps)
	}

	out := make([]float32, nVh*S)
	for h := range nVh {
		// nKh==nVh 前提（このモデルでは 16==16）。GQA 的共有が必要なら kh=h/(nVh/nKh)。
		kh := h
		if nKh != nVh {
			kh = h / (nVh / nKh)
		}
		qh := q[kh*S : (kh+1)*S]
		kk := k[kh*S : (kh+1)*S]
		vh := vv[h*S : (h+1)*S]
		st := m.ssmState[L][h*S*S : (h+1)*S*S] // S[i,j] = st[i*S+j]

		// decay = exp(A_h * softplus(alpha_h + dt_h))
		g := lw.ssmA[h] * softplus(alpha[h]+lw.ssmDt[h])
		decay := float32(math.Exp(float64(g)))

		// S *= decay
		for idx := range st {
			st[idx] *= decay
		}
		// pred[j] = sum_i S[i,j]*k[i]; delta[j] = (v[j]-pred[j])*beta
		// S[i,j] += k[i]*delta[j]
		delta := make([]float32, S)
		for j := range S {
			var pred float32
			for i := range S {
				pred += st[i*S+j] * kk[i]
			}
			delta[j] = (vh[j] - pred) * beta[h]
		}
		for i := range S {
			ki := kk[i]
			row := st[i*S : i*S+S]
			for j := range S {
				row[j] += ki * delta[j]
			}
		}
		// o[j] = sum_i S[i,j]*(q[i]*qscale)
		oh := out[h*S : (h+1)*S]
		for i := range S {
			qi := qh[i] * qscale
			row := st[i*S : i*S+S]
			for j := range S {
				oh[j] += row[j] * qi
			}
		}
		// ゲート付き正規化: rmsNorm(o, ssmNorm) * silu(z_h)
		rmsNormInto(oh, oh, lw.ssmNorm, eps)
		zh := z[h*S : (h+1)*S]
		for j := range S {
			oh[j] *= silu(zh[j])
		}
	}

	return lw.ssmOut.MatVec(out)
}
