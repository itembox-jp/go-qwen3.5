// Package model は qwen35（Qwen3.5 / Qwen3-Next 系のハイブリッド構成）の
// モデル構成と順伝播を実装する。
//
// アーキテクチャ概要（Qwen3.5-0.8B）:
//   - 24 層。4 層周期で「線形注意(Gated DeltaNet)×3 + フル注意×1」を繰り返す
//     （フル注意は層 3,7,11,15,19,23）。
//   - フル注意層: ゲート付き注意（q 射影が query+gate を出力）、Q/K 正規化、
//     部分 RoPE（rotDim=64 / headDim=256, base 1e7）、GQA（query 8 / KV 2）。
//   - 線形注意層: Gated DeltaNet。wqkv で q/k/v を、別射影 z でゲートを作り、
//     causal depthwise conv1d(kernel=4)+SiLU、q/k を L2 正規化、自己回帰デルタ則で
//     状態 S[128×128]（16 ヘッド）を更新、RMSNorm×SiLU(z) でゲートして ssm_out。
//   - FFN は SwiGLU。埋め込みは lm_head と共有（tied）。logit softcap なし。
package model

import (
	"fmt"

	"go-qwen3.5/internal/gguf"
)

// Config は qwen35 のハイパーパラメータ（GGUF メタデータ由来）。
type Config struct {
	NumLayers  int     // block_count
	EmbedDim   int     // embedding_length
	FFNDim     int     // feed_forward_length
	NumHeads   int     // attention.head_count
	NumKVHeads int     // attention.head_count_kv
	HeadDim    int     // attention.key_length (= value_length)
	VocabSize  int     // token_embd の次元から
	ContextLen int     // context_length
	RMSEps     float32 // attention.layer_norm_rms_epsilon
	RopeBase   float32 // rope.freq_base
	RopeDim    int     // rope.dimension_count（部分 RoPE）

	FullAttnInterval int // full_attention_interval（4 周期。(i+1)%4==0 がフル注意）

	// SSM（Gated DeltaNet）
	SSMConvKernel int // ssm.conv_kernel (4)
	SSMNGroup     int // ssm.group_count   = num_k_heads (16)
	SSMDInner     int // ssm.inner_size    (2048)
	SSMDState     int // ssm.state_size    = head_dim (128)
	SSMDtRank     int // ssm.time_step_rank = num_v_heads (16)
}

func metaInt(m map[string]any, key string) (int, bool) {
	switch x := m[key].(type) {
	case uint32:
		return int(x), true
	case int32:
		return int(x), true
	case uint64:
		return int(x), true
	case int64:
		return int(x), true
	case uint16:
		return int(x), true
	default:
		return 0, false
	}
}

func metaF32(m map[string]any, key string) (float32, bool) {
	switch x := m[key].(type) {
	case float32:
		return x, true
	case float64:
		return float32(x), true
	default:
		return 0, false
	}
}

// LoadConfig は GGUF メタデータから Config を構築する。
func LoadConfig(f *gguf.File) (*Config, error) {
	m := f.Metadata
	const p = "qwen35."

	c := &Config{}
	var err error
	get := func(key string) int {
		if err != nil {
			return 0
		}
		v, ok := metaInt(m, p+key)
		if !ok {
			err = fmt.Errorf("config: 整数メタデータ %q が見つからない", p+key)
		}
		return v
	}

	c.NumLayers = get("block_count")
	c.EmbedDim = get("embedding_length")
	c.FFNDim = get("feed_forward_length")
	c.NumHeads = get("attention.head_count")
	c.NumKVHeads = get("attention.head_count_kv")
	c.HeadDim = get("attention.key_length")
	c.ContextLen = get("context_length")
	c.RopeDim = get("rope.dimension_count")
	c.SSMConvKernel = get("ssm.conv_kernel")
	c.SSMNGroup = get("ssm.group_count")
	c.SSMDInner = get("ssm.inner_size")
	c.SSMDState = get("ssm.state_size")
	c.SSMDtRank = get("ssm.time_step_rank")
	if err != nil {
		return nil, err
	}

	c.FullAttnInterval = 4
	if v, ok := metaInt(m, p+"full_attention_interval"); ok {
		c.FullAttnInterval = v
	}
	// RoPE 基数は間違った値で黙って劣化させないよう必須にする。
	if v, ok := metaF32(m, p+"rope.freq_base"); ok {
		c.RopeBase = v
	} else {
		return nil, fmt.Errorf("config: メタデータ %q が見つからない", p+"rope.freq_base")
	}
	// eps は欠落時に 0（除算不安定）にならないよう既定値を持つ。
	c.RMSEps = 1e-6
	if v, ok := metaF32(m, p+"attention.layer_norm_rms_epsilon"); ok {
		c.RMSEps = v
	}

	// 語彙数は token_embd の次元から得る（[embed, vocab]）。
	t, ok := f.Tensors["token_embd.weight"]
	if !ok || len(t.Dims) != 2 {
		return nil, fmt.Errorf("config: テンソル token_embd.weight が見つからない")
	}
	c.VocabSize = int(t.Dims[1])

	return c, nil
}

// SSMConvDim は conv1d のチャネル数（q|k|v 連結: key_dim×2 + value_dim）。
func (c *Config) SSMConvDim() int { return 2*c.SSMKeyDim() + c.SSMDInner }

// SSMKeyDim は q/k それぞれの総次元（= num_k_heads × state）。
func (c *Config) SSMKeyDim() int { return c.SSMNGroup * c.SSMDState }

// IsRecurrent は層 i が線形注意（Gated DeltaNet）層かを返す。
// (i+1) % FullAttnInterval != 0 が線形注意、== 0 がフル注意。
func (c *Config) IsRecurrent(layer int) bool {
	return (layer+1)%c.FullAttnInterval != 0
}
