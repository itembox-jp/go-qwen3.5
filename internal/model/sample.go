package model

import (
	"math"
	"math/rand"
	"sort"
)

// Sampler はロジットから次トークンを選ぶ設定。
type Sampler struct {
	Temperature float32 // 0 なら greedy（argmax）
	TopK        int     // 0 なら無効
	TopP        float32 // 0 or 1 なら無効
	Rng         *rand.Rand
}

// Argmax はロジット最大の ID を返す。
func Argmax(logits []float32) int {
	bestIdx := 0
	bestVal := float32(math.Inf(-1))
	for i, v := range logits {
		if v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	return bestIdx
}

// Sample はロジットからトークンをサンプリングする。
func (s *Sampler) Sample(logits []float32) int {
	if s.Temperature <= 0 {
		return Argmax(logits)
	}

	type pair struct {
		id    int
		logit float32
	}
	cand := make([]pair, len(logits))
	for i, v := range logits {
		cand[i] = pair{i, v / s.Temperature}
	}
	// Top-K。
	if s.TopK > 0 && s.TopK < len(cand) {
		sort.Slice(cand, func(a, b int) bool { return cand[a].logit > cand[b].logit })
		cand = cand[:s.TopK]
	} else {
		sort.Slice(cand, func(a, b int) bool { return cand[a].logit > cand[b].logit })
	}

	// softmax。
	maxLogit := cand[0].logit
	var sum float64
	probs := make([]float64, len(cand))
	for i, c := range cand {
		p := math.Exp(float64(c.logit - maxLogit))
		probs[i] = p
		sum += p
	}
	for i := range probs {
		probs[i] /= sum
	}

	// Top-P（核サンプリング）。
	if s.TopP > 0 && s.TopP < 1 {
		var cum float64
		cut := len(probs)
		for i, p := range probs {
			cum += p
			if cum >= float64(s.TopP) {
				cut = i + 1
				break
			}
		}
		cand = cand[:cut]
		probs = probs[:cut]
		// 再正規化。
		var ns float64
		for _, p := range probs {
			ns += p
		}
		for i := range probs {
			probs[i] /= ns
		}
	}

	// 累積分布から抽選。
	r := s.rngFloat()
	var cum float64
	for i, p := range probs {
		cum += p
		if r <= cum {
			return cand[i].id
		}
	}
	return cand[len(cand)-1].id
}

func (s *Sampler) rngFloat() float64 {
	if s.Rng != nil {
		return s.Rng.Float64()
	}
	return rand.Float64()
}
