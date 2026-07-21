package main

import (
	"fmt"
	"os"
	"time"

	"go-qwen3.5/internal/gguf"
	"go-qwen3.5/internal/model"
	"go-qwen3.5/internal/tokenizer"
)

// cmdGenerate はプロンプトからテキストを生成する。
func cmdGenerate(path, prompt string, maxTokens int, temp float32, chat, think bool) {
	f, err := gguf.Open(path)
	fatal(err)
	defer f.Close()

	tok, err := tokenizer.New(f)
	fatal(err)

	fmt.Fprintln(os.Stderr, "モデル読み込み中...")
	m, err := model.Load(f)
	fatal(err)

	sampler := &model.Sampler{Temperature: temp, TopK: 64, TopP: 0.95}

	var ids []int32
	if chat {
		ids = tok.EncodeChat(prompt, think)
	} else {
		ids = tok.Encode(prompt, true)
	}
	fmt.Fprintf(os.Stderr, "プロンプト %d トークン（chat=%v, think=%v）, 生成中...\n\n", len(ids), chat, think)

	if chat {
		fmt.Printf("%s\n", prompt)
	} else {
		fmt.Print(prompt)
	}

	if len(ids) == 0 {
		fatal(fmt.Errorf("プロンプトが空"))
	}

	start := time.Now()
	// プロンプト消化: 最後のトークンだけロジットが必要なので、
	// それ以外は lm_head を省く Prefill で処理する。
	for _, id := range ids[:len(ids)-1] {
		m.Prefill(int(id))
	}
	logits := m.Forward(int(ids[len(ids)-1]))
	prefill := time.Since(start)
	genStart := time.Now()

	generated := 0
	for generated < maxTokens {
		next := sampler.Sample(logits)
		if int32(next) == tok.EOS {
			break
		}
		fmt.Print(tok.Piece(int32(next)))
		logits = m.Forward(next)
		generated++
	}

	elapsed := time.Since(genStart)
	fmt.Fprintf(os.Stderr, "\n\n[prefill %d トークン %.2fs | 生成 %d トークン %.2fs, %.2f tok/s]\n",
		len(ids), prefill.Seconds(),
		generated, elapsed.Seconds(), float64(generated)/elapsed.Seconds())
}
