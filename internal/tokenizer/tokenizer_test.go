package tokenizer

import (
	"os"
	"testing"

	"go-qwen3.5/internal/gguf"
)

const modelPath = "../../Qwen3.5-0.8B-Q8_0.gguf"

func loadTok(t *testing.T) *Tokenizer {
	t.Helper()
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("モデルファイルが無いため skip: %s", modelPath)
	}
	f, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	tok, err := New(f)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestRoundTrip(t *testing.T) {
	tok := loadTok(t)
	cases := []string{
		"Hello, world!",
		"What is the capital of France?",
		"こんにちは世界 123",
		"tab\tand\nnewline",
		"  leading   spaces",
		"絵文字 😀 mixed テキスト",
		"",
	}
	for _, in := range cases {
		ids := tok.Encode(in, false)
		got := tok.Decode(ids)
		if got != in {
			t.Errorf("round-trip mismatch:\n in =%q\n out=%q\n ids=%v", in, got, ids)
		}
	}
}

func TestSpecialTokens(t *testing.T) {
	tok := loadTok(t)
	// <|im_start|> / <|im_end|> は単一の特殊トークンになる。
	ids := tok.Encode("<|im_start|>user", false)
	if len(ids) < 2 {
		t.Fatalf("unexpected: %v", ids)
	}
	if tok.Piece(ids[0]) != "<|im_start|>" {
		t.Errorf("first piece = %q, want <|im_start|>", tok.Piece(ids[0]))
	}
}

func TestDigitsSplit(t *testing.T) {
	tok := loadTok(t)
	// qwen35 pre-tokenize は数字を1文字ずつに分ける（\p{N}）。
	ids := tok.Encode("123", false)
	if len(ids) != 3 {
		t.Errorf("\"123\" => %d tokens, want 3 (digit-wise)", len(ids))
	}
}
