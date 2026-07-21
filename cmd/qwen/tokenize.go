package main

import (
	"fmt"

	"go-qwen3.5/internal/gguf"
	"go-qwen3.5/internal/tokenizer"
)

// cmdTokenize は文字列をトークン化して表示し、ラウンドトリップを確認する。
func cmdTokenize(path, text string) {
	f, err := gguf.Open(path)
	fatal(err)
	defer f.Close()

	tok, err := tokenizer.New(f)
	fatal(err)

	ids := tok.Encode(text, true)
	fmt.Printf("input  : %q\n", text)
	fmt.Printf("tokens : %d\n", len(ids))
	fmt.Println("ids    :", ids)
	fmt.Println("pieces :")
	for _, id := range ids {
		fmt.Printf("   %7d  %q\n", id, tok.Piece(id))
	}
	dec := tok.Decode(ids)
	fmt.Printf("decoded: %q\n", dec)
	if dec == text {
		fmt.Println("round-trip: OK")
	} else {
		fmt.Println("round-trip: MISMATCH")
	}
}
