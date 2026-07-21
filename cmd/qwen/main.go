// Command qwen は go-qwen3.5 の CLI（Qwen3.5 をネイティブ Go で動かす検証用）。
//
//	qwen tokenize <model.gguf> <text>
//	qwen generate [--raw] <model.gguf> <prompt> [maxTokens] [temperature]
package main

import (
	"fmt"
	"os"
	"strconv"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "tokenize":
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "usage: qwen tokenize <model.gguf> <text>")
			os.Exit(2)
		}
		cmdTokenize(os.Args[2], os.Args[3])
	case "generate":
		chat := true
		think := true
		var pos []string
		for _, a := range os.Args[2:] {
			switch a {
			case "--raw":
				chat = false
			case "--no-think":
				think = false
			default:
				pos = append(pos, a)
			}
		}
		if len(pos) < 2 {
			fmt.Fprintln(os.Stderr, "usage: qwen generate [--raw] [--no-think] <model.gguf> <prompt> [maxTokens] [temperature]")
			os.Exit(2)
		}
		maxTok := 64
		if len(pos) >= 3 {
			n, err := strconv.Atoi(pos[2])
			if err != nil || n < 0 {
				fmt.Fprintf(os.Stderr, "error: maxTokens が不正: %q\n", pos[2])
				os.Exit(2)
			}
			maxTok = n
		}
		temp := float32(0.0)
		if len(pos) >= 4 {
			v, err := strconv.ParseFloat(pos[3], 32)
			if err != nil || v < 0 {
				fmt.Fprintf(os.Stderr, "error: temperature が不正: %q\n", pos[3])
				os.Exit(2)
			}
			temp = float32(v)
		}
		cmdGenerate(pos[0], pos[1], maxTok, temp, chat, think)
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: qwen <tokenize|generate> <model.gguf> [args]")
}

func fatal(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
