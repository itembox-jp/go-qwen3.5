// Package tokenizer は Qwen（qwen35 pre）の GPT-2 形式 byte-level BPE トークナイザを実装する。
//
// 特徴:
//   - byte-level BPE: 入力を UTF-8 バイト列にし、各バイトを GPT-2 の bytes→unicode
//     可逆写像で「印字可能な unicode 文字」へ変換してから BPE する。
//   - 事前分割（pre-tokenize）: qwen35 の正規表現相当でテキストを語・数字・記号・空白へ分割。
//     Go の正規表現は先読み非対応のため手書きで等価実装する。
//   - 特殊トークン（<|im_start|> など, CONTROL/USER_DEFINED）は BPE せず単一 ID。
package tokenizer

import (
	"math"
	"sort"
	"strings"

	"go-qwen3.5/internal/gguf"
)

const (
	typeControl     = 3
	typeUserDefined = 4
)

type specialToken struct {
	str string
	id  int32
}

// Tokenizer は語彙と結合規則を保持する。
type Tokenizer struct {
	tokens    []string
	ids       map[string]int32
	mergeRank map[string]int
	specials  []specialToken

	byteToRune [256]rune     // GPT-2 bytes→unicode
	runeToByte map[rune]byte // 逆写像

	BOS, EOS, Pad int32
	AddBOS        bool
}

func metaInt(m map[string]any, key string) (int32, bool) {
	switch x := m[key].(type) {
	case uint32:
		return int32(x), true
	case int32:
		return x, true
	case uint64:
		return int32(x), true
	case int64:
		return int32(x), true
	default:
		return 0, false
	}
}

// New は GGUF メタデータからトークナイザを構築する。
func New(f *gguf.File) (*Tokenizer, error) {
	m := f.Metadata
	tokens, _ := m["tokenizer.ggml.tokens"].([]string)
	merges, _ := m["tokenizer.ggml.merges"].([]string)
	ttype, _ := m["tokenizer.ggml.token_type"].([]int32)

	t := &Tokenizer{
		tokens:     tokens,
		ids:        make(map[string]int32, len(tokens)),
		mergeRank:  make(map[string]int, len(merges)),
		runeToByte: make(map[rune]byte, 256),
	}
	for id, s := range tokens {
		if _, ok := t.ids[s]; !ok {
			t.ids[s] = int32(id)
		}
	}
	for rank, line := range merges {
		left, right, ok := strings.Cut(line, " ")
		if !ok {
			continue
		}
		key := left + "\x00" + right
		if _, exists := t.mergeRank[key]; !exists {
			t.mergeRank[key] = rank
		}
	}
	// GPT-2 bytes→unicode 写像。
	for b, r := range gpt2BytesToUnicode() {
		t.byteToRune[b] = r
		t.runeToByte[r] = b
	}
	// 特殊トークン（最長一致のため長い順）。
	for id, s := range tokens {
		if s == "" || id >= len(ttype) {
			continue
		}
		if tt := ttype[id]; tt == typeControl || tt == typeUserDefined {
			t.specials = append(t.specials, specialToken{s, int32(id)})
		}
	}
	sort.Slice(t.specials, func(i, j int) bool { return len(t.specials[i].str) > len(t.specials[j].str) })

	t.BOS, _ = metaInt(m, "tokenizer.ggml.bos_token_id")
	t.EOS, _ = metaInt(m, "tokenizer.ggml.eos_token_id")
	t.Pad, _ = metaInt(m, "tokenizer.ggml.padding_token_id")
	if v, ok := m["tokenizer.ggml.add_bos_token"].(bool); ok {
		t.AddBOS = v
	}
	return t, nil
}

// gpt2BytesToUnicode は GPT-2 の bytes→unicode 可逆写像を作る。
func gpt2BytesToUnicode() map[byte]rune {
	var bs []int
	add := func(lo, hi int) {
		for c := lo; c <= hi; c++ {
			bs = append(bs, c)
		}
	}
	add('!', '~')   // 33..126
	add(0xA1, 0xAC) // ¡..¬
	add(0xAE, 0xFF) // ®..ÿ
	inBs := map[int]bool{}
	for _, b := range bs {
		inBs[b] = true
	}
	cs := append([]int(nil), bs...)
	n := 0
	for b := range 256 {
		if !inBs[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	out := make(map[byte]rune, 256)
	for i := range bs {
		out[byte(bs[i])] = rune(cs[i])
	}
	return out
}

// Encode は文字列をトークン ID 列へ変換する。
func (t *Tokenizer) Encode(text string, addBOS bool) []int32 {
	out := make([]int32, 0, len(text)/3+2)
	if addBOS && t.AddBOS && t.BOS >= 0 {
		out = append(out, t.BOS)
	}
	for i, n := 0, len(text); i < n; {
		if sp := t.matchSpecial(text, i); sp != nil {
			out = append(out, sp.id)
			i += len(sp.str)
			continue
		}
		start := i
		for i < n && t.matchSpecial(text, i) == nil {
			i++
		}
		out = t.encodeOrdinary(out, text[start:i])
	}
	return out
}

func (t *Tokenizer) matchSpecial(text string, i int) *specialToken {
	rest := len(text) - i
	for k := range t.specials {
		sp := &t.specials[k]
		if len(sp.str) <= rest && text[i:i+len(sp.str)] == sp.str {
			return sp
		}
	}
	return nil
}

// encodeOrdinary は特殊トークンを含まないテキストを事前分割→byte-level BPE で符号化する。
func (t *Tokenizer) encodeOrdinary(out []int32, text string) []int32 {
	for _, chunk := range preTokenize(text) {
		// chunk の各バイトを GPT-2 unicode 文字へ。
		var sb strings.Builder
		for i := 0; i < len(chunk); i++ {
			sb.WriteRune(t.byteToRune[chunk[i]])
		}
		symbols := []rune(sb.String())
		syms := make([]string, len(symbols))
		for i, r := range symbols {
			syms[i] = string(r)
		}
		syms = t.mergeBPE(syms)
		for _, s := range syms {
			if id, ok := t.ids[s]; ok {
				out = append(out, id)
			}
			// 注: byte-level なので未知記号は理論上発生しない（全バイトが語彙にある）。
		}
	}
	return out
}

func (t *Tokenizer) mergeBPE(symbols []string) []string {
	for len(symbols) >= 2 {
		bestRank := math.MaxInt
		bestI := -1
		for i := 0; i+1 < len(symbols); i++ {
			if r, ok := t.mergeRank[symbols[i]+"\x00"+symbols[i+1]]; ok && r < bestRank {
				bestRank = r
				bestI = i
			}
		}
		if bestI < 0 {
			break
		}
		symbols[bestI] += symbols[bestI+1]
		symbols = append(symbols[:bestI+1], symbols[bestI+2:]...)
	}
	return symbols
}

// Decode はトークン ID 列を文字列へ復元する。
func (t *Tokenizer) Decode(ids []int32) string {
	var buf []byte
	for _, id := range ids {
		buf = t.appendPiece(buf, id)
	}
	return string(buf)
}

// Piece は単一 ID のトークン文字列（バイト復元済み）を返す。
func (t *Tokenizer) Piece(id int32) string {
	return string(t.appendPiece(nil, id))
}

// appendPiece はトークン ID の生バイト列を buf へ追記する。語彙の各文字は
// GPT-2 bytes→unicode 写像で符号化されているため、逆写像でバイトへ戻す。
// 範囲外 ID や写像にない文字（発生しないはず）は無視する。
func (t *Tokenizer) appendPiece(buf []byte, id int32) []byte {
	if id < 0 || int(id) >= len(t.tokens) {
		return buf
	}
	for _, r := range t.tokens[id] {
		if b, ok := t.runeToByte[r]; ok {
			buf = append(buf, b)
		}
	}
	return buf
}

// EncodeChat はユーザー発話を Qwen のチャット形式（ChatML）で包んで符号化する。
//
//	<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n
//
// think が false の場合は空の <think></think> を前置きして思考モードを抑止する
// （Qwen3.5 は思考モデルのため、既定では長い思考を展開してから答える）。
func (t *Tokenizer) EncodeChat(user string, think bool) []int32 {
	prompt := "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
	if !think {
		prompt += "<think>\n\n</think>\n\n"
	}
	return t.Encode(prompt, false)
}

// VocabSize は語彙数を返す。
func (t *Tokenizer) VocabSize() int { return len(t.tokens) }
