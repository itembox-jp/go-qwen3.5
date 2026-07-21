package tokenizer

import "unicode"

// preTokenize は qwen35 の事前分割正規表現に相当する手書き分割を行う。
//
// 正規表現（参考, llama.cpp の LLAMA_VOCAB_PRE_TYPE_QWEN35）:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)
//	| [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//	| \p{N}
//	|  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//	| \s*[\r\n]+
//	| \s+(?!\S)
//	| \s+
//
// Go の正規表現は先読み (?!\S) を扱えないため、各選択肢を優先順に手で適用する。
func preTokenize(text string) []string {
	R := []rune(text)
	n := len(R)
	var chunks []string
	emit := func(a, b int) { chunks = append(chunks, string(R[a:b])) }

	for i := 0; i < n; {
		l := tokenLen(R, i, n)
		emit(i, i+l)
		i += l
	}
	return chunks
}

// tokenLen は位置 i から始まる1チャンクの rune 長を返す（必ず 1 以上）。
func tokenLen(R []rune, i, n int) int {
	r := R[i]

	// rule 1: 短縮形 's 't 're 've 'm 'll 'd（大文字小文字無視）
	if r == '\'' && i+1 < n {
		if l := contractionLen(R, i, n); l > 0 {
			return l
		}
	}

	// rule 2: [^\r\n\p{L}\p{N}]? [\p{L}\p{M}]+
	if isLetterM(r) {
		j := i + 1
		for j < n && isLetterM(R[j]) {
			j++
		}
		return j - i
	}
	if !isNL(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
		// 先頭1文字オプション + 後続に文字が必要
		if i+1 < n && isLetterM(R[i+1]) {
			j := i + 1
			for j < n && isLetterM(R[j]) {
				j++
			}
			return j - i
		}
	}

	// rule 3: \p{N}（数字1文字）
	if unicode.IsNumber(r) {
		return 1
	}

	// rule 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
	{
		j := i
		if r == ' ' && i+1 < n && isPunctSym(R[i+1]) {
			j = i + 1 // 先頭スペースを記号列に付ける
		}
		if j < n && isPunctSym(R[j]) {
			k := j + 1
			for k < n && isPunctSym(R[k]) {
				k++
			}
			for k < n && isNL(R[k]) {
				k++
			}
			return k - i
		}
	}

	// rule 5/6/7: 空白
	if unicode.IsSpace(r) {
		k := i + 1
		for k < n && unicode.IsSpace(R[k]) {
			k++
		}
		// rule 5: 改行を含むなら最後の改行まで
		lastNL := -1
		for x := i; x < k; x++ {
			if isNL(R[x]) {
				lastNL = x
			}
		}
		if lastNL >= 0 {
			return lastNL + 1 - i
		}
		// rule 6: \s+(?!\S) — 末尾（テキスト終端）なら全部
		if k == n {
			return k - i
		}
		// 後続が非空白: 末尾の空白1個を残して返す（残りは次反復で rule2/4/7 が処理）
		if k-1 > i {
			return k - 1 - i
		}
		// rule 7: 単一空白
		return 1
	}

	// フォールバック（理論上到達しない）: 1 文字。
	return 1
}

func contractionLen(R []rune, i, n int) int {
	low := func(r rune) rune { return unicode.ToLower(r) }
	c1 := low(R[i+1])
	switch c1 {
	case 's', 't', 'm', 'd':
		return 2
	case 'r':
		if i+2 < n && low(R[i+2]) == 'e' {
			return 3
		}
	case 'v':
		if i+2 < n && low(R[i+2]) == 'e' {
			return 3
		}
	case 'l':
		if i+2 < n && low(R[i+2]) == 'l' {
			return 3
		}
	}
	return 0
}

func isNL(r rune) bool { return r == '\r' || r == '\n' }

func isLetterM(r rune) bool { return unicode.IsLetter(r) || unicode.Is(unicode.M, r) }

// isPunctSym は [^\s\p{L}\p{M}\p{N}]（空白・文字・マーク・数字以外）。
func isPunctSym(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.Is(unicode.M, r) && !unicode.IsNumber(r)
}
