package tokenizer

import (
	"reflect"
	"strings"
	"testing"
)

// TestPreTokenize は手書き分割器が qwen35 の事前分割正規表現と同じ挙動を
// することを、代表ケースで確認する（モデルファイル不要）。
func TestPreTokenize(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"Hello", []string{"Hello"}},
		// 記号は直前のスペースを取り込む（rule 4 の " ?"）。
		{"Hello, world!", []string{"Hello", ",", " world", "!"}},
		// 短縮形（rule 1, 大文字小文字無視）。
		{"it's", []string{"it", "'s"}},
		{"I'll", []string{"I", "'ll"}},
		{"can'T", []string{"can", "'T"}},
		{"we're you've", []string{"we", "'re", " you", "'ve"}},
		// 数字は 1 文字ずつ（rule 3）。
		{"123", []string{"1", "2", "3"}},
		{"a1b", []string{"a", "1", "b"}},
		// 語頭の非文字 1 文字は語に付く（rule 2 の先頭オプション）。
		{" word", []string{" word"}},
		{"\tand", []string{"\tand"}},
		// 連続スペース: 最後の 1 個だけ次の語に残す（rule 6 の (?!\S)）。
		{"  leading", []string{" ", " leading"}},
		{"a   b", []string{"a", "  ", " b"}},
		// 末尾の空白はまとめて 1 チャンク（rule 6, テキスト終端）。
		{"a  ", []string{"a", "  "}},
		// 改行を含む空白列は最後の改行まで（rule 5）。
		{"a\n\nb", []string{"a", "\n\n", "b"}},
		{"foo \nbar", []string{"foo", " \n", "bar"}},
		// 記号列は後続の改行を取り込む（rule 4 の [\r\n]*）。
		{"!?\nx", []string{"!?\n", "x"}},
		{" !", []string{" !"}},
		// スペース+数字はスペース単独（rule 7）。
		{" 1", []string{" ", "1"}},
		// 日本語は文字として連結。
		{"こんにちは世界", []string{"こんにちは世界"}},
		{"テスト 123", []string{"テスト", " ", "1", "2", "3"}},
		// 絵文字は記号扱い（rule 4）。
		{"a 😀 b", []string{"a", " 😀", " b"}},
	}
	for _, c := range cases {
		got := preTokenize(c.in)
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("preTokenize(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

// TestPreTokenizeLossless は分割結果の連結が常に元テキストと一致する
// （文字を落とさない・重複しない）ことを確認する。
func TestPreTokenizeLossless(t *testing.T) {
	cases := []string{
		"Hello, world!  123 テスト'll it's",
		"  \n\t mixed \r\n whitespace \n",
		"symbols: !@#$%^&*() end",
		"日本語と English が mixed された文章です。改行\nもある。",
		"'''", "''s", "' s", "1'2",
	}
	for _, in := range cases {
		got := strings.Join(preTokenize(in), "")
		if got != in {
			t.Errorf("lossless violated:\n in =%q\n out=%q\n chunks=%q", in, got, preTokenize(in))
		}
	}
}

// TestGPT2BytesToUnicode は bytes→unicode 写像が全 256 バイトを重複なく
// 写す（可逆である）ことを確認する。
func TestGPT2BytesToUnicode(t *testing.T) {
	m := gpt2BytesToUnicode()
	if len(m) != 256 {
		t.Fatalf("len = %d, want 256", len(m))
	}
	seen := map[rune]bool{}
	for _, r := range m {
		if seen[r] {
			t.Fatalf("重複する対応先 rune: %q", r)
		}
		seen[r] = true
	}
	// 印字可能 ASCII はそのまま写る。
	if m['A'] != 'A' || m['!'] != '!' {
		t.Errorf("ASCII が恒等写像でない: A=%q !=%q", m['A'], m['!'])
	}
	// スペースは GPT-2 の 'Ġ' (U+0120) に写る。
	if m[' '] != 'Ġ' {
		t.Errorf("space => %q, want Ġ", m[' '])
	}
}
