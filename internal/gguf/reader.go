package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"syscall"
)

const magic = "GGUF"

// File は読み込み済みの GGUF ファイルを表す。
// メタデータとテンソル情報はメモリ上に展開し、テンソルの生データ本体は
// mmap した領域をスライスとして参照する（8GB をヒープに載せないため）。
type File struct {
	Version    uint32
	Metadata   map[string]any     // メタデータ KV
	Tensors    map[string]*Tensor // 名前 → テンソル情報
	TensorList []*Tensor          // ファイル内出現順

	f          *os.File
	mmap       []byte // ファイル全体の mmap
	dataOffset uint64 // テンソルデータ領域の絶対オフセット
}

// br はメタデータ領域を順次読むための小さなバイナリリーダ。
// GGUF はリトルエンディアン。
type br struct {
	r   *bufio.Reader
	err error
}

func (b *br) read(n int) []byte {
	// エラー時もゼロ埋めの長さ n スライスを返し、呼び出し側
	// （binary.LittleEndian.Uint32 など）が範囲外アクセスで panic しないようにする。
	buf := make([]byte, n)
	if b.err != nil {
		return buf
	}
	if _, err := io.ReadFull(b.r, buf); err != nil {
		b.err = err
	}
	return buf
}

func (b *br) u32() uint32 { return binary.LittleEndian.Uint32(b.read(4)) }
func (b *br) u64() uint64 { return binary.LittleEndian.Uint64(b.read(8)) }

// gstr は gguf string（uint64 長 + UTF-8 バイト列）を読む。
func (b *br) gstr() string {
	n := b.u64()
	if b.err != nil {
		return ""
	}
	// 破損ファイルの巨大な長さ値で OOM しないよう上限を設ける。
	if n > 1<<31 {
		b.err = fmt.Errorf("gguf: 文字列長 %d が大きすぎる", n)
		return ""
	}
	return string(b.read(int(n)))
}

// Open は GGUF ファイルを開き、メタデータとテンソル情報を読み込む。
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}

	file := &File{
		Metadata: map[string]any{},
		Tensors:  map[string]*Tensor{},
		f:        f,
	}

	// バッファ付きリーダでヘッダ〜テンソル情報を順に読む。
	rd := bufio.NewReaderSize(f, 1<<20)
	b := &br{r: rd}

	// --- ヘッダ ---
	if got := string(b.read(4)); got != magic {
		f.Close()
		return nil, fmt.Errorf("gguf: 不正な magic %q", got)
	}
	file.Version = b.u32()
	if file.Version != 3 {
		f.Close()
		return nil, fmt.Errorf("gguf: 未対応のバージョン %d (3 のみ対応)", file.Version)
	}
	tensorCount := b.u64()
	kvCount := b.u64()
	if b.err != nil {
		f.Close()
		return nil, b.err
	}

	// --- メタデータ KV ---
	for range kvCount {
		key := b.gstr()
		vt := ValueType(b.u32())
		val := readValue(b, vt)
		if b.err != nil {
			f.Close()
			return nil, fmt.Errorf("gguf: メタデータ読み込み失敗 (key=%q): %w", key, b.err)
		}
		file.Metadata[key] = val
	}

	// --- テンソル情報 ---
	for i := range tensorCount {
		t := &Tensor{}
		t.Name = b.gstr()
		nd := b.u32()
		t.Dims = make([]uint64, nd)
		for j := range t.Dims {
			t.Dims[j] = b.u64()
		}
		t.Type = GGMLType(b.u32())
		t.Offset = b.u64()
		if b.err != nil {
			f.Close()
			return nil, fmt.Errorf("gguf: テンソル情報読み込み失敗 (#%d): %w", i, b.err)
		}
		file.Tensors[t.Name] = t
		file.TensorList = append(file.TensorList, t)
	}

	// --- データ領域の開始オフセットを計算 ---
	// テンソル情報直後の現在位置を求め、alignment 境界へ切り上げる。
	consumed, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		f.Close()
		return nil, err
	}
	// bufio が先読みした分を差し引いて実際の論理位置を得る。
	pos := uint64(consumed) - uint64(rd.Buffered())

	align := uint64(32)
	if a, ok := file.Metadata["general.alignment"].(uint32); ok && a > 0 {
		align = uint64(a)
	}
	if rem := pos % align; rem != 0 {
		pos += align - rem
	}
	file.dataOffset = pos

	// --- ファイル全体を mmap（読み取り専用） ---
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(fi.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("gguf: mmap 失敗: %w", err)
	}
	file.mmap = data

	return file, nil
}

// Close は mmap を解除しファイルを閉じる。
func (f *File) Close() error {
	if f.mmap != nil {
		syscall.Munmap(f.mmap)
		f.mmap = nil
	}
	return f.f.Close()
}

// readValue は型タグに応じてメタデータ値を読む。
// 配列は要素型に応じた Go のスライス（[]string, []float32, []int32 など）にする。
func readValue(b *br, vt ValueType) any {
	switch vt {
	case TypeUint8:
		return b.read(1)[0]
	case TypeInt8:
		return int8(b.read(1)[0])
	case TypeUint16:
		return binary.LittleEndian.Uint16(b.read(2))
	case TypeInt16:
		return int16(binary.LittleEndian.Uint16(b.read(2)))
	case TypeUint32:
		return b.u32()
	case TypeInt32:
		return int32(b.u32())
	case TypeFloat32:
		return math.Float32frombits(b.u32())
	case TypeBool:
		return b.read(1)[0] != 0
	case TypeString:
		return b.gstr()
	case TypeUint64:
		return b.u64()
	case TypeInt64:
		return int64(b.u64())
	case TypeFloat64:
		return math.Float64frombits(b.u64())
	case TypeArray:
		at := ValueType(b.u32())
		n := b.u64()
		return readArray(b, at, n)
	default:
		b.err = fmt.Errorf("gguf: 未知のメタデータ型 %d", vt)
		return nil
	}
}

// readArray は要素型 at の配列を n 個読む。代表的な型は専用スライスにして
// メモリ効率と利用側の扱いやすさを両立する。
func readArray(b *br, at ValueType, n uint64) any {
	// 破損ファイルの巨大な要素数で OOM しないよう上限を設ける。
	if n > 1<<31 {
		b.err = fmt.Errorf("gguf: 配列長 %d が大きすぎる", n)
		return nil
	}
	switch at {
	case TypeString:
		out := make([]string, n)
		for i := range out {
			out[i] = b.gstr()
		}
		return out
	case TypeFloat32:
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(b.u32())
		}
		return out
	case TypeInt32:
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(b.u32())
		}
		return out
	case TypeUint32:
		out := make([]uint32, n)
		for i := range out {
			out[i] = b.u32()
		}
		return out
	default:
		// その他は汎用 []any で読む。
		out := make([]any, n)
		for i := range out {
			out[i] = readValue(b, at)
		}
		return out
	}
}

// TensorRaw は名前でテンソルの生バイト列（mmap 上のスライス, コピーなし）と
// メタ情報を返す。量子化したまま行列演算するために使う。
func (f *File) TensorRaw(name string) ([]byte, *Tensor, error) {
	t, ok := f.Tensors[name]
	if !ok {
		return nil, nil, fmt.Errorf("gguf: テンソル %q が見つからない", name)
	}
	b, err := f.raw(t)
	return b, t, err
}

// raw はテンソルの生バイト列（mmap 上のスライス）を返す。コピーしない。
func (f *File) raw(t *Tensor) ([]byte, error) {
	size, ok := t.byteSize()
	if !ok {
		return nil, fmt.Errorf("gguf: テンソル %q の型 %s はサイズ計算未対応", t.Name, t.Type)
	}
	start := f.dataOffset + t.Offset
	end := start + size
	if end > uint64(len(f.mmap)) {
		return nil, fmt.Errorf("gguf: テンソル %q がファイル範囲外 (end=%d, size=%d)", t.Name, end, len(f.mmap))
	}
	return f.mmap[start:end], nil
}
