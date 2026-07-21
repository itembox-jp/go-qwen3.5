// Package gguf は GGUF v3 フォーマット（llama.cpp 系のモデルファイル形式）を
// 純粋な標準ライブラリのみで読み込むためのパーサを提供する。
//
// 教育目的のため、仕様の各フィールドがコード上のどこに対応するかが
// 追えるようにコメントを多めにしている。
//
// GGUF ファイルのレイアウト（v3, リトルエンディアン）:
//
//	[ヘッダ]
//	  magic            : "GGUF" (4 byte)
//	  version          : uint32 (=3)
//	  tensor_count     : uint64
//	  metadata_kv_count: uint64
//	[メタデータ KV] metadata_kv_count 個
//	  key   : gguf string (uint64 長 + UTF-8 bytes)
//	  type  : uint32 (ValueType)
//	  value : type に応じた値
//	[テンソル情報] tensor_count 個
//	  name    : gguf string
//	  n_dims  : uint32
//	  dims    : uint64 × n_dims
//	  type    : uint32 (GGMLType)
//	  offset  : uint64（データ領域先頭からの相対オフセット）
//	[パディング] alignment 境界まで
//	[テンソルデータ] 各テンソルの生バイト列
package gguf

// ValueType はメタデータ値の型タグ（GGUF 仕様 gguf_metadata_value_type）。
type ValueType uint32

const (
	TypeUint8   ValueType = 0
	TypeInt8    ValueType = 1
	TypeUint16  ValueType = 2
	TypeInt16   ValueType = 3
	TypeUint32  ValueType = 4
	TypeInt32   ValueType = 5
	TypeFloat32 ValueType = 6
	TypeBool    ValueType = 7
	TypeString  ValueType = 8
	TypeArray   ValueType = 9
	TypeUint64  ValueType = 10
	TypeInt64   ValueType = 11
	TypeFloat64 ValueType = 12
)

// GGMLType はテンソルデータの量子化・データ型（ggml_type）。
// ここでは本プロジェクトで登場するものを中心に定義している。
type GGMLType uint32

const (
	GGMLTypeF32  GGMLType = 0
	GGMLTypeF16  GGMLType = 1
	GGMLTypeQ4_0 GGMLType = 2
	GGMLTypeQ4_1 GGMLType = 3
	GGMLTypeQ5_0 GGMLType = 6
	GGMLTypeQ5_1 GGMLType = 7
	GGMLTypeQ8_0 GGMLType = 8
	GGMLTypeQ8_1 GGMLType = 9
	GGMLTypeQ2_K GGMLType = 10
	GGMLTypeQ3_K GGMLType = 11
	GGMLTypeQ4_K GGMLType = 12
	GGMLTypeQ5_K GGMLType = 13
	GGMLTypeQ6_K GGMLType = 14
	GGMLTypeQ8_K GGMLType = 15
	GGMLTypeBF16 GGMLType = 30
)

// typeName はデバッグ表示用の名前。
var typeName = map[GGMLType]string{
	GGMLTypeF32:  "F32",
	GGMLTypeF16:  "F16",
	GGMLTypeQ4_0: "Q4_0",
	GGMLTypeQ4_1: "Q4_1",
	GGMLTypeQ5_0: "Q5_0",
	GGMLTypeQ5_1: "Q5_1",
	GGMLTypeQ8_0: "Q8_0",
	GGMLTypeQ8_1: "Q8_1",
	GGMLTypeQ2_K: "Q2_K",
	GGMLTypeQ3_K: "Q3_K",
	GGMLTypeQ4_K: "Q4_K",
	GGMLTypeQ5_K: "Q5_K",
	GGMLTypeQ6_K: "Q6_K",
	GGMLTypeQ8_K: "Q8_K",
	GGMLTypeBF16: "BF16",
}

// String は GGMLType の名前を返す。
func (t GGMLType) String() string {
	if n, ok := typeName[t]; ok {
		return n
	}
	return "UNKNOWN"
}

// blockTrait は量子化ブロックの「1ブロックあたりの要素数」と
// 「1ブロックあたりのバイト数」を表す。逆量子化やサイズ計算に使う。
type blockTrait struct {
	blockSize int // 1ブロックが表現する要素数
	typeSize  int // 1ブロックのバイト数
}

// blockTraits は各 GGMLType のブロック特性。
// 例: Q8_0 は 32 要素を「fp16 scale(2) + int8×32(32) = 34 byte」で表す。
var blockTraits = map[GGMLType]blockTrait{
	GGMLTypeF32:  {1, 4},
	GGMLTypeF16:  {1, 2},
	GGMLTypeBF16: {1, 2},
	GGMLTypeQ8_0: {32, 34},
}

// Tensor は 1 つのテンソルのメタ情報（データ本体は遅延読み込み）。
type Tensor struct {
	Name   string
	Dims   []uint64 // GGUF は次元を「最内側次元が先頭」の順で格納する
	Type   GGMLType
	Offset uint64 // データ領域先頭からの相対バイトオフセット
}

// ElemCount はテンソルの総要素数を返す。
func (t *Tensor) ElemCount() uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// byteSize はテンソルデータの生バイト数を返す。
func (t *Tensor) byteSize() (uint64, bool) {
	tr, ok := blockTraits[t.Type]
	if !ok {
		return 0, false
	}
	n := t.ElemCount()
	return n / uint64(tr.blockSize) * uint64(tr.typeSize), true
}
