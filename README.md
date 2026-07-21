# go-qwen3.5

**English** | [日本語](#日本語)

A **pure-Go (standard library only)** reimplementation that runs Alibaba's **Qwen3.5 (0.8B)** from a GGUF file — no `cgo`, no `llama.cpp` bindings, no ML framework. Built in the same spirit as its sibling project `go-gemma4`, but Qwen3.5 is **not a standard Transformer**: it is a **hybrid** of a state-space model (Gated DeltaNet) and full attention.

The forward pass is verified **token-for-token against `llama.cpp`**.

## Target model

The GGUF metadata identifies this as the `qwen35` architecture (the Qwen3-Next family of hybrid linear attention). Unlike a standard Transformer, **linear-attention (Gated DeltaNet / SSM) layers and full-attention layers are interleaved**. This 0.8B is the small *dense* member of the Qwen3.5 family (the flagship is a 397B MoE).

| Field | Value |
|---|---|
| Layers | 24 (period of 4: 3 linear-attn + 1 full-attn; full-attn at 3,7,11,15,19,23) |
| Embedding dim | 1024 |
| FFN intermediate | 3584 (SwiGLU) |
| Vocab | 248320 |
| Full attention | GQA: 8 query / 2 KV heads, head_dim 256 |
| Position encoding | partial RoPE (rot 64 / head_dim 256, base 1e7, MRoPE) |
| SSM | Gated DeltaNet: 16 heads × state 128, conv kernel 4 |
| Quantization | Q8_0 (some F32) |
| Embedding | tied with lm_head, no logit soft-cap |

### How it differs from a standard Transformer

1. **Hybrid architecture** — 18 linear-attention (Gated DeltaNet) layers + 6 full-attention layers (3:1 ratio).
2. **Gated DeltaNet (linear-attention layer)** — fused `wqkv` projects q/k/v; a separate `attn_gate` makes the output gate `z`; causal depthwise conv1d (kernel 4) + SiLU; L2-normalize q/k; an **autoregressive delta rule** updates a per-head `S[128×128]` state (decay → predict → delta → outer-product update → read out with q); gated norm `RMSNorm × SiLU(z)`; `ssm_out`. Generation (one token at a time) uses the simple recurrent delta rule.
3. **Gated full attention** — `attn_q` outputs query *and* gate fused; the attention output is multiplied by `sigmoid(gate)`. Q/K are RMSNorm'd (head_dim).
4. **Partial RoPE** — only the first 64 of 256 head dims are rotated. For text-only inference, MRoPE reduces to standard 1D RoPE.
5. **Tokenizer** — GPT-2 byte-level BPE (`qwen35` pre). Spaces are mapped via the GPT-2 bytes→unicode table. The pre-tokenizer regex is hand-coded because Go's RE2 has no lookahead.

## Layout

```
cmd/qwen/            CLI (tokenize / generate)
internal/gguf/       GGUF v3 parser + dequant (reused from go-gemma4)
internal/tokenizer/  GPT-2 byte-level BPE tokenizer (qwen35 pre)
internal/model/      qwen35 Config + forward pass (full attention + Gated DeltaNet)
```

## Usage

```sh
# Tokenize (with round-trip check)
go run ./cmd/qwen tokenize Qwen3.5-0.8B-Q8_0.gguf "Hello, world!"

# Generate (ChatML applied by default, greedy)
go run ./cmd/qwen generate Qwen3.5-0.8B-Q8_0.gguf "What is the capital of France?" 64 0

# Suppress thinking and answer directly (see "Thinking model" below)
go run ./cmd/qwen generate --no-think Qwen3.5-0.8B-Q8_0.gguf "What is the capital of Japan?" 48 0
#   => The capital of Japan is **Tokyo**.

# Raw prompt (no chat template)
go run ./cmd/qwen generate --raw Qwen3.5-0.8B-Q8_0.gguf "Once upon a time" 64 0.8

# Tests
go test ./...
```

> Runs at roughly **~6 tokens/sec (warm, CPU)** — faster than go-gemma4 in absolute terms because the model is only 0.8B. On CPU this is roughly ~7× slower than `llama.cpp`. Prompt digestion skips the lm_head matvec (`Prefill`), so it runs ~1.35× faster than decoding (~8.6 tok/s).

## Thinking model

Qwen3.5 is a **thinking model**: by default it writes a long chain of reasoning inside `<think> … </think>` before the final answer. If `maxTokens` is small, generation is cut off mid-thought and never reaches the answer (e.g. "Tokyo"). Either:

- pass `--no-think` (prepends an empty `<think></think>` to skip thinking and answer directly), or
- raise `maxTokens` so the thinking can complete.

This behavior is identical to `llama.cpp` — it is not a bug.

## Getting the model

The model file (~800 MB) is **not** included. Download the `Qwen3.5-0.8B-Q8_0.gguf` GGUF (e.g. from Hugging Face) and place it in this directory.

## Verification

On the same prompt, greedy output matches `llama.cpp` (which supports `qwen35`, CPU build) **token-for-token** (2026-06):

```
What is the capital of France?
<think>

</think>

The capital of France is **Paris**.

Located in the heart of the country, Paris is the …
```

Implemented from `llama.cpp`'s `src/models/qwen35.cpp` and `src/models/delta-net-base.cpp` (autoregressive delta rule `build_delta_net_autoregressive`), used only as a numerical reference (`llama.cpp` is not part of this repo).

## Companion article

A step-by-step Japanese technical book that reads this source code one piece at a time, including the SSM / Gated DeltaNet: <https://lab.itembox.jp/qwen35/>

## License

- **Code:** add your preferred license (`LICENSE`).
- **Model:** Qwen3.5 is Apache-2.0; weights are not redistributed here.

---

## 日本語

[English](#go-qwen35) | **日本語**

Alibaba の **Qwen3.5 (0.8B)** を、**Go の標準ライブラリだけ**で GGUF ファイルから動かす再実装です。`cgo` も `llama.cpp` バインディングも ML フレームワークも使いません。go-gemma4 と同じ方針ですが、Qwen3.5 は**標準的な Transformer ではなく**、状態空間モデル（Gated DeltaNet）とフル注意の**ハイブリッド**構成です。

順伝播は参照実装 `llama.cpp` と **トークン単位で一致**することを検証済みです。

## 対象モデル

GGUF メタデータより、本モデルは `qwen35` アーキテクチャ（Qwen3-Next 系のハイブリッド線形注意）。標準 Transformer と異なり、**線形注意（Gated DeltaNet / SSM）層とフル注意層が混在**します。本 0.8B は Qwen3.5 ファミリーの小型 *dense* 派生です（フラッグシップは 397B の MoE）。

| 項目 | 値 |
|---|---|
| レイヤ数 | 24（4層周期: 線形注意×3 + フル注意×1。フル注意は層 3,7,11,15,19,23）|
| 埋め込み次元 | 1024 |
| FFN 中間次元 | 3584（SwiGLU）|
| 語彙数 | 248320 |
| フル注意 | GQA: query 8 / KV 2 head, head_dim 256 |
| 位置エンコーディング | 部分 RoPE（rot 64 / head_dim 256, base 1e7, MRoPE）|
| SSM | Gated DeltaNet: 16 head × state 128, conv kernel 4 |
| 量子化 | Q8_0（一部 F32）|
| 埋め込み | lm_head と共有（tied）, logit softcap なし |

### 標準 Transformer と異なる点

1. **混在アーキテクチャ** — 線形注意（Gated DeltaNet）18層 + フル注意6層（3:1）。
2. **Gated DeltaNet（線形注意層）** — `wqkv` で q/k/v を融合射影、別射影 `attn_gate` でゲート `z` を作る。causal depthwise conv1d(kernel 4)+SiLU → q/k を L2 正規化 → **自己回帰デルタ則**でヘッドごとの状態 `S[128×128]` を更新（減衰→予測→デルタ→外積更新→q で読み出し）→ ゲート付き正規化 `RMSNorm × SiLU(z)` → `ssm_out`。生成（1トークンずつ）では再帰版デルタ則を使う。
3. **ゲート付きフル注意** — `attn_q` が query と gate を融合出力し、注意出力に `sigmoid(gate)` を掛ける。Q/K は RMSNorm（head_dim）。
4. **部分 RoPE** — head_dim 256 のうち先頭 64 次元のみ回転。テキストのみなら MRoPE は標準 1次元 RoPE と一致。
5. **トークナイザ** — GPT-2 形式 byte-level BPE（`qwen35` pre）。空白は GPT-2 の bytes→unicode 写像で表現。事前分割の正規表現は Go の正規表現が先読み非対応のため手書き。

## ディレクトリ構成

```
cmd/qwen/            CLI（tokenize / generate）
internal/gguf/       GGUF v3 パーサ + 逆量子化（go-gemma4 から流用）
internal/tokenizer/  GPT-2 byte-level BPE トークナイザ（qwen35 pre）
internal/model/      qwen35 の Config と順伝播（フル注意 + Gated DeltaNet）
```

## 使い方

```sh
# トークン化（ラウンドトリップ検証付き）
go run ./cmd/qwen tokenize Qwen3.5-0.8B-Q8_0.gguf "Hello, world!"

# テキスト生成（既定でチャット形式 ChatML を適用, greedy）
go run ./cmd/qwen generate Qwen3.5-0.8B-Q8_0.gguf "What is the capital of France?" 64 0

# 思考モードを抑止して直接答えさせる（下記「思考モデルについて」）
go run ./cmd/qwen generate --no-think Qwen3.5-0.8B-Q8_0.gguf "日本の首都はなんですか？" 48 0
#   => 日本の首都は**東京**です。

# 素のプロンプト（テンプレート無効）
go run ./cmd/qwen generate --raw Qwen3.5-0.8B-Q8_0.gguf "Once upon a time" 64 0.8

# テスト
go test ./...
```

> **ウォームで約6 tok/s（CPU）**。モデルが 0.8B と小さいため絶対値は go-gemma4 より速い。CPU では `llama.cpp` の約7分の1の速度。プロンプト消化は lm_head の行列積を省く `Prefill` により、生成より約1.35倍速い（約8.6 tok/s）。

## 思考モデルについて

Qwen3.5 は**思考（thinking）モデル**で、既定では `<think> … </think>` の中で長い推論を展開してから最終回答を出します。そのため `maxTokens` が小さいと思考の途中で打ち切られ、答え（例: 東京）に到達しないことがあります。対処は次のいずれか。

- `--no-think` を付ける（空の `<think></think>` を前置きして思考を抑止し、直接回答させる）。
- `maxTokens` を十分大きくして思考の完了まで生成する。

この挙動は参照実装 `llama.cpp` と同一で、実装の不具合ではありません。

## モデルの入手

モデルファイル（約800MB）は含まれていません。`Qwen3.5-0.8B-Q8_0.gguf` を Hugging Face 等から入手し、本ディレクトリに置いてください。

## 検証

同一プロンプトで、`llama.cpp`（`qwen35` 対応, CPU ビルド）と greedy 出力が **完全一致**することを確認済み（2026-06）。

```
What is the capital of France?
<think>

</think>

The capital of France is **Paris**.

Located in the heart of the country, Paris is the …
```

実装の根拠は `llama.cpp` の `src/models/qwen35.cpp` と `src/models/delta-net-base.cpp`（自己回帰デルタ則 `build_delta_net_autoregressive`）。数値検証の参照としてのみ使用（`llama.cpp` 本体は本リポジトリに含めません）。

## 連載解説

本ソースコードを1か所ずつ（SSM / Gated DeltaNet を含めて）読み解く日本語の技術書: <https://lab.itembox.jp/qwen35/>

## ライセンス

- **コード:** 任意のライセンスを追加してください（`LICENSE`）。
- **モデル:** Qwen3.5 は Apache-2.0。重みは本リポジトリでは再配布しません。
