# agy-hermes

Hermes Agent の主頭脳として `agy` (Google Antigravity CLI) 経由の Gemini モデル群を使うための、**ゼロ依存 Go 単一バイナリ + 極薄 Hermes プラグイン**。

## 特徴

- **Hermes ツール専用・カタログ自動追従**：`agy` 組み込みツールと独自ハーネスは空カスタムエージェント (`excludeDefaultComponents: true`, `tools: []`) ＋ `PreToolUse` Hook (`agy-hermes hook`) ＋ ACP permission ホワイトリストの3重防御で完全遮断。Hermes から毎ターン渡される `tools` スキーマをローカル Streamable-HTTP MCP へ透過変換するため、ツール追加・更新に無改修で追従します。
- **`hermes_batch` 自動バッチ処理**：複数の独立した Hermes ツール呼び出しを 1 回の MCP コールに束ね、`agy` の直列 Tier 2 クラウド安全審査を `N回 → 1回` に圧縮した上で、Hermes 側へは標準の並列 OpenAI `tool_calls` として展開します。
- **単一デーモン＋空エフェメラル `--gemini-dir`**：複数 Hermes プロセスが同一デーモンへ合流し、`agy acp` は常に 1 本のみ。起動ごとに空の一時 `--gemini-dir` を使うため過去会話が存在せず、auto-resume 課金暴走や SQLite 肥大化を構造的に防ぎます。
- **履歴再送と圧縮**：長い履歴は同じ ACP セッションへ 160 KiB 以下のテキストに分けて送信。途中の受領コードが一致しない場合は処理を止めます。分割ごとにモデル呼び出しが発生します。通常の続きは差分だけを送り、agy が圧縮したセッションも保持します。
- **コンテクスト上限**：`/v1/models` への通知は既定で 240,000 トークンが上限です。Hermes の自動圧縮は独立した設定です。agy だけに通常の圧縮を任せる場合は、他プロバイダへの影響を確認して Hermes の `compression.enabled` を `false` にしてください。
- **SSD 書込増幅ウォッチドッグ（Windows）**：`GetProcessIoCounters` で `agy.exe` の実書込量を監視し、異常スパイクを検知したらアイドル時に自動リサイクルします。Windows Job Object でゾンビ化も防止。

## キャッシュの維持と確認

既定のバッチ有効時は、起動時の MCP ツール一覧と順序を固定し、追加・変更ツールはセッションごとに差分だけ案内して `hermes_batch` 経由で使います。実行可否は毎回の Hermes の許可リストで判定します。履歴の編集や明示的な再試行では古い応答を再利用しません。

ローカルの `/healthz` でデーモン起動後の入力トークン数 `prompt_tokens` とそのうちの `cached_tokens`、分割再送で追加した中間リクエスト数 `replay_parts` を確認できます。入力には中間応答分も含みます。ヒット率は期間内のキャッシュ読込増分 ÷ 入力増分です。クォータ消費率とは異なります。

## ビルド & 自己診断

```powershell
go build -buildvcs=false -o agy-hermes.exe .
go test ./...
.\agy-hermes.exe doctor
```

## Hermes へのインストール（Windows）

バイナリを `~/.agy-hermes/bin/` へ配置し（Hermes のプラグインステージング時に 10MB バイナリを毎回コピー/ハッシュさせないため）、`plugin\agy_hermes` のみをリンクします：

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.agy-hermes\bin" | Out-Null
Copy-Item .\agy-hermes.exe "$env:USERPROFILE\.agy-hermes\bin\agy-hermes.exe"
$hermesHome = if ($env:HERMES_HOME) { $env:HERMES_HOME } else { "$env:LOCALAPPDATA\hermes" }
New-Item -ItemType Directory -Force "$hermesHome\plugins\model-providers" | Out-Null
cmd /c mklink /J "$hermesHome\plugins\model-providers\agy-hermes" "$(Resolve-Path .\plugin\agy_hermes)"
```

`$HERMES_HOME/config.yaml`:

```yaml
model:
  provider: "agy-hermes"
  default: "gemini-4-neon"
```

## 環境変数

| 変数 | デフォルト | 用途 |
|---|---|---|
| `HERMES_AGY_AUTH` | `oauth` | `oauth` または `api-key`（`GEMINI_API_KEY` 使用） |
| `AGY_HERMES_CONTEXT_CLAMP` | `240000` | 実効コンテクスト上限（`agy` の 256K クランプ手前） |
| `AGY_HERMES_BATCH` | `1` | `0` で `hermes_batch` 自動併設を無効化 |
| `AGY_HERMES_IO_WARN_MB_PER_MIN` | `500` | `agy.exe` の SSD 書込監視しきい値 (MB/min) |
| `AGY_HERMES_DISABLE_AUTO_UPDATE` | 未設定 | `1` で `AGY_CLI_DISABLE_AUTO_UPDATE=true` を付与 |
| `AGY_HERMES_BIN` | 自動探索 | `agy-hermes.exe` の明示パス |
| `HERMES_AGY_COMMAND` | 自動探索 | `agy` バイナリの明示パス |
| `HERMES_AGY_WIRE_LOG` | 未設定 | ACP wire ログ出力パス（ローカル専用） |

## デーモン停止

```powershell
.\agy-hermes.exe stop
```
