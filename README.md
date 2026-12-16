# agy-hermes

Hermes Agent の主頭脳として `agy` (Google Antigravity CLI) 経由の Gemini モデル群を使うための、**ゼロ依存 Go 単一バイナリ + 極薄 Hermes プラグイン**。

## 特徴

- **Hermes ツール専用・カタログ自動追従**：`agy` 組み込みツールと独自ハーネスは空カスタムエージェント (`excludeDefaultComponents: true`, `tools: []`) ＋ `PreToolUse` Hook (`agy-hermes hook`) ＋ ACP permission ホワイトリストの3重防御で完全遮断。Hermes から毎ターン渡される `tools` スキーマをローカル Streamable-HTTP MCP へ透過変換するため、ツール追加・更新に無改修で追従します。
- **`hermes_batch` 自動バッチ処理**：複数の独立した Hermes ツール呼び出しを 1 回の MCP コールに束ね、`agy` の直列 Tier 2 クラウド安全審査を `N回 → 1回` に圧縮した上で、Hermes 側へは標準の並列 OpenAI `tool_calls` として展開します。
- **単一デーモン＋空エフェメラル `--gemini-dir`**：複数 Hermes プロセスが同一デーモンへ合流し、`agy acp` は常に 1 本のみ。起動ごとに空の一時 `--gemini-dir` を使うため過去会話が存在せず、auto-resume 課金暴走や SQLite 肥大化を構造的に防ぎます。
- **コンテクストウィンドウ整合性**：`agy` の 1M 表示と 256K 強制圧縮クランプの乖離を防ぐため、デフォルト `240,000` にクランプして `/v1/models` へ通知。さらに無断圧縮（`used` 急落）や overflow エラーを検知すると上限を自動引き下げし、Hermes の自動圧縮へ繋ぎます。
- **SSD 書込増幅ウォッチドッグ（Windows）**：`GetProcessIoCounters` で `agy.exe` の実書込量を監視し、異常スパイクを検知したらアイドル時に自動リサイクルします。Windows Job Object でゾンビ化も防止。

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
