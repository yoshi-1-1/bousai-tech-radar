# bousai-tech-radar

国内外（米国・欧州・中国・韓国・インド・日本）の主要テック・防災メディア20サイトから直近の防災テックニュースを自動収集し、厳格なリンク生存確認・重複排除のうえ、Gemini API（無料枠）で上位3本を選定・日本語140字以内に要約してDiscord Webhookへ通知するCLIツールです。

## 特徴
- **20メディア非同期収集（`fetcher.py`）**: `httpx.AsyncClient` + `feedparser` により20サイトのRSS/Atom/RDFを並列取得し、公開日時をUTC正規化。一部サイトのタイムアウトや403・パースエラー発生時も警告ログを出して処理を継続します。
- **重複排除＆べき等性（`storage.py`）**: `utm_*` 等のトラッキングパラメータやフラグメントを除去した正規化URLを `data/history.json` と照合し、過去通知済み記事を除外します。
- **厳格なリンク検証（`validator.py`）**: HTTP GETでリダイレクトを最後まで追跡し、最終ステータス `200 OK` かつ空レスポンス・ソフト404・ボットチャレンジ・有料会員限定（ペイウォール）でない記事のみを通過させます。
- **AIキュレーション＆X 140字検証（`curator.py`）**: 生存確認済み候補記事を1回の Gemini API（`google-genai` SDK・Structured Outputs）コールで上位選定・要約。X仕様（URLは半角23文字換算、全体280カウント＝全角140文字以内）をPython側で厳格検証し、超過時は自動短縮リトライおよび安全トリミングを行います。
- **モバイルコピー最適化Discord通知（`notifier.py`）**: 1記事ずつ独立メッセージで送信するため、Discordモバイルで長押し→「テキストをコピー」のワンタップでそのままXへ貼り付け可能です。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# .env に GEMINI_API_KEY と DISCORD_WEBHOOK_URL を設定
```

## 使い方

```bash
# ドライラン（Discord送信・履歴保存を行わず標準出力へ表示）
bousai-tech-radar --dry-run

# 時間範囲（過去48時間）と選定件数（上位5件）を指定してドライラン
bousai-tech-radar --dry-run --hours 48 --limit 5

# 本番実行（Discord Webhookへ送信し、data/history.json へ履歴保存）
bousai-tech-radar

# Geminiモデルを明示的に上書きする場合
bousai-tech-radar --dry-run --model gemini-3.5-flash-lite
```

## GitHub Actions 定期実行（サーバーレス・コストゼロ）
`.github/workflows/radar.yml` により毎日 22:00 UTC（日本時間 07:00）に自動実行されます。リポジトリの **Settings → Secrets and variables → Actions** に以下を登録してください：
- Secrets: `GEMINI_API_KEY`, `DISCORD_WEBHOOK_URL`
- Variables（任意）: `GEMINI_MODEL`

## 品質チェック

```bash
mypy --strict src/
flake8 src/ tests/
pytest -v
```

## ディレクトリ構成

```text
bousai-tech-radar/
├── .github/workflows/radar.yml # GitHub Actions 定期実行ワークフロー
├── config/sources.json         # 監視対象20メディアRSS定義
├── data/history.json           # 通知済み正規化URL履歴（.gitignore対象）
├── docs/requirements.md        # 要件定義書
├── src/bousai_tech_radar/
│   ├── main.py                 # CLIエントリーポイント（--dry-run, --hours, --limit）
│   ├── models.py               # Pydanticデータモデル
│   ├── storage.py              # URL正規化・重複排除・履歴永続化
│   ├── fetcher.py              # RSS非同期取得・UTC正規化・キーワード一次フィルタ
│   ├── validator.py            # HTTP GETリダイレクト解決・200 OK/ソフト404/ペイウォール検証
│   ├── curator.py              # Gemini API連携・上位選定・X仕様140字検証
│   └── notifier.py             # Discord Webhook送信
└── tests/
    ├── test_fetcher.py
    ├── test_validator.py
    └── test_curator.py
```
