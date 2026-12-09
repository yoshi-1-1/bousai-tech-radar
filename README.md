# bousai-tech-radar

国内外（米国・欧州・中国・韓国・インド・日本）の主要テック・防災メディア20サイトから直近の防災テックニュースを自動収集し、厳格なリンク生存確認・重複排除のうえ、Gemini API（無料枠）で上位3本を選定・日本語140字以内に要約してDiscord Webhookへ通知するCLIツールです。

## 特徴
- **20メディア非同期収集（`fetcher.py`）**: `httpx.AsyncClient` + `feedparser` により20サイトのRSS/Atom/RDFを並列取得し、公開日時をUTC正規化。一部サイトのタイムアウトや403・パースエラー発生時も警告ログを出して処理を継続します。
- **重複排除＆べき等性（`storage.py`）**: `utm_*` 等のトラッキングパラメータやフラグメントを除去した正規化URLを `data/history.json` と照合し、過去通知済み記事を除外します。
- **厳格なリンク検証（`validator.py`）**: HTTP GETでリダイレクトを最後まで追跡し、最終ステータス `200 OK` かつ空レスポンス・ソフト404・ボットチャレンジ・有料会員限定（ペイウォール）でない記事のみを通過させます。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

## 品質チェック

```bash
mypy --strict src/
flake8 src/ tests/
pytest
```

## ディレクトリ構成

```text
bousai-tech-radar/
├── config/sources.json        # 監視対象20メディアRSS定義
├── data/history.json          # 通知済み正規化URL履歴（.gitignore対象）
├── docs/requirements.md       # 要件定義書
├── src/bousai_tech_radar/
│   ├── models.py              # Pydanticデータモデル
│   ├── storage.py             # URL正規化・重複排除・履歴永続化
│   ├── fetcher.py             # RSS非同期取得・UTC正規化・キーワード一次フィルタ
│   └── validator.py           # HTTP GETリダイレクト解決・200 OK/ソフト404/ペイウォール検証
└── tests/
    ├── test_fetcher.py
    └── test_validator.py
```
