# bousai-tech-radar 進捗サマリー（PROGRESS）

最終更新: 2026-12-10  
現在のステータス: **Phase 1 & Phase 2 全機能実装・検証完了（ローカルGitコミット済み / GitHub push のみプロジェクト連携待ち）**

---

## 1. 実装完了状況

### 1.1 環境構築・設定・ワークフロー（完了）
- Python 3.12 仮想環境（`.venv`）および依存パッケージ（`httpx`, `feedparser`, `beautifulsoup4`, `pydantic>=2.0`, `google-genai`, `pytest`, `pytest-asyncio`, `mypy`, `flake8`, `types-beautifulsoup4`）
- `pyproject.toml`, `.flake8`, `.gitignore`, `.env.example`, `data/history.json`, `docs/requirements.md`, `README.md`
- `.github/workflows/radar.yml`（毎日 22:00 UTC / 07:00 JST 実行の Cron ＆ `workflow_dispatch` 手動実行、`data/history.json` キャッシュ対応）

### 1.2 Phase 1: 20メディアRSS収集・重複排除・リンク検証（完了）
- `config/sources.json`: 全20メディア（US: 6 / EU: 4 / CN: 2 / KR: 2 / IN: 1 / JP: 5）すべて無料閲覧可能・RSS＆記事ページ 200 OK 疎通確認済み（有料会員制・403ブロックの4サイト：日経クロステック / MIT Technology Review / Sifted / Urgent Communications を、DRONE.jp / Ars Technica / Tech.eu / The Robot Report に差し替え済み）
- `src/bousai_tech_radar/models.py`: Pydantic v2 データモデル（`FeedSource`, `Article`, `ValidationResult`, `ValidatedArticle`, `PostDraft`）
- `src/bousai_tech_radar/storage.py`: `normalize_url()` / `HistoryStore`
- `src/bousai_tech_radar/fetcher.py`: 非同期RSS並列取得・XML自動補正・UTC正規化・日英韓中キーワードフィルタ・耐障害性
- `src/bousai_tech_radar/validator.py`: HTTP GET リダイレクト完全追跡・200 OK・ソフト404/ボット/ペイウォール除外・リダイレクト後重複排除

### 1.3 Phase 2: AIキュレーション・Discord通知・CLI（完了）
- `src/bousai_tech_radar/curator.py`:
  - `google-genai` SDK + Structured Outputs（`CuratedSelection`）による1回APIコールでの上位選定・日本語要約
  - `article_index` 参照方式により検証済み `final_url` の完全性を保証
  - X仕様（URLは半角23文字換算、全体280カウント＝全角140文字以内）の文字数検証 `count_x_weighted_length()`
  - 超過時の自動短縮リトライ（`ShortenedSelection`）＋最終安全トリミング `trim_post_draft_to_x_limit()`
- `src/bousai_tech_radar/notifier.py`:
  - モバイル長押しワンタップコピーに最適化した1記事1メッセージ形式 `format_discord_messages()`
  - 429 レート制限リトライ対応の非同期 Webhook 送信 `send_discord_notifications()`
- `src/bousai_tech_radar/main.py`:
  - CLI オプション（`--dry-run`, `--hours`, `--limit`, `--sources`, `--history`, `--model`, `--verbose`）
  - `.env` 自動読み込み、`fetch → validate → curate → (notify & history save)` パイプライン統合

---

## 2. テスト・品質チェック結果

| チェック項目 | コマンド | 結果 |
| :--- | :--- | :--- |
| 型チェック | `.venv/bin/mypy --strict src/` | **PASS**（0 errors / 8 source files） |
| リント | `.venv/bin/flake8 src/ tests/` | **PASS**（0 errors） |
| 単体テスト | `.venv/bin/pytest -v` | **PASS**（29/29 passed） |
| CLI確認 | `.venv/bin/bousai-tech-radar --help` | **PASS** |
| 実20サイトE2Eドライラン | `run_pipeline(dry_run=True)` | **PASS**（履歴未更新を確認） |

---

## 3. 残作業（運用開始に向けた最終ステップ）

1. **実キーでの本番前ドライラン確認**:
   ```bash
   cd /home/antigravity/bousai-tech-radar
   cp .env.example .env
   # .env に GEMINI_API_KEY と DISCORD_WEBHOOK_URL を設定
   source .venv/bin/activate
   bousai-tech-radar --dry-run --hours 24 --limit 3
   ```
2. **GitHub リポジトリ（`yoshi-1-1/bousai-tech-radar`）への push**:
   - Antigravity の **Project** に `yoshi-1-1/bousai-tech-radar` を追加した環境（または認証済みローカル環境）で `git push -u origin main` を実行
   - GitHub Actions 定期実行を使う場合、リポジトリ Secrets に `GEMINI_API_KEY` / `DISCORD_WEBHOOK_URL` を登録
