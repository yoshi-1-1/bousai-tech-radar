# bousai-tech-radar 要件定義書

## 1. 目的と背景
- 国内外（米国・欧州・中国・韓国・インド・日本）の主要テック・防災メディア20サイトから直近の防災テックニュースを自動収集し、リンク切れを厳格に除外したうえで、Gemini API（無料枠）で上位3本を選定・日本語140字以内に要約し、Discord Webhookへ通知するCLIツール。
- サーバーレス（GitHub Actions Cron または ローカル定期実行）かつ運用コストゼロで稼働させる。

## 2. 機能要件
1. **情報収集・フィード管理（`config/sources.json`）**
   - 20サイトのRSS/Atomフィードを外部JSONで管理する。
   - 記事の「タイトル」「URL」「公開日時（UTC正規化）」「概要文」を抽出する。
   - 対象期間はデフォルトで過去24時間以内（CLI引数 `--hours` で変更可能）。
2. **重複排除・リンク生存確認（最重要）**
   - トラッキングパラメータ（`utm_*` 等）を除去した正規化URLを `data/history.json` と照合し、過去通知済みの記事を除外する（べき等性の担保）。
   - キーワード一次フィルタ（防災、災害、救助、消防、山火事、洪水、地震、津波、ドローン、ロボット、衛星、緊急通信、および対応する英語キーワード）で候補を絞り込む。
   - `httpx` によるHTTP GETリクエストでリダイレクト（301/302）を最後まで追跡し、最終ステータスコードが `200 OK` であることを厳格に検証する。403/404/タイムアウト/空レスポンス/有料会員限定（ペイウォール）/ソフト404パターンは除外する。
3. **AIキュレーション＆X投稿文生成（`curator.py`）**
   - 生存確認済みの候補記事リストを1回のAPIコールで Gemini API（`google-genai` SDK使用）へ渡し、「防災実務・技術革新へのインパクト」が高い上位3本を選定・要約させる（Structured Outputs使用）。
   - X投稿フォーマット：
     - 1行目：キャッチーで具体的な技術見出し
     - 2〜3行目：「なぜ今これが重要か（現場のどの課題を解決するか）」を1〜2文で要約
     - 最終行：検証済みの一次ソースURL
   - 文字数制約：Xの仕様（URLは長さに関わらず半角23文字＝全角11.5文字換算）に基づき、全体が全角140文字（半角280カウント）以内に収まるよう検証・制御する。
4. **通知・CLIインターフェース（`main.py`, `notifier.py`）**
   - Discord Webhook（環境変数 `DISCORD_WEBHOOK_URL`）へ、スマホからワンタップでコピーしやすい形式で送信する。
   - CLIオプション：`--dry-run`, `--hours <int>`（デフォルト24）, `--limit <int>`（デフォルト3）。

## 3. 監視対象20メディア（無料閲覧可能な一次ソース中心）
- **米国（6）**: IEEE Spectrum, The Robot Report, SpaceNews, Ars Technica, TechCrunch, NASA Earth Observatory
- **欧州（4）**: ESA Earth Observation, Robohub, Tech.eu, The Register
- **中国（2）**: KrASIA, DroneXL
- **韓国（2）**: ETNews, ZDNET Korea
- **インド（1）**: Analytics India Magazine
- **日本（5）**: リスク対策.com, Science Portal (JST), ITmedia NEWS, ケータイ Watch (Impress), DRONE.jp

## 4. 品質・耐障害性基準
- Python 3.11+（`.venv`）
- `mypy --strict src/` エラー0
- `flake8 src/ tests/` エラー0
- `pytest` 全件パス
- 一部サイトのタイムアウト・403・パースエラーが発生してもプロセスを停止せず警告ログを出力して継続する。
