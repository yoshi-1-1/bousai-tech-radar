"""Unit tests for Gemini curator, X length validation, Discord notifier, and CLI pipeline."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel

from bousai_tech_radar.curator import (
    X_MAX_WEIGHTED_LENGTH,
    X_URL_WEIGHTED_LENGTH,
    count_x_weighted_length,
    curate_articles,
    trim_post_draft_to_x_limit,
)
from bousai_tech_radar.main import build_parser, load_dotenv_file, run_pipeline
from bousai_tech_radar.models import Article, PostDraft, ValidatedArticle
from bousai_tech_radar.notifier import format_discord_messages, send_discord_notifications
from bousai_tech_radar.storage import HistoryStore


def _make_validated(index: int) -> ValidatedArticle:
    art = Article(
        source_id=f"src_{index}",
        source_name=f"Media {index}",
        region="US" if index % 2 == 0 else "JP",
        language="en" if index % 2 == 0 else "ja",
        title=f"Disaster rescue drone system {index}",
        url=f"https://rss.example.com/r/{index}",
        normalized_url=f"https://rss.example.com/r/{index}",
        published_at=datetime(2026, 12, 10, 1, index, 0, tzinfo=timezone.utc),
        summary=f"Autonomous drone deploys emergency communications relay #{index}.",
        matched_keywords=["disaster", "drone"],
    )
    return ValidatedArticle(
        article=art,
        final_url=f"https://example.com/articles/very-long-canonical-path-for-item-{index}",
        http_status=200,
        page_title=art.title,
    )


class FakeGeminiClient:
    """Deterministic fake StructuredContentClient recording all calls."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        response_schema: type[BaseModel],
    ) -> str:
        self.calls.append(
            {
                "model": model,
                "schema": response_schema.__name__,
                "prompt": prompt,
            }
        )
        if not self._responses:
            raise AssertionError("Unexpected extra call to FakeGeminiClient")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_count_x_weighted_length_handles_cjk_ascii_emoji_and_urls() -> None:
    assert count_x_weighted_length("abc123") == 6
    assert count_x_weighted_length("防災テック") == 10
    assert count_x_weighted_length("🚨") == 2

    short_url = "https://a.co/1"
    long_url = "https://example.com/2026/12/10/" + ("very-long-segment-" * 6)
    assert count_x_weighted_length(short_url) == X_URL_WEIGHTED_LENGTH
    assert count_x_weighted_length(long_url) == X_URL_WEIGHTED_LENGTH

    post = f"【防災】テスト\n要約です。\n{long_url}"
    # 7 full-width(14) + \n(1) + 5 full-width(10) + \n(1) + url(23) = 49
    assert count_x_weighted_length(post) == 49


def test_trim_post_draft_to_x_limit_preserves_url_and_caps_weight() -> None:
    long_url = "https://example.com/articles/emergency-quadruped-robot-2026-underground-relay"
    draft = PostDraft(
        headline="【災害救助ロボ】" + ("非常に長い技術見出しテキスト" * 8),
        body="現場の通信途絶課題を解決する詳細な説明文。" * 15,
        url=long_url,
    )
    assert count_x_weighted_length(draft.render()) > X_MAX_WEIGHTED_LENGTH

    trimmed = trim_post_draft_to_x_limit(draft)
    assert trimmed.url == long_url
    assert count_x_weighted_length(trimmed.render()) <= X_MAX_WEIGHTED_LENGTH
    assert trimmed.render().endswith(long_url)


def test_curate_articles_single_call_and_url_integrity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    candidates = [_make_validated(0), _make_validated(1), _make_validated(2)]
    payload = json.dumps(
        {
            "items": [
                {
                    "article_index": 1,
                    "headline": "【緊急通信】自律ドローンが被災地に臨時基地局を展開",
                    "body": "通信途絶エリアで数分以内に連絡網を復旧し、初動救助を支援します。",
                },
                {
                    "article_index": 1,  # duplicate should be ignored
                    "headline": "重複エントリ",
                    "body": "無視されるべきです。",
                },
                {
                    "article_index": 99,  # out-of-range should be ignored
                    "headline": "範囲外エントリ",
                    "body": "無視されるべきです。",
                },
                {
                    "article_index": 0,
                    "headline": "【衛星観測】山火事の延焼をリアルタイム予測する新AI",
                    "body": "衛星データから延焼方向を早期予測し、避難判断の精度を高めます。",
                },
            ]
        },
        ensure_ascii=False,
    )
    fake = FakeGeminiClient([payload])

    drafts = curate_articles(candidates, limit=3, client=fake)
    assert len(fake.calls) == 1
    assert fake.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert len(drafts) == 2
    assert drafts[0].url == candidates[1].final_url
    assert drafts[1].url == candidates[0].final_url
    for draft in drafts:
        assert count_x_weighted_length(draft.render()) <= X_MAX_WEIGHTED_LENGTH


def test_curate_articles_retries_on_overflow_then_falls_back_to_trim() -> None:
    candidates = [_make_validated(0), _make_validated(1)]
    first_response = json.dumps(
        {
            "items": [
                {
                    "article_index": 0,
                    "headline": "【防災ロボ】" + ("長すぎる見出し説明文" * 10),
                    "body": "長すぎる本文要約です。" * 15,
                },
                {
                    "article_index": 1,
                    "headline": "【早期警報】" + ("超過見出しテキスト" * 10),
                    "body": "超過本文要約テキスト。" * 15,
                },
            ]
        },
        ensure_ascii=False,
    )
    # Retry fixes item 0 cleanly, but leaves item 1 still too long -> must safe-trim item 1
    retry_response = json.dumps(
        {
            "items": [
                {
                    "item_index": 0,
                    "headline": "【防災ロボ】地下現場で通信中継器を自動投下する4足ロボ",
                    "body": "通信途絶環境でも救助隊の遠隔指揮を維持できます。",
                },
                {
                    "item_index": 1,
                    "headline": "【早期警報】" + ("まだ長すぎる見出し" * 12),
                    "body": "まだ長すぎる本文。" * 15,
                },
            ]
        },
        ensure_ascii=False,
    )
    fake = FakeGeminiClient([first_response, retry_response])

    drafts = curate_articles(candidates, limit=2, client=fake)
    assert len(fake.calls) == 2
    assert fake.calls[0]["schema"] == "CuratedSelection"
    assert fake.calls[1]["schema"] == "ShortenedSelection"
    assert drafts[0].headline == "【防災ロボ】地下現場で通信中継器を自動投下する4足ロボ"
    for draft in drafts:
        assert count_x_weighted_length(draft.render()) <= X_MAX_WEIGHTED_LENGTH
        assert draft.url.startswith("https://example.com/articles/")


def test_curate_articles_handles_empty_candidates_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert curate_articles([], limit=3) == []

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        curate_articles([_make_validated(0)], limit=1)


def test_format_discord_messages_produces_copy_friendly_blocks() -> None:
    draft = PostDraft(
        headline="【防災ドローン】夜間捜索向けサーマル無人機を配備",
        body="視界不良下でも要救助者を迅速に発見できます。",
        url="https://example.com/thermal-drone",
    )
    ts = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
    messages = format_discord_messages([draft], run_at=ts)
    assert len(messages) == 2
    assert "Bousai Tech Radar" in messages[0]
    assert "2026-12-10 09:00 UTC" in messages[0]
    assert messages[1] == draft.render()


@pytest.mark.asyncio
async def test_send_discord_notifications_handles_429_and_sends_all() -> None:
    received: list[str] = []
    rate_limited_once = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal rate_limited_once
        body = json.loads(request.content.decode("utf-8"))
        if not rate_limited_once and len(received) == 1:
            rate_limited_once = True
            return httpx.Response(429, json={"retry_after": 0.01})
        received.append(body["content"])
        return httpx.Response(204)

    drafts = [
        PostDraft(
            headline="【見出し1】テスト記事1",
            body="要約1です。",
            url="https://example.com/1",
        ),
        PostDraft(
            headline="【見出し2】テスト記事2",
            body="要約2です。",
            url="https://example.com/2",
        ),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sent = await send_discord_notifications(
            "https://discord.com/api/webhooks/123/abc",
            drafts,
            inter_message_delay=0.0,
            client=client,
        )

    assert sent == 3  # 1 header + 2 standalone posts
    assert len(received) == 3
    assert received[1] == drafts[0].render()
    assert received[2] == drafts[1].render()


def test_cli_parser_and_dotenv_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args(["--dry-run", "--hours", "48", "--limit", "5"])
    assert args.dry_run is True
    assert args.hours == 48
    assert args.limit == 5

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nTEST_RADAR_KEY='secret-val'\nEXISTING_KEY=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_RADAR_KEY", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "from-env")
    load_dotenv_file(env_file)

    assert os.environ["TEST_RADAR_KEY"] == "secret-val"
    assert os.environ["EXISTING_KEY"] == "from-env"


@pytest.mark.asyncio
async def test_run_pipeline_dry_run_vs_live_persistence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(
        json.dumps(
            [
                {
                    "id": "src_0",
                    "name": "Media 0",
                    "region": "US",
                    "language": "en",
                    "url": "https://example.com/feed.xml",
                    "enabled": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    history_file = tmp_path / "history.json"
    history_file.write_text("[]", encoding="utf-8")

    validated_item = _make_validated(0)
    gemini_json = json.dumps(
        {
            "items": [
                {
                    "article_index": 0,
                    "headline": "【緊急通信】自律ドローンで通信網を即時復旧",
                    "body": "被災地の孤立解消に向けた実用試験が成功しました。",
                }
            ]
        },
        ensure_ascii=False,
    )

    with (
        patch(
            "bousai_tech_radar.main.fetch_all_articles",
            new=AsyncMock(return_value=[validated_item.article]),
        ),
        patch(
            "bousai_tech_radar.main.validate_articles",
            new=AsyncMock(return_value=[validated_item]),
        ),
        patch(
            "bousai_tech_radar.main.send_discord_notifications",
            new=AsyncMock(return_value=2),
        ) as mock_notify,
    ):
        # 1) Dry run: prints to stdout, does NOT notify or update history
        dry_drafts = await run_pipeline(
            sources_path=sources_file,
            history_path=history_file,
            hours=24,
            limit=3,
            dry_run=True,
            curator_client=FakeGeminiClient([gemini_json]),
        )
        assert len(dry_drafts) == 1
        captured = capsys.readouterr().out
        assert "DRY RUN" in captured
        assert validated_item.final_url in captured
        mock_notify.assert_not_awaited()
        assert HistoryStore(history_file).load() == set()

        # 2) Live run: notifies Discord and persists both final and original URLs
        live_drafts = await run_pipeline(
            sources_path=sources_file,
            history_path=history_file,
            hours=24,
            limit=3,
            dry_run=False,
            discord_webhook_url="https://discord.com/api/webhooks/123/abc",
            curator_client=FakeGeminiClient([gemini_json]),
        )
        assert len(live_drafts) == 1
        mock_notify.assert_awaited_once()
        saved = HistoryStore(history_file).load()
        assert validated_item.final_url in saved
        assert validated_item.article.normalized_url in saved
