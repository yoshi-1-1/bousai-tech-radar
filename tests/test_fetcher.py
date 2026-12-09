"""Unit tests for fetcher, storage, and config/sources.json."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from bousai_tech_radar.fetcher import (
    fetch_all_articles,
    load_sources,
    match_keywords,
    parse_feed_content,
    sanitize_xml,
)
from bousai_tech_radar.models import FeedSource
from bousai_tech_radar.storage import HistoryStore, normalize_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES_PATH = PROJECT_ROOT / "config" / "sources.json"


def _make_source(
    source_id: str = "test_src",
    name: str = "Test Media",
    region: str = "US",
    language: str = "en",
    url: str = "https://example.com/feed.xml",
) -> FeedSource:
    return FeedSource.model_validate(
        {
            "id": source_id,
            "name": name,
            "region": region,
            "language": language,
            "url": url,
            "enabled": True,
        }
    )


def test_sources_json_has_20_valid_media_with_expected_regions() -> None:
    sources = load_sources(SOURCES_PATH)
    assert len(sources) == 20
    assert len({s.id for s in sources}) == 20

    region_counts = Counter(s.region for s in sources)
    assert region_counts == {
        "US": 6,
        "EU": 4,
        "CN": 2,
        "KR": 2,
        "IN": 1,
        "JP": 5,
    }


def test_normalize_url_strips_tracking_and_fragments() -> None:
    raw = (
        "HTTPS://Example.COM:443/news/rescue-robot/"
        "?utm_source=rss&id=42&fbclid=abc123&page=2#section-1"
    )
    assert normalize_url(raw) == "https://example.com/news/rescue-robot?id=42&page=2"


def test_history_store_roundtrip_and_idempotency(tmp_path: Path) -> None:
    history_file = tmp_path / "data" / "history.json"
    store = HistoryStore(history_file)
    assert store.load() == set()

    added = store.add(
        [
            "https://example.com/article-1/?utm_source=twitter",
            "https://example.com/article-1#top",
            "https://example.com/article-2",
        ]
    )
    assert added == 2
    assert store.contains("https://example.com/article-1?utm_medium=rss")
    store.save()

    reloaded = HistoryStore(history_file)
    urls = reloaded.load()
    assert urls == {
        "https://example.com/article-1",
        "https://example.com/article-2",
    }


def test_history_store_handles_corrupt_json(tmp_path: Path) -> None:
    history_file = tmp_path / "history.json"
    history_file.write_text("{not valid json", encoding="utf-8")
    store = HistoryStore(history_file)
    assert store.load() == set()


def test_match_keywords_multilingual_and_boundaries() -> None:
    assert "earthquake" in match_keywords("New earthquake early warning system", "")
    assert "防災" in match_keywords("自治体が最新防災ドローンを導入", "")
    assert "ドローン" in match_keywords("自治体が最新防災ドローンを導入", "")
    assert "지진" in match_keywords("인공위성으로 지진 조기경보 강화", "")
    assert "防灾" in match_keywords("新一代防灾无人机投入救援", "")
    # Should not match unrelated English substrings
    assert match_keywords("Quarterly bakery earnings report", "Bread sales rose 3%") == []


def test_parse_feed_content_filters_time_and_keywords() -> None:
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Test Feed</title>
        <item>
          <title>Autonomous rescue robot enters collapsed tunnel</title>
          <link>https://example.com/rescue-robot?utm_source=rss</link>
          <pubDate>Wed, 09 Dec 2026 08:00:00 +0000</pubDate>
          <description>&lt;p&gt;Quadruped robot deploys mesh relay.&lt;/p&gt;</description>
        </item>
        <item>
          <title>Old wildfire drone story</title>
          <link>https://example.com/old-drone</link>
          <pubDate>Mon, 07 Dec 2026 08:00:00 +0000</pubDate>
          <description>Published 52 hours ago.</description>
        </item>
        <item>
          <title>Celebrity fashion gala highlights</title>
          <link>https://example.com/fashion</link>
          <pubDate>Wed, 09 Dec 2026 10:00:00 +0000</pubDate>
          <description>Red carpet updates.</description>
        </item>
      </channel>
    </rss>"""

    articles = parse_feed_content(_make_source(), rss_xml, now=now, hours=24)
    assert len(articles) == 1
    art = articles[0]
    assert art.title == "Autonomous rescue robot enters collapsed tunnel"
    assert art.normalized_url == "https://example.com/rescue-robot"
    assert art.published_at == datetime(2026, 12, 9, 8, 0, 0, tzinfo=timezone.utc)
    assert art.summary == "Quadruped robot deploys mesh relay."
    assert "robot" in art.matched_keywords


def test_parse_feed_content_repairs_malformed_xmlns_like_nasa() -> None:
    now = datetime(2026, 12, 9, 18, 0, 0, tzinfo=timezone.utc)
    malformed_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:apod="https://science.nasa.gov/apod/"'
        'xmlns:media="http://search.yahoo.com/mrss/">'
        "<channel><title>NASA EO</title>"
        "<item>"
        "<title>Satellite tracks wildfire plume across coast</title>"
        "<link>https://science.nasa.gov/wildfire-plume/</link>"
        "<pubDate>Wed, 09 Dec 2026 16:00:00 +0000</pubDate>"
        "<description>Earth observation imagery.\x0c</description>"
        "</item></channel></rss>"
    )
    assert "\x0c" not in sanitize_xml(malformed_xml)
    articles = parse_feed_content(_make_source("nasa_eo"), malformed_xml, now=now, hours=24)
    assert len(articles) == 1
    assert articles[0].normalized_url == "https://science.nasa.gov/wildfire-plume"


def test_parse_feed_content_jst_and_double_space_tz() -> None:
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>衛星通信による緊急通信システムを実証</title>
          <link>https://example.jp/bousai-sat</link>
          <pubDate>2026-12-09T18:30:00+09:00</pubDate>
          <description>防災現場での活用が期待される。</description>
        </item>
        <item>
          <title>防灾无人机夜间搜救测试成功</title>
          <link>https://example.cn/uav-rescue</link>
          <pubDate>2026-12-09 18:00:00  +0800</pubDate>
          <description>山火和地震应急救援新进展。</description>
        </item>
      </channel>
    </rss>"""

    articles = parse_feed_content(
        _make_source("jp_src", region="JP", language="ja"),
        rss_xml,
        now=now,
        hours=24,
    )
    assert len(articles) == 2
    assert articles[0].published_at == datetime(2026, 12, 9, 9, 30, 0, tzinfo=timezone.utc)
    assert articles[1].published_at == datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_fetch_all_articles_is_fault_tolerant_and_deduplicates() -> None:
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    ok_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>New wildfire satellite constellation launches</title>
        <link>https://example.com/wildfire-sat?utm_source=feed1</link>
        <pubDate>Wed, 09 Dec 2026 11:00:00 +0000</pubDate>
      </item>
      <item>
        <title>Already seen flood sensor network</title>
        <link>https://example.com/seen-flood?utm_medium=rss</link>
        <pubDate>Wed, 09 Dec 2026 10:00:00 +0000</pubDate>
      </item>
    </channel></rss>"""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "timeout" in url:
            raise httpx.ReadTimeout("Simulated timeout")
        if "forbidden" in url:
            return httpx.Response(403, text="Forbidden")
        if "ok1" in url or "ok2" in url:
            return httpx.Response(200, text=ok_rss)
        return httpx.Response(500, text="Server Error")

    sources = [
        _make_source("ok1", url="https://example.com/ok1.xml"),
        _make_source("ok2", url="https://example.com/ok2.xml"),
        _make_source("timeout_src", url="https://example.com/timeout.xml"),
        _make_source("forbidden_src", url="https://example.com/forbidden.xml"),
    ]

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        articles = await fetch_all_articles(
            sources,
            hours=24,
            known_urls=["https://example.com/seen-flood"],
            now=now,
            client=client,
        )

    assert len(articles) == 1
    assert articles[0].normalized_url == "https://example.com/wildfire-sat"
