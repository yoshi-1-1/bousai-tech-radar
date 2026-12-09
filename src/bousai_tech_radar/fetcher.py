"""Asynchronous RSS/Atom feed fetcher, UTC normalizer, and keyword filter."""

from __future__ import annotations

import asyncio
import calendar
import html
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable, Sequence

import feedparser
import httpx
from bs4 import BeautifulSoup
from pydantic import TypeAdapter

from bousai_tech_radar.models import Article, FeedSource
from bousai_tech_radar.storage import normalize_url

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; BousaiTechRadar/0.1; "
    "+https://github.com/bousai-tech-radar)"
)

DEFAULT_REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": DEFAULT_USER_AGENT,
    "Accept": (
        "application/rss+xml, application/atom+xml, "
        "application/xml, text/xml;q=0.9, */*;q=0.8"
    ),
}

# Substring keywords for CJK/Hangul scripts (no spaces between words)
SUBSTRING_KEYWORDS: tuple[str, ...] = (
    # Japanese (core & disaster-tech)
    "防災",
    "減災",
    "災害",
    "被災",
    "救助",
    "救命",
    "捜索",
    "消防",
    "消火",
    "山火事",
    "林野火災",
    "火災",
    "洪水",
    "浸水",
    "豪雨",
    "台風",
    "地震",
    "津波",
    "火山",
    "噴火",
    "土砂災害",
    "避難",
    "警報",
    "停電",
    "危機管理",
    "安否確認",
    "ドローン",
    "無人機",
    "ロボット",
    "衛星",
    "地球観測",
    "緊急通信",
    "防災無線",
    "緊急速報",
    "衛星通信",
    # Korean (ETNews / ZDNET Korea)
    "재난",
    "방재",
    "인명구조",
    "재난구조",
    "구조대",
    "소방",
    "산불",
    "홍수",
    "지진",
    "쓰나미",
    "태풍",
    "폭우",
    "대피",
    "경보",
    "정전",
    "드론",
    "로봇",
    "위성",
    "긴급통신",
    "위성통신",
    "지구관측",
    # Chinese (36Kr / KrASIA fallback)
    "防灾",
    "灾害",
    "救灾",
    "救援",
    "消防",
    "山火",
    "洪水",
    "地震",
    "海啸",
    "台风",
    "无人机",
    "机器人",
    "卫星",
    "应急通信",
    "预警",
    "遥感",
)

# Word-boundary keywords for English (case-insensitive)
ENGLISH_KEYWORDS: tuple[str, ...] = (
    "disaster",
    "emergency",
    "rescue",
    "firefighting",
    "firefighter",
    "wildfire",
    "bushfire",
    "flood",
    "flooding",
    "earthquake",
    "seismic",
    "tsunami",
    "hurricane",
    "cyclone",
    "typhoon",
    "tornado",
    "landslide",
    "volcano",
    "volcanic",
    "drought",
    "natural hazard",
    "hazard",
    "drone",
    "drones",
    "uav",
    "uas",
    "robot",
    "robots",
    "robotics",
    "quadruped",
    "satellite",
    "satellites",
    "earth observation",
    "remote sensing",
    "emergency communication",
    "emergency communications",
    "public safety",
    "first responder",
    "first responders",
    "firstnet",
    "early warning",
    "crisis management",
    "search and rescue",
    "disaster response",
    "disaster relief",
    "resilience",
    "blackout",
    "power outage",
    "direct-to-cell",
    "direct to cell",
    "starlink",
    "bcp",
)

_ENGLISH_KEYWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE))
    for kw in ENGLISH_KEYWORDS
)

_XML_ILLEGAL_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_XML_MISSING_XMLNS_SPACE_RE = re.compile(r'(")(xmlns(?::[A-Za-z0-9_-]+)?=)')
_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_TZ_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})\s+([+-]\d{4})$")


def load_sources(config_path: Path) -> list[FeedSource]:
    """Load and validate feed sources from a JSON configuration file."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    adapter = TypeAdapter(list[FeedSource])
    return adapter.validate_python(raw)


def sanitize_xml(xml_text: str) -> str:
    """Repair common malformed XML issues seen in real-world RSS feeds.

    Specifically strips illegal XML 1.0 control characters and inserts missing
    whitespace before `xmlns` attributes (e.g. NASA Science WordPress feeds).
    """
    cleaned = _XML_ILLEGAL_CONTROL_RE.sub("", xml_text)
    cleaned = _XML_MISSING_XMLNS_SPACE_RE.sub(r"\1 \2", cleaned)
    return cleaned


def clean_html_text(raw_text: str, max_length: int = 600) -> str:
    """Strip HTML markup, decode entities, normalize whitespace, and truncate."""
    if not raw_text:
        return ""
    unescaped = html.unescape(raw_text)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        text = soup.get_text(" ", strip=True)
    else:
        text = unescaped
    collapsed = _WHITESPACE_RE.sub(" ", text).strip()
    if len(collapsed) > max_length:
        return collapsed[: max_length - 1].rstrip() + "…"
    return collapsed


def parse_entry_datetime(entry: object) -> datetime | None:
    """Extract and normalize an entry's publication timestamp to UTC."""
    if not isinstance(entry, dict):
        return None

    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        struct_val = entry.get(key)
        if isinstance(struct_val, time.struct_time):
            try:
                timestamp = calendar.timegm(struct_val)
                return datetime.fromtimestamp(timestamp, tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                continue

    for key in ("published", "updated", "created", "dc_date"):
        raw_val = entry.get(key)
        if not isinstance(raw_val, str) or not raw_val.strip():
            continue
        parsed = _parse_date_string(raw_val.strip())
        if parsed is not None:
            return parsed

    return None


def _parse_date_string(date_str: str) -> datetime | None:
    # Normalize RFC-like dates with extra whitespace before timezone offset
    match = _SPACE_TZ_RE.match(date_str)
    if match:
        iso_candidate = f"{match.group(1)}{match.group(2)}"
        try:
            dt = datetime.strptime(iso_candidate, "%Y-%m-%d %H:%M:%S%z")
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass

    # Try ISO-8601 (handles 'Z' and '+09:00')
    try:
        iso_str = date_str.replace("Z", "+00:00") if date_str.endswith("Z") else date_str
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    # Try RFC 2822
    try:
        dt = parsedate_to_datetime(date_str)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def match_keywords(title: str, summary: str) -> list[str]:
    """Return deduplicated list of matched disaster-tech keywords."""
    combined = f"{title}\n{summary}"
    matched: list[str] = []
    seen: set[str] = set()

    for kw in SUBSTRING_KEYWORDS:
        if kw in combined and kw not in seen:
            seen.add(kw)
            matched.append(kw)

    for kw, pattern in _ENGLISH_KEYWORD_PATTERNS:
        if pattern.search(combined) and kw not in seen:
            seen.add(kw)
            matched.append(kw)

    return matched


def _extract_summary(entry: dict[str, object]) -> str:
    for key in ("summary", "description"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return clean_html_text(val)

    content = entry.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict):
            val = first.get("value")
            if isinstance(val, str) and val.strip():
                return clean_html_text(val)
    return ""


def parse_feed_content(
    source: FeedSource,
    xml_text: str,
    *,
    now: datetime | None = None,
    hours: int = 24,
    apply_keyword_filter: bool = True,
) -> list[Article]:
    """Parse raw RSS/Atom XML into filtered UTC-normalized `Article` models."""
    parsed = feedparser.parse(xml_text)
    entries = getattr(parsed, "entries", [])
    bozo = bool(getattr(parsed, "bozo", False))

    if bozo and not entries:
        cleaned = sanitize_xml(xml_text)
        parsed = feedparser.parse(cleaned)
        entries = getattr(parsed, "entries", [])
        bozo = bool(getattr(parsed, "bozo", False))
        if bozo and not entries:
            exc = getattr(parsed, "bozo_exception", None)
            logger.warning("Failed to parse feed %s (%s): %s", source.id, source.url, exc)
            return []

    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff = ref_now - timedelta(hours=hours)

    articles: list[Article] = []
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue

        raw_link = raw_entry.get("link")
        raw_title = raw_entry.get("title")
        if not isinstance(raw_link, str) or not raw_link.strip():
            continue
        link = raw_link.strip()
        if not (link.startswith("http://") or link.startswith("https://")):
            continue

        title = clean_html_text(str(raw_title or ""), max_length=300)
        if not title:
            continue

        published_at = parse_entry_datetime(raw_entry)
        if published_at is None:
            logger.debug("Skipping undated entry from %s: %s", source.id, link)
            continue

        if published_at < cutoff:
            continue

        summary = _extract_summary(raw_entry)
        matched = match_keywords(title, summary)
        if apply_keyword_filter and not matched:
            continue

        try:
            article = Article(
                source_id=source.id,
                source_name=source.name,
                region=source.region,
                language=source.language,
                title=title,
                url=link,
                normalized_url=normalize_url(link),
                published_at=published_at,
                summary=summary,
                matched_keywords=matched,
            )
        except ValueError as exc:
            logger.debug("Skipping invalid entry from %s (%s): %s", source.id, link, exc)
            continue

        articles.append(article)

    return articles


async def fetch_source(
    client: httpx.AsyncClient,
    source: FeedSource,
    *,
    now: datetime | None = None,
    hours: int = 24,
    timeout: float = 15.0,
    apply_keyword_filter: bool = True,
) -> list[Article]:
    """Fetch and parse a single feed source with fault-tolerant error handling."""
    try:
        response = await client.get(
            source.url,
            follow_redirects=True,
            timeout=timeout,
        )
    except httpx.TimeoutException:
        logger.warning("Timeout fetching feed %s (%s)", source.id, source.url)
        return []
    except httpx.HTTPError as exc:
        logger.warning("HTTP error fetching feed %s (%s): %s", source.id, source.url, exc)
        return []

    if response.status_code != 200:
        logger.warning(
            "Non-200 status %d fetching feed %s (%s)",
            response.status_code,
            source.id,
            source.url,
        )
        return []

    return parse_feed_content(
        source,
        response.text,
        now=now,
        hours=hours,
        apply_keyword_filter=apply_keyword_filter,
    )


async def fetch_all_articles(
    sources: Sequence[FeedSource],
    *,
    hours: int = 24,
    known_urls: Iterable[str] = (),
    now: datetime | None = None,
    timeout: float = 15.0,
    max_concurrency: int = 10,
    apply_keyword_filter: bool = True,
    client: httpx.AsyncClient | None = None,
) -> list[Article]:
    """Fetch all enabled feeds concurrently, deduplicate against history, and sort newest-first."""
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    enabled_sources = [src for src in sources if src.enabled]
    seen_urls: set[str] = {normalize_url(u) for u in known_urls}
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _bounded_fetch(
        active_client: httpx.AsyncClient, source: FeedSource
    ) -> list[Article]:
        async with semaphore:
            return await fetch_source(
                active_client,
                source,
                now=ref_now,
                hours=hours,
                timeout=timeout,
                apply_keyword_filter=apply_keyword_filter,
            )

    if client is not None:
        batches = await asyncio.gather(
            *(_bounded_fetch(client, src) for src in enabled_sources)
        )
    else:
        async with httpx.AsyncClient(headers=DEFAULT_REQUEST_HEADERS) as managed_client:
            batches = await asyncio.gather(
                *(_bounded_fetch(managed_client, src) for src in enabled_sources)
            )

    deduped: list[Article] = []
    for batch in batches:
        for article in batch:
            if article.normalized_url in seen_urls:
                continue
            seen_urls.add(article.normalized_url)
            deduped.append(article)

    deduped.sort(key=lambda item: item.published_at, reverse=True)
    return deduped
