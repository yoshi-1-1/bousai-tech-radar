"""Strict HTTP GET link liveness, redirect resolution, soft-404, and paywall validator."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Iterable, Sequence
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup

from bousai_tech_radar.models import Article, ValidatedArticle, ValidationResult
from bousai_tech_radar.storage import normalize_url

logger = logging.getLogger(__name__)

VALIDATOR_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
}

MIN_HTML_CHARS = 120
MIN_VISIBLE_TEXT_CHARS = 40
SHORT_BODY_THRESHOLD = 1800

ALLOWED_CONTENT_TYPE_PREFIXES: tuple[str, ...] = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
)

BLOCKED_PATH_SEGMENTS: tuple[str, ...] = (
    "/404",
    "/not-found",
    "/not_found",
    "/error",
    "/login",
    "/signin",
    "/sign-in",
    "/subscribe",
    "/subscription",
    "/paywall",
    "/auth/login",
)

SOFT_404_TITLE_PATTERNS: tuple[str, ...] = (
    "404",
    "page not found",
    "not found",
    "article not found",
    "content not found",
    "sorry, we couldn't find",
    "sorry, we could not find",
    "ページが見つかりません",
    "お探しのページは見つかりません",
    "記事が見つかりません",
    "存在しないページ",
    "페이지를 찾을 수 없습니다",
    "존재하지 않는 페이지",
    "页面不存在",
    "找不到页面",
)

SOFT_404_SHORT_BODY_PATTERNS: tuple[str, ...] = (
    "page not found",
    "this page could not be found",
    "the page you requested could not be found",
    "we couldn't find the page",
    "お探しのページは見つかりません",
    "指定されたページは見つかりません",
    "削除されたか、urlが変更された可能性",
    "페이지를 찾을 수 없습니다",
)

BOT_CHALLENGE_PATTERNS: tuple[str, ...] = (
    "just a moment...",
    "attention required! | cloudflare",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "verify you are human",
    "access denied",
    "pardon our interruption",
)

PAYWALL_TEXT_PATTERNS: tuple[str, ...] = (
    # English
    "subscribe to continue reading",
    "this article is for subscribers only",
    "for subscribers only",
    "sign in to continue reading",
    "create a free account to continue reading",
    "already a subscriber? sign in",
    "you have reached your article limit",
    "unlock this article",
    "become a member to read",
    # Japanese
    "この記事は会員限定です",
    "この記事は有料会員限定です",
    "有料会員限定記事",
    "有料会員になると続きをお読みいただけます",
    "会員登録すると続きをお読みいただけます",
    "ここから先は有料会員限定",
    "ここから先は有料会員",
    "続きを読むには会員登録",
    "続きを読むにはログイン",
    "会員限定記事です",
    "購読者限定です",
    "有料購読者限定",
    # Korean
    "유료회원 전용",
    "구독자 전용 기사",
    # Chinese
    "付费阅读全文",
    "仅限会员阅读",
)

_WHITESPACE_RE = re.compile(r"\s+")


def _has_blocked_path(final_url: str) -> str | None:
    path = urlsplit(final_url).path.lower().rstrip("/")
    if not path:
        return None
    for segment in BLOCKED_PATH_SEGMENTS:
        if path == segment or path.startswith(segment + "/") or path.endswith(segment):
            return segment
    return None


def _is_jsonld_paywalled(soup: BeautifulSoup) -> bool:
    """Detect schema.org `isAccessibleForFree: false` inside JSON-LD scripts."""
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw or "isAccessibleForFree" not in raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if _contains_inaccessible_flag(payload):
            return True
    return False


def _contains_inaccessible_flag(node: object) -> bool:
    if isinstance(node, dict):
        flag = node.get("isAccessibleForFree")
        if flag is False or (isinstance(flag, str) and flag.strip().lower() == "false"):
            return True
        return any(_contains_inaccessible_flag(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_inaccessible_flag(item) for item in node)
    return False


def _extract_visible_text(soup: BeautifulSoup) -> str:
    clone = BeautifulSoup(str(soup), "html.parser")
    for tag in clone(["script", "style", "noscript", "svg"]):
        tag.decompose()
    return _WHITESPACE_RE.sub(" ", clone.get_text(" ", strip=True)).strip()


def inspect_html_body(html_text: str, final_url: str) -> tuple[bool, str, str]:
    """Inspect fetched HTML for empty body, bot blocks, soft-404, and paywalls.

    Returns:
        Tuple of `(is_valid, page_title, rejection_reason)`.
    """
    stripped = html_text.strip()
    if not stripped:
        return False, "", "empty_or_too_short_response"

    soup = BeautifulSoup(stripped, "html.parser")
    title_tag = soup.find("title")
    page_title = (
        _WHITESPACE_RE.sub(" ", title_tag.get_text(" ", strip=True)).strip()
        if title_tag is not None
        else ""
    )
    title_lower = page_title.lower()

    h1_tag = soup.find("h1")
    h1_text = (
        _WHITESPACE_RE.sub(" ", h1_tag.get_text(" ", strip=True)).strip().lower()
        if h1_tag is not None
        else ""
    )

    visible_text = _extract_visible_text(soup)
    visible_lower = visible_text.lower()

    # Bot / Cloudflare interstitial check
    for pattern in BOT_CHALLENGE_PATTERNS:
        if pattern in title_lower or (
            len(visible_lower) < SHORT_BODY_THRESHOLD and pattern in visible_lower
        ):
            return False, page_title, f"bot_challenge:{pattern}"

    # Soft-404 checks (title, H1, or short body)
    for pattern in SOFT_404_TITLE_PATTERNS:
        if pattern in title_lower or pattern in h1_text:
            return False, page_title, f"soft_404:{pattern}"

    if len(visible_lower) < SHORT_BODY_THRESHOLD:
        for pattern in SOFT_404_SHORT_BODY_PATTERNS:
            if pattern in visible_lower:
                return False, page_title, f"soft_404_body:{pattern}"

    # Schema.org JSON-LD paywall marker
    if _is_jsonld_paywalled(soup):
        return False, page_title, "paywall:jsonld_isAccessibleForFree_false"

    # Explicit paywall / member-only text patterns
    for pattern in PAYWALL_TEXT_PATTERNS:
        if pattern in visible_lower:
            return False, page_title, f"paywall:{pattern}"

    if len(stripped) < MIN_HTML_CHARS:
        return False, page_title, "empty_or_too_short_response"

    if len(visible_text) < MIN_VISIBLE_TEXT_CHARS:
        return False, page_title, "empty_visible_content"

    return True, page_title, ""


async def validate_url(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 15.0,
) -> ValidationResult:
    """Strictly verify a URL via HTTP GET with full redirect resolution."""
    try:
        response = await client.get(
            url,
            follow_redirects=True,
            timeout=timeout,
        )
    except httpx.TimeoutException:
        return ValidationResult(ok=False, url=url, reason="timeout")
    except httpx.TooManyRedirects:
        return ValidationResult(ok=False, url=url, reason="too_many_redirects")
    except httpx.HTTPError as exc:
        return ValidationResult(ok=False, url=url, reason=f"http_error:{type(exc).__name__}")

    final_url = normalize_url(str(response.url))
    status_code = response.status_code

    if status_code != 200:
        return ValidationResult(
            ok=False,
            url=url,
            final_url=final_url,
            http_status=status_code,
            reason=f"http_status_{status_code}",
        )

    blocked_segment = _has_blocked_path(final_url)
    if blocked_segment is not None:
        return ValidationResult(
            ok=False,
            url=url,
            final_url=final_url,
            http_status=status_code,
            reason=f"blocked_redirect_path:{blocked_segment}",
        )

    content_type = response.headers.get("content-type", "").lower().split(";")[0].strip()
    if content_type and not any(
        content_type.startswith(prefix) for prefix in ALLOWED_CONTENT_TYPE_PREFIXES
    ):
        return ValidationResult(
            ok=False,
            url=url,
            final_url=final_url,
            http_status=status_code,
            reason=f"unsupported_content_type:{content_type}",
        )

    is_valid, page_title, reason = inspect_html_body(response.text, final_url)
    if not is_valid:
        return ValidationResult(
            ok=False,
            url=url,
            final_url=final_url,
            http_status=status_code,
            page_title=page_title,
            reason=reason,
        )

    return ValidationResult(
        ok=True,
        url=url,
        final_url=final_url,
        http_status=status_code,
        page_title=page_title,
        reason="ok",
    )


async def validate_articles(
    articles: Sequence[Article],
    *,
    known_urls: Iterable[str] = (),
    timeout: float = 15.0,
    max_concurrency: int = 8,
    client: httpx.AsyncClient | None = None,
) -> list[ValidatedArticle]:
    """Validate candidate articles concurrently and exclude broken/paywalled/duplicate URLs."""
    known_normalized: set[str] = {normalize_url(u) for u in known_urls}
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _check(
        active_client: httpx.AsyncClient, article: Article
    ) -> tuple[Article, ValidationResult]:
        async with semaphore:
            result = await validate_url(active_client, article.url, timeout=timeout)
            return article, result

    if client is not None:
        results = await asyncio.gather(*(_check(client, art) for art in articles))
    else:
        async with httpx.AsyncClient(
            headers=VALIDATOR_HEADERS,
            max_redirects=10,
        ) as managed_client:
            results = await asyncio.gather(*(_check(managed_client, art) for art in articles))

    validated: list[ValidatedArticle] = []
    seen_final_urls: set[str] = set(known_normalized)

    for article, result in results:
        if not result.ok or result.final_url is None:
            logger.info(
                "Excluded article [%s] %s (%s)",
                article.source_id,
                article.url,
                result.reason,
            )
            continue

        if result.final_url in seen_final_urls:
            logger.info(
                "Excluded duplicate final URL [%s] %s",
                article.source_id,
                result.final_url,
            )
            continue

        seen_final_urls.add(result.final_url)
        validated.append(
            ValidatedArticle(
                article=article,
                final_url=result.final_url,
                http_status=result.http_status or 200,
                page_title=result.page_title,
                validated_at=datetime.now(timezone.utc),
            )
        )

    return validated
