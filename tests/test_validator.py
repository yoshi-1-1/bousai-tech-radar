"""Unit tests for strict HTTP GET link validation, redirect resolution, and exclusions."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from bousai_tech_radar.models import Article
from bousai_tech_radar.validator import inspect_html_body, validate_articles, validate_url

VALID_HTML = """<!DOCTYPE html>
<html lang="en">
<head><title>Rescue Robot Deploys Mesh Relay Underground</title></head>
<body>
  <article>
    <h1>Rescue Robot Deploys Mesh Relay Underground</h1>
    <p>Researchers developed a quadruped disaster rescue robot capable of autonomously
    dropping wireless mesh communication relays inside collapsed underground tunnels where
    GPS and cellular signals are completely unavailable.</p>
    <p>Field trials with firefighting and search-and-rescue teams demonstrated reliable
    telemetry transmission over 400 meters of reinforced concrete debris.</p>
  </article>
</body>
</html>"""


def _make_article(url: str, source_id: str = "ieee_spectrum") -> Article:
    return Article(
        source_id=source_id,
        source_name="IEEE Spectrum",
        region="US",
        language="en",
        title="Rescue Robot Deploys Mesh Relay",
        url=url,
        normalized_url=url,
        published_at=datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc),
        summary="Quadruped robot deploys mesh relay.",
        matched_keywords=["rescue", "robot"],
    )


@pytest.mark.asyncio
async def test_validate_url_follows_redirects_and_normalizes_final_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://short.example.com/r/1":
            return httpx.Response(
                301,
                headers={
                    "Location": "https://news.example.com/rescue-robot/?utm_source=feed#top"
                },
            )
        if str(request.url).startswith("https://news.example.com/rescue-robot/"):
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=VALID_HTML,
            )
        return httpx.Response(404, text="Not Found")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await validate_url(client, "https://short.example.com/r/1")

    assert result.ok is True
    assert result.http_status == 200
    assert result.final_url == "https://news.example.com/rescue-robot"
    assert result.page_title == "Rescue Robot Deploys Mesh Relay Underground"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 404, 410, 500, 503])
async def test_validate_url_rejects_non_200_status(status_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=VALID_HTML)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await validate_url(client, "https://example.com/broken")

    assert result.ok is False
    assert result.http_status == status_code
    assert result.reason == f"http_status_{status_code}"


@pytest.mark.asyncio
async def test_validate_url_handles_timeout_and_empty_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "timeout" in str(request.url):
            raise httpx.ReadTimeout("Timed out")
        return httpx.Response(200, headers={"content-type": "text/html"}, text="   ")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        timeout_res = await validate_url(client, "https://example.com/timeout")
        empty_res = await validate_url(client, "https://example.com/empty")

    assert timeout_res.ok is False
    assert timeout_res.reason == "timeout"
    assert empty_res.ok is False
    assert empty_res.reason == "empty_or_too_short_response"


def test_inspect_html_body_detects_soft_404_and_bot_challenge() -> None:
    soft_404_html = """<html><head><title>404 - Page Not Found</title></head>
    <body><h1>お探しのページは見つかりません</h1>
    <p>指定されたURLのページは削除されたか移動した可能性があります。トップページへお戻りください。
    防災ニュースの最新情報はこちらからご確認いただけます。</p></body></html>"""
    ok, _, reason = inspect_html_body(soft_404_html, "https://example.jp/missing")
    assert ok is False
    assert reason.startswith("soft_404")

    cloudflare_html = """<html><head><title>Just a moment...</title></head>
    <body><p>Checking your browser before accessing example.com.
    Enable JavaScript and cookies to continue to the requested page.</p></body></html>"""
    ok_cf, _, reason_cf = inspect_html_body(cloudflare_html, "https://example.com/cf")
    assert ok_cf is False
    assert reason_cf.startswith("bot_challenge")


def test_inspect_html_body_detects_paywall_jsonld_and_text() -> None:
    jsonld_paywall = (
        '<html><head><title>Deep Tech Report</title>'
        '<script type="application/ld+json">'
        '{"@type":"NewsArticle","isAccessibleForFree":false}'
        "</script></head><body><p>"
        + ("Detailed disaster satellite telemetry overview. " * 10)
        + "</p></body></html>"
    )
    ok_ld, _, reason_ld = inspect_html_body(jsonld_paywall, "https://example.com/paid")
    assert ok_ld is False
    assert reason_ld == "paywall:jsonld_isAccessibleForFree_false"

    jp_paywall = (
        "<html><head><title>防災DX最前線</title></head><body>"
        "<p>自治体における最新の防災ドローン配備動向を分析する。"
        "この記事は有料会員限定です。続きを読むには会員登録が必要です。</p>"
        "</body></html>"
    )
    ok_jp, _, reason_jp = inspect_html_body(jp_paywall, "https://xtech.nikkei.com/paid")
    assert ok_jp is False
    assert reason_jp.startswith("paywall:")

    sub_paywall = (
        "<html><head><title>ロボット技術レポート</title></head><body>"
        "<p>この記事は日経Robotics購読者限定です。</p>"
        "</body></html>"
    )
    ok_sub, _, reason_sub = inspect_html_body(sub_paywall, "https://xtech.nikkei.com/rob")
    assert ok_sub is False
    assert reason_sub == "paywall:購読者限定です"


@pytest.mark.asyncio
async def test_validate_url_rejects_redirect_to_login_page() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/article":
            return httpx.Response(302, headers={"Location": "https://example.com/login"})
        return httpx.Response(200, headers={"content-type": "text/html"}, text=VALID_HTML)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await validate_url(client, "https://example.com/article")

    assert result.ok is False
    assert result.reason == "blocked_redirect_path:/login"


@pytest.mark.asyncio
async def test_validate_articles_excludes_invalid_and_post_redirect_duplicates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://feedburner.example.com/a":
            return httpx.Response(
                302, headers={"Location": "https://news.example.com/story-1?utm_source=fb"}
            )
        if url == "https://feedburner.example.com/b":
            return httpx.Response(
                302, headers={"Location": "https://news.example.com/story-1"}
            )
        if url == "https://feedburner.example.com/seen":
            return httpx.Response(
                302, headers={"Location": "https://news.example.com/already-notified"}
            )
        if url == "https://news.example.com/broken":
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, headers={"content-type": "text/html"}, text=VALID_HTML)

    candidates = [
        _make_article("https://feedburner.example.com/a"),
        _make_article("https://feedburner.example.com/b"),
        _make_article("https://feedburner.example.com/seen"),
        _make_article("https://news.example.com/broken"),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        validated = await validate_articles(
            candidates,
            known_urls=["https://news.example.com/already-notified"],
            client=client,
        )

    assert len(validated) == 1
    assert validated[0].final_url == "https://news.example.com/story-1"
