"""Pydantic data models for bousai-tech-radar."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RegionCode = Literal["US", "EU", "CN", "KR", "IN", "JP"]
LanguageCode = Literal["en", "ja", "ko", "zh"]


def _validate_http_url(value: str) -> str:
    stripped = value.strip()
    if not (stripped.startswith("http://") or stripped.startswith("https://")):
        raise ValueError(f"URL must start with http:// or https://: {value!r}")
    return stripped


class FeedSource(BaseModel):
    """Configuration entry for a single RSS/Atom media source."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    region: RegionCode
    language: LanguageCode
    url: str = Field(..., min_length=1)
    category: str = ""
    enabled: bool = True

    @field_validator("url")
    @classmethod
    def check_url(cls, value: str) -> str:
        return _validate_http_url(value)


class Article(BaseModel):
    """Raw article extracted from an RSS/Atom feed and normalized to UTC."""

    source_id: str
    source_name: str
    region: RegionCode
    language: LanguageCode
    title: str
    url: str
    normalized_url: str
    published_at: datetime
    summary: str = ""
    matched_keywords: list[str] = Field(default_factory=list)

    @field_validator("url", "normalized_url")
    @classmethod
    def check_urls(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("published_at")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class ValidationResult(BaseModel):
    """Outcome of strict HTTP GET validation for an article URL."""

    ok: bool
    url: str
    final_url: str | None = None
    http_status: int | None = None
    page_title: str = ""
    reason: str = ""


class ValidatedArticle(BaseModel):
    """Article confirmed reachable (200 OK, non-empty, non-paywall, non-soft-404)."""

    article: Article
    final_url: str
    http_status: int = 200
    page_title: str = ""
    validated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("final_url")
    @classmethod
    def check_final_url(cls, value: str) -> str:
        return _validate_http_url(value)


class PostDraft(BaseModel):
    """Curated X/Discord post draft generated from a validated article."""

    headline: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    source_name: str = ""
    region: str = ""
    published_at: datetime | None = None

    @field_validator("url")
    @classmethod
    def check_url(cls, value: str) -> str:
        return _validate_http_url(value)

    def render(self) -> str:
        """Render the post in X-ready multi-line format."""
        return f"{self.headline.strip()}\n{self.body.strip()}\n{self.url.strip()}"
