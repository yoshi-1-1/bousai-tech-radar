"""Gemini API curation and X (Twitter) 140-character (280 weighted) draft validation."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, Protocol, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from bousai_tech_radar.models import PostDraft, ValidatedArticle

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
)
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 503})
RETRYABLE_ERROR_MARKERS: tuple[str, ...] = (
    "503",
    "unavailable",
    "429",
    "resource_exhausted",
    "too many requests",
    "overloaded",
    "rate limit",
)
MODEL_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "404",
    "not_found",
    "is not found",
    "not found for api version",
)
DEFAULT_MAX_RETRIES_PER_MODEL = 2
DEFAULT_BASE_RETRY_DELAY = 3.0

X_MAX_WEIGHTED_LENGTH = 280  # 140 full-width Japanese characters
X_URL_WEIGHTED_LENGTH = 23  # Every http(s) URL counts as 23 half-width units on X
X_SINGLE_NEWLINE_WEIGHT = 1

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_WHITESPACE_LINE_RE = re.compile(r"[ \t]+")


class CuratedItem(BaseModel):
    """Single selected article returned by Gemini Structured Outputs."""

    article_index: int = Field(
        ...,
        ge=0,
        description="0-based index of the selected article from the candidate list.",
    )
    headline: str = Field(
        ...,
        min_length=1,
        description=(
            "1行目: キャッチーで具体的な技術見出し"
            "（例: 【災害救助ロボ】ETHチューリッヒ、地下崩壊現場で通信中継器を投下する4足歩行ロボを開発）"
        ),
    )
    body: str = Field(
        ...,
        min_length=1,
        description="2〜3行目: なぜ今これが重要か（現場のどの課題を解決するか）を1〜2文で簡潔に要約",
    )


class CuratedSelection(BaseModel):
    """Structured Outputs container for Gemini curation."""

    items: list[CuratedItem] = Field(default_factory=list)


class ShortenedItem(BaseModel):
    """Single shortened draft returned on length-overflow retry."""

    item_index: int = Field(..., ge=0)
    headline: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)


class ShortenedSelection(BaseModel):
    """Structured Outputs container for overflow shortening retry."""

    items: list[ShortenedItem] = Field(default_factory=list)


class StructuredContentClient(Protocol):
    """Protocol abstracting Gemini Structured Outputs calls for testability."""

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        response_schema: type[BaseModel],
    ) -> str:
        """Return raw JSON text conforming to `response_schema`."""
        ...


class GeminiClientAdapter:
    """Thin wrapper around the official `google-genai` SDK."""

    def __init__(self, api_key: str) -> None:
        self._client = genai.Client(api_key=api_key)

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        response_schema: type[BaseModel],
    ) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        text = response.text
        if not text:
            raise RuntimeError("Gemini API returned an empty response body.")
        return text


def char_x_weight(char: str) -> int:
    """Return X (twitter-text v3) weight for a single Unicode character.

    Half-width ASCII/Latin/basic punctuation = 1; CJK, full-width symbols, and emojis = 2.
    """
    codepoint = ord(char)
    if (
        codepoint <= 0x10FF
        or 0x2000 <= codepoint <= 0x200D
        or 0x2010 <= codepoint <= 0x201F
        or 0x2032 <= codepoint <= 0x2037
    ):
        return 1
    return 2


def count_x_text_weight(text: str) -> int:
    """Count X weighted length of plain text (without URL substitution)."""
    return sum(char_x_weight(ch) for ch in text)


def count_x_weighted_length(text: str) -> int:
    """Count X weighted length where every http(s) URL counts as 23 units.

    A post is valid for X when `count_x_weighted_length(post) <= 280` (140 full-width chars).
    """
    total = 0
    cursor = 0
    for match in _URL_RE.finditer(text):
        start, end = match.span()
        total += count_x_text_weight(text[cursor:start])
        total += X_URL_WEIGHTED_LENGTH
        cursor = end
    total += count_x_text_weight(text[cursor:])
    return total


def _clean_single_line(text: str) -> str:
    return _WHITESPACE_LINE_RE.sub(" ", text.replace("\r", " ").replace("\n", " ")).strip()


def _clean_body(text: str) -> str:
    lines = [
        _WHITESPACE_LINE_RE.sub(" ", line).strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty[:2])


def _truncate_by_weight(text: str, max_weight: int, suffix: str = "…") -> str:
    if count_x_text_weight(text) <= max_weight:
        return text
    if max_weight <= 0:
        return ""

    suffix_weight = count_x_text_weight(suffix)
    if max_weight <= suffix_weight:
        out: list[str] = []
        used = 0
        for ch in text:
            w = char_x_weight(ch)
            if used + w > max_weight:
                break
            out.append(ch)
            used += w
        return "".join(out)

    budget = max_weight - suffix_weight
    kept: list[str] = []
    used = 0
    for ch in text:
        w = char_x_weight(ch)
        if used + w > budget:
            break
        kept.append(ch)
        used += w

    trimmed = "".join(kept).rstrip(" 、。,.!！?？\n")
    if not trimmed:
        trimmed = "".join(kept).rstrip()
    return f"{trimmed}{suffix}"


def trim_post_draft_to_x_limit(
    draft: PostDraft,
    max_weighted_length: int = X_MAX_WEIGHTED_LENGTH,
) -> PostDraft:
    """Deterministically trim a PostDraft so `render()` strictly fits within X's limit.

    Never modifies or truncates `draft.url`.
    """
    headline = _clean_single_line(draft.headline)
    body = _clean_body(draft.body)
    candidate = draft.model_copy(update={"headline": headline, "body": body})

    if count_x_weighted_length(candidate.render()) <= max_weighted_length:
        return candidate

    # Budget available for headline + body: total - URL(23) - two newlines(2)
    text_budget = max_weighted_length - X_URL_WEIGHTED_LENGTH - (2 * X_SINGLE_NEWLINE_WEIGHT)

    # First try trimming body while keeping headline intact (if headline leaves >= 20 units)
    headline_weight = count_x_text_weight(headline)
    min_body_budget = 20
    if headline_weight > text_budget - min_body_budget:
        headline = _truncate_by_weight(headline, max(10, text_budget // 2))
        headline_weight = count_x_text_weight(headline)

    remaining_for_body = max(1, text_budget - headline_weight)
    body = _truncate_by_weight(body, remaining_for_body)

    trimmed = candidate.model_copy(update={"headline": headline, "body": body})
    # Final safety guard in case body contained an inline URL or edge case
    while count_x_weighted_length(trimmed.render()) > max_weighted_length and len(body) > 1:
        body = _truncate_by_weight(body[:-1], max(1, count_x_text_weight(body) - 2))
        trimmed = trimmed.model_copy(update={"body": body})

    return trimmed


SYSTEM_INSTRUCTION = (
    "あなたは世界の防災テック（災害救助ロボット、ドローン、衛星観測、緊急通信、早期警報、"
    "防災AI・インフラ強靭化）を専門とするシニア・テクニカルキュレーターです。\n"
    "提供された候補記事リストから『防災実務・技術革新へのインパクト』が最も高い上位記事を選び、"
    "日本語でX（旧Twitter）投稿用の原稿を作成してください。\n"
    "厳守ルール:\n"
    "1. 必ず候補リスト内の実在する `article_index` のみを重複なく選ぶこと。\n"
    "2. `headline`（1行目）は【カテゴリ】から始まるキャッチーで具体的な技術見出しにすること"
    "（例: 【災害救助ロボ】ETHチューリッヒ、通信途絶の地下崩壊現場で中継器を投下する4足歩行ロボを開発）。\n"
    "3. `body`（2〜3行目）は『なぜ今これが重要か（現場のどの課題を解決するか）』を1〜2文で要約すること。\n"
    "4. `headline` と `body` にはURLやハッシュタグを含めないこと（URLは最終行にプログラムが自動付与する）。\n"
    "5. 文字数厳守: URL（半角23文字＝全角11.5文字換算）と改行を含めて全体が必ず全角140文字（半角280カウント）"
    "以内に収まるよう、`headline` と `body` の合計を全角115文字（半角230カウント）以内を目安に簡潔に書くこと。"
)


def _build_curation_prompt(
    candidates: Sequence[ValidatedArticle],
    limit: int,
) -> str:
    lines: list[str] = [
        f"以下の生存確認済み候補記事（全{len(candidates)}件）から、"
        f"防災実務・技術革新へのインパクトが最も高い上位{limit}件を選定してください。",
        "防災・災害対応・緊急通信・衛星観測・救助ロボティクス等への関連性と具体性が高い記事を優先し、"
        "無関係な一般IT・企業決算記事は避けてください。",
        "",
        "--- 候補記事リスト ---",
    ]
    for idx, item in enumerate(candidates):
        art = item.article
        summary = art.summary or "(概要なし)"
        kw = ", ".join(art.matched_keywords[:6])
        lines.append(
            f"[{idx}] ({art.region} / {art.source_name} / {art.published_at.isoformat()})\n"
            f"Title: {art.title}\n"
            f"Keywords: {kw}\n"
            f"Summary: {summary}\n"
        )
    return "\n".join(lines)


def _build_shorten_prompt(overflows: Sequence[tuple[int, PostDraft]]) -> str:
    lines: list[str] = [
        "以下のX投稿原稿は、URL（半角23文字換算）と改行を含めるとXの上限（全角140文字＝半角280カウント）を超過しています。",
        "事実関係と【カテゴリ】見出しフォーマットを保ったまま、各原稿の `headline` と `body` の合計を",
        "必ず全角115文字（半角230カウント）以内に短縮してください。",
        "",
    ]
    for item_idx, draft in overflows:
        current_weight = count_x_weighted_length(draft.render())
        lines.append(
            f"[item_index={item_idx}] 現在={current_weight}/280\n"
            f"headline: {draft.headline}\n"
            f"body: {draft.body}\n"
        )
    return "\n".join(lines)


def _extract_error_status_code(exc: Exception) -> int | None:
    if isinstance(exc, genai_errors.APIError) and isinstance(exc.code, int):
        return exc.code

    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val

    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None)
    if isinstance(resp_status, int):
        return resp_status
    return None


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True if an exception indicates a transient 503 UNAVAILABLE or 429 rate-limit error."""
    status_code = _extract_error_status_code(exc)
    if status_code in RETRYABLE_HTTP_STATUS_CODES:
        return True

    message = str(exc).lower()
    return any(marker in message for marker in RETRYABLE_ERROR_MARKERS)


def is_model_not_found_error(exc: Exception) -> bool:
    """Return True if an exception indicates a 404 NOT_FOUND (invalid/deprecated model)."""
    if _extract_error_status_code(exc) == 404:
        return True

    message = str(exc).lower()
    return any(marker in message for marker in MODEL_NOT_FOUND_MARKERS)


def _resolve_model_chain(
    primary_model: str | None,
    fallback_models: Sequence[str] | None,
) -> list[str]:
    primary = (primary_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    if fallback_models is not None:
        raw_fallbacks: Sequence[str] = fallback_models
    else:
        env_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
        if env_fallbacks:
            raw_fallbacks = [m.strip() for m in env_fallbacks.split(",") if m.strip()]
        else:
            raw_fallbacks = FALLBACK_GEMINI_MODELS

    chain: list[str] = []
    for candidate in (primary, *raw_fallbacks):
        cleaned = candidate.strip()
        if cleaned and cleaned not in chain:
            chain.append(cleaned)
    return chain


def _generate_with_retry_and_fallback(
    client: StructuredContentClient,
    *,
    models: Sequence[str],
    system_instruction: str,
    prompt: str,
    response_schema: type[BaseModel],
    max_retries_per_model: int = DEFAULT_MAX_RETRIES_PER_MODEL,
    base_retry_delay: float = DEFAULT_BASE_RETRY_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """Call Gemini Structured Outputs with backoff retries on 503/429 and model fallback.

    On 404 NOT_FOUND, immediately falls back to the next model without wasting retries.

    Returns:
        Tuple of `(raw_json_text, used_model_name)`.
    """
    if not models:
        raise ValueError("At least one Gemini model must be provided.")

    last_error: Exception | None = None
    attempts_per_model = max(1, max_retries_per_model + 1)

    for model_idx, model_name in enumerate(models):
        for attempt in range(attempts_per_model):
            try:
                raw_json = client.generate_structured(
                    model=model_name,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    response_schema=response_schema,
                )
                return raw_json, model_name
            except Exception as exc:
                if is_model_not_found_error(exc):
                    last_error = exc
                    if model_idx < len(models) - 1:
                        next_model = models[model_idx + 1]
                        logger.warning(
                            "Gemini model %s returned 404 NOT_FOUND (%s). "
                            "Immediately falling back to %s.",
                            model_name,
                            exc,
                            next_model,
                        )
                    else:
                        logger.error(
                            "All Gemini models exhausted (%s); last error: %s",
                            ", ".join(models),
                            exc,
                        )
                    break

                if not is_retryable_gemini_error(exc):
                    raise

                last_error = exc
                if attempt < attempts_per_model - 1:
                    delay = base_retry_delay * (2**attempt)
                    logger.warning(
                        "Gemini API transient error on %s (attempt %d/%d): %s. "
                        "Retrying in %.1fs...",
                        model_name,
                        attempt + 1,
                        attempts_per_model,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        sleep_fn(delay)
                elif model_idx < len(models) - 1:
                    next_model = models[model_idx + 1]
                    logger.warning(
                        "Gemini model %s exhausted %d attempts (%s). Falling back to %s.",
                        model_name,
                        attempts_per_model,
                        exc,
                        next_model,
                    )
                else:
                    logger.error(
                        "All Gemini models exhausted (%s); last error: %s",
                        ", ".join(models),
                        exc,
                    )

    if last_error is not None:
        raise last_error
    raise RuntimeError("Gemini generation failed without an explicit exception.")


def curate_articles(
    candidates: Sequence[ValidatedArticle],
    *,
    limit: int = 3,
    api_key: str | None = None,
    model: str | None = None,
    fallback_models: Sequence[str] | None = None,
    max_retries_per_model: int = DEFAULT_MAX_RETRIES_PER_MODEL,
    base_retry_delay: float = DEFAULT_BASE_RETRY_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: StructuredContentClient | None = None,
) -> list[PostDraft]:
    """Select top `limit` disaster-tech articles via Gemini Structured Outputs.

    Retries with exponential backoff on 503 UNAVAILABLE / 429 errors, falls back across
    secondary Gemini models if retries are exhausted, verifies X weighted character limit
    (<= 280), retries shortening once on overflow, and safely trims if still over limit.
    """
    if not candidates or limit <= 0:
        return []

    target_limit = min(limit, len(candidates))
    model_chain = _resolve_model_chain(model, fallback_models)

    active_client: StructuredContentClient
    if client is not None:
        active_client = client
    else:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in environment or .env."
            )
        active_client = GeminiClientAdapter(api_key=resolved_key)

    prompt = _build_curation_prompt(candidates, target_limit)
    raw_json, active_model = _generate_with_retry_and_fallback(
        active_client,
        models=model_chain,
        system_instruction=SYSTEM_INSTRUCTION,
        prompt=prompt,
        response_schema=CuratedSelection,
        max_retries_per_model=max_retries_per_model,
        base_retry_delay=base_retry_delay,
        sleep_fn=sleep_fn,
    )
    selection = CuratedSelection.model_validate_json(raw_json)

    drafts: list[PostDraft] = []
    seen_indices: set[int] = set()
    for item in selection.items:
        idx = item.article_index
        if idx < 0 or idx >= len(candidates) or idx in seen_indices:
            logger.warning("Skipping invalid or duplicate article_index=%s from Gemini", idx)
            continue
        seen_indices.add(idx)
        validated = candidates[idx]
        drafts.append(
            PostDraft(
                headline=_clean_single_line(item.headline),
                body=_clean_body(item.body),
                url=validated.final_url,
                source_name=validated.article.source_name,
                region=validated.article.region,
                published_at=validated.article.published_at,
            )
        )
        if len(drafts) >= target_limit:
            break

    if not drafts:
        return []

    # Check X weighted length and retry shortening once if any draft overflows
    overflows: list[tuple[int, PostDraft]] = [
        (i, draft)
        for i, draft in enumerate(drafts)
        if count_x_weighted_length(draft.render()) > X_MAX_WEIGHTED_LENGTH
    ]

    if overflows:
        logger.info(
            "%d draft(s) exceeded X weighted limit (%d); requesting shortening retry.",
            len(overflows),
            X_MAX_WEIGHTED_LENGTH,
        )
        # Prefer whichever model just succeeded, keeping remaining fallbacks available
        shorten_chain = [active_model, *[m for m in model_chain if m != active_model]]
        try:
            shorten_json, _ = _generate_with_retry_and_fallback(
                active_client,
                models=shorten_chain,
                system_instruction=SYSTEM_INSTRUCTION,
                prompt=_build_shorten_prompt(overflows),
                response_schema=ShortenedSelection,
                max_retries_per_model=max_retries_per_model,
                base_retry_delay=base_retry_delay,
                sleep_fn=sleep_fn,
            )
            shortened = ShortenedSelection.model_validate_json(shorten_json)
            for s_item in shortened.items:
                if 0 <= s_item.item_index < len(drafts):
                    drafts[s_item.item_index] = drafts[s_item.item_index].model_copy(
                        update={
                            "headline": _clean_single_line(s_item.headline),
                            "body": _clean_body(s_item.body),
                        }
                    )
        except Exception as exc:
            logger.warning("Shortening retry failed (%s); falling back to safe trim.", exc)

    # Guarantee every returned draft strictly obeys X's 280 weighted limit
    return [trim_post_draft_to_x_limit(draft) for draft in drafts]
