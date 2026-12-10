"""Discord Webhook notification formatting and async delivery."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Sequence

import httpx

from bousai_tech_radar.models import PostDraft

logger = logging.getLogger(__name__)

DISCORD_MAX_CONTENT_LENGTH = 2000


def format_discord_messages(
    drafts: Sequence[PostDraft],
    *,
    run_at: datetime | None = None,
    include_header: bool = True,
) -> list[str]:
    """Format curated drafts into mobile copy-friendly Discord messages.

    Each curated article is formatted as an independent message containing only
    the ready-to-post X text (headline, summary, verified URL), allowing users
    to copy a full post with a single tap on Discord mobile.
    """
    if not drafts:
        return []

    messages: list[str] = []
    if include_header:
        ts = (run_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        date_label = ts.strftime("%Y-%m-%d %H:%M UTC")
        messages.append(
            f"📡 **Bousai Tech Radar** ({date_label} / 厳選 {len(drafts)} 件)\n"
            "各メッセージを長押し →「テキストをコピー」でそのままXに投稿できます。"
        )

    for draft in drafts:
        rendered = draft.render()
        if len(rendered) > DISCORD_MAX_CONTENT_LENGTH:
            rendered = rendered[: DISCORD_MAX_CONTENT_LENGTH - 1] + "…"
        messages.append(rendered)

    return messages


async def _post_single_message(
    client: httpx.AsyncClient,
    webhook_url: str,
    content: str,
    *,
    timeout: float = 15.0,
    max_retries: int = 2,
) -> None:
    payload = {"content": content}
    for attempt in range(max_retries + 1):
        response = await client.post(webhook_url, json=payload, timeout=timeout)
        if response.status_code in (200, 204):
            return
        if response.status_code == 429 and attempt < max_retries:
            retry_after = 1.0
            try:
                body = response.json()
                if isinstance(body, dict) and isinstance(body.get("retry_after"), (int, float)):
                    retry_after = max(0.2, float(body["retry_after"]))
            except ValueError:
                pass
            logger.warning("Discord rate limited (429); retrying after %.2fs", retry_after)
            await asyncio.sleep(retry_after)
            continue

        raise httpx.HTTPStatusError(
            f"Discord webhook failed with status {response.status_code}: {response.text[:200]}",
            request=response.request,
            response=response,
        )


async def send_discord_notifications(
    webhook_url: str,
    drafts: Sequence[PostDraft],
    *,
    run_at: datetime | None = None,
    include_header: bool = True,
    timeout: float = 15.0,
    inter_message_delay: float = 0.5,
    client: httpx.AsyncClient | None = None,
) -> int:
    """Send curated drafts to a Discord Webhook as separate copy-friendly messages.

    Returns:
        Number of Discord messages successfully sent.
    """
    cleaned_url = webhook_url.strip()
    if not cleaned_url:
        raise ValueError("DISCORD_WEBHOOK_URL is empty.")

    messages = format_discord_messages(
        drafts,
        run_at=run_at,
        include_header=include_header,
    )
    if not messages:
        return 0

    async def _send_all(active_client: httpx.AsyncClient) -> int:
        sent = 0
        for idx, msg in enumerate(messages):
            await _post_single_message(
                active_client,
                cleaned_url,
                msg,
                timeout=timeout,
            )
            sent += 1
            if idx < len(messages) - 1 and inter_message_delay > 0:
                await asyncio.sleep(inter_message_delay)
        return sent

    if client is not None:
        return await _send_all(client)

    async with httpx.AsyncClient() as managed_client:
        return await _send_all(managed_client)
