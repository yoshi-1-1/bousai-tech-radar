"""CLI entrypoint for bousai-tech-radar."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Sequence

from bousai_tech_radar.curator import (
    X_MAX_WEIGHTED_LENGTH,
    StructuredContentClient,
    count_x_weighted_length,
    curate_articles,
)
from bousai_tech_radar.fetcher import fetch_all_articles, load_sources
from bousai_tech_radar.models import PostDraft
from bousai_tech_radar.notifier import send_discord_notifications
from bousai_tech_radar.storage import HistoryStore
from bousai_tech_radar.validator import validate_articles

logger = logging.getLogger(__name__)


def _default_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "config" / "sources.json").exists():
        return cwd
    return Path(__file__).resolve().parent.parent.parent


def load_dotenv_file(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from `.env` into `os.environ` without overriding."""
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    except OSError as exc:
        logger.warning("Could not read .env file %s: %s", env_path, exc)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    root = _default_project_root()
    parser = argparse.ArgumentParser(
        prog="bousai-tech-radar",
        description="Global disaster-tech news curation and Discord notification CLI.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print curated posts to stdout without sending to Discord or updating history.",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=24,
        help="Lookback window in hours for RSS articles (default: 24).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum number of top articles to curate (default: 3).",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=root / "config" / "sources.json",
        help="Path to RSS sources JSON file.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=root / "data" / "history.json",
        help="Path to notified URL history JSON file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Override Gemini model name "
            "(defaults to GEMINI_MODEL env var or gemini-3.5-flash-lite)."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser


def _print_dry_run_output(drafts: Sequence[PostDraft]) -> None:
    print(f"\n=== Bousai Tech Radar (DRY RUN: {len(drafts)} post(s)) ===\n")
    for idx, draft in enumerate(drafts, start=1):
        rendered = draft.render()
        weight = count_x_weighted_length(rendered)
        header = (
            f"--- [{idx}/{len(drafts)}] {draft.region} / {draft.source_name} "
            f"(X weight: {weight}/{X_MAX_WEIGHTED_LENGTH}) ---"
        )
        print(header)
        print(rendered)
        print()


async def run_pipeline(
    *,
    sources_path: Path,
    history_path: Path,
    hours: int = 24,
    limit: int = 3,
    dry_run: bool = False,
    model: str | None = None,
    gemini_api_key: str | None = None,
    discord_webhook_url: str | None = None,
    curator_client: StructuredContentClient | None = None,
) -> list[PostDraft]:
    """Execute the end-to-end fetch -> validate -> curate -> notify/save pipeline."""
    if hours <= 0:
        raise ValueError("--hours must be a positive integer.")
    if limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    sources = load_sources(sources_path)
    history = HistoryStore(history_path)
    history.load()

    logger.info("Fetching articles from %d sources (last %dh)...", len(sources), hours)
    candidates = await fetch_all_articles(
        sources,
        hours=hours,
        known_urls=history.urls,
    )
    logger.info("Fetched %d keyword-matched candidate article(s).", len(candidates))
    if not candidates:
        print("No new disaster-tech candidate articles found in the specified window.")
        return []

    validated = await validate_articles(
        candidates,
        known_urls=history.urls,
    )
    logger.info("Validated %d live, non-paywall article(s).", len(validated))
    if not validated:
        print("No candidate articles passed strict 200 OK / non-paywall validation.")
        return []

    drafts = curate_articles(
        validated,
        limit=limit,
        api_key=gemini_api_key,
        model=model,
        client=curator_client,
    )
    logger.info("Curated %d post draft(s).", len(drafts))
    if not drafts:
        print("No disaster-tech articles were selected by the curator.")
        return []

    if dry_run:
        _print_dry_run_output(drafts)
        return drafts

    webhook_url = (
        discord_webhook_url
        if discord_webhook_url is not None
        else os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    )
    if not webhook_url:
        raise ValueError(
            "DISCORD_WEBHOOK_URL is not set. Use --dry-run or configure DISCORD_WEBHOOK_URL."
        )

    sent_count = await send_discord_notifications(webhook_url, drafts)
    logger.info("Sent %d message(s) to Discord.", sent_count)

    # Persist both final resolved URLs and original RSS URLs for strict idempotency
    url_map = {item.final_url: item.article.normalized_url for item in validated}
    urls_to_record: list[str] = []
    for draft in drafts:
        urls_to_record.append(draft.url)
        orig_url = url_map.get(draft.url)
        if orig_url:
            urls_to_record.append(orig_url)

    added = history.add(urls_to_record)
    history.save()
    logger.info("Recorded %d URL(s) in %s.", added, history_path)
    return drafts


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    root = _default_project_root()
    load_dotenv_file(root / ".env")

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        asyncio.run(
            run_pipeline(
                sources_path=args.sources,
                history_path=args.history,
                hours=args.hours,
                limit=args.limit,
                dry_run=args.dry_run,
                model=args.model,
            )
        )
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unhandled error during pipeline execution: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
