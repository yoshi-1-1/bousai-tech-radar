"""URL normalization, deduplication, and persistent history storage."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

logger = logging.getLogger(__name__)

TRACKING_QUERY_PREFIXES: tuple[str, ...] = (
    "utm_",
    "fbclid",
    "gclid",
    "yclid",
    "mc_",
    "icid",
    "ito",
    "ref",
    "referrer",
    "source",
    "campaign",
    "rss",
    "feed",
    "ocid",
    "s_cid",
    "cmpid",
    "smid",
    "spm",
    "share",
    "from",
    "ns_",
    "_hs",
    "hsctatracking",
    "mkt_tok",
    "igshid",
)

TRACKING_QUERY_EXACT: frozenset[str] = frozenset(
    {
        "ref",
        "source",
        "src",
        "s",
        "fbclid",
        "gclid",
        "yclid",
        "dclid",
        "msclkid",
        "twclid",
        "mc_cid",
        "mc_eid",
        "guccounter",
        "guce_referrer",
        "guce_referrer_sig",
        "mod",
        "ncid",
        "sr_share",
        "sref",
        "partner",
    }
)


def _is_tracking_param(param_name: str) -> bool:
    lower = param_name.lower()
    if lower in TRACKING_QUERY_EXACT:
        return True
    return any(lower.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES)


def normalize_url(url: str) -> str:
    """Normalize a URL by removing tracking params, fragments, and redundant formatting.

    Args:
        url: Raw HTTP/HTTPS URL string.

    Returns:
        Canonicalized URL string suitable for idempotent deduplication.
    """
    raw = url.strip()
    parts = urlsplit(raw)

    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    port = parts.port

    # Omit default ports (80 for http, 443 for https)
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    # Preserve authentication info if present (rare for news URLs)
    if parts.username:
        auth = parts.username
        if parts.password:
            auth = f"{auth}:{parts.password}"
        netloc = f"{auth}@{netloc}"

    # Normalize path: strip trailing slash unless it is the root path
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Filter out tracking parameters and sort remaining query items deterministically
    query_items = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not _is_tracking_param(k)
    ]
    query_items.sort(key=lambda item: (item[0], item[1]))
    cleaned_query = urlencode(query_items, doseq=True)

    # Always strip fragment (#...)
    return urlunsplit((scheme, netloc, path, cleaned_query, ""))


class HistoryStore:
    """JSON-backed store of normalized notified article URLs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._urls: set[str] = set()
        self._ordered_urls: list[str] = []

    def load(self) -> set[str]:
        """Load persisted URLs from disk. Returns an empty set if missing or invalid."""
        if not self.path.exists():
            self._urls = set()
            self._ordered_urls = []
            return set()

        try:
            raw_text = self.path.read_text(encoding="utf-8").strip()
            if not raw_text:
                data: object = []
            else:
                data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load history file %s: %s", self.path, exc)
            self._urls = set()
            self._ordered_urls = []
            return set()

        if not isinstance(data, list):
            logger.warning(
                "History file %s does not contain a JSON list; resetting in memory.",
                self.path,
            )
            self._urls = set()
            self._ordered_urls = []
            return set()

        seen: set[str] = set()
        ordered: list[str] = []
        for item in data:
            if isinstance(item, str) and item.strip():
                norm = normalize_url(item)
                if norm not in seen:
                    seen.add(norm)
                    ordered.append(norm)

        self._urls = seen
        self._ordered_urls = ordered
        return set(self._urls)

    def contains(self, url: str) -> bool:
        """Check whether the normalized form of `url` is already recorded."""
        return normalize_url(url) in self._urls

    def add(self, urls: Iterable[str]) -> int:
        """Add URLs (normalized) into memory. Returns the number of newly added URLs."""
        added = 0
        for url in urls:
            norm = normalize_url(url)
            if norm not in self._urls:
                self._urls.add(norm)
                self._ordered_urls.append(norm)
                added += 1
        return added

    def save(self) -> None:
        """Persist recorded normalized URLs to disk as formatted JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._ordered_urls, ensure_ascii=False, indent=2) + "\n"
        self.path.write_text(payload, encoding="utf-8")

    @property
    def urls(self) -> frozenset[str]:
        """Immutable view of currently loaded normalized URLs."""
        return frozenset(self._urls)
