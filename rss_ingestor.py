"""
RSS ingestor — fetch and parse feeds, insert new articles.
Handles feed health tracking (consecutive failures), URL deduplication via hash,
and configurable polling intervals per source.
"""

import logging
import re
from datetime import datetime, timezone
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

import feedparser
import requests

import database as db

log = logging.getLogger(__name__)

# User-agent rotation
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/17.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
]
_ua_idx = 0

# Tracking param patterns to strip from URLs
_TRACKING_PARAMS = re.compile(
    r"^(utm_|fbclid|gclid|mc_|_ga|ref|source|__twitter|__hn)", re.IGNORECASE
)


def _rotate_ua() -> str:
    global _ua_idx
    ua = _USER_AGENTS[_ua_idx % len(_USER_AGENTS)]
    _ua_idx += 1
    return ua


def clean_url(url: str) -> str:
    """Strip tracking params and fragments from URL."""
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=False)
    cleaned = {k: v for k, v in params.items() if not _TRACKING_PARAMS.match(k)}
    return urlunparse((
        parsed.scheme, parsed.netloc, parsed.path,
        parsed.params, urlencode(cleaned, doseq=True), ""
    ))


def _parse_published(entry: dict) -> str | None:
    """Extract and normalize published date from feed entry."""
    for field in ("published_parsed", "updated_parsed"):
        ts = entry.get(field)
        if ts:
            try:
                dt = datetime(*ts[:6], tzinfo=timezone.utc)
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                pass
    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            return raw[:50]
    return None


def fetch_feed(feed_url: str, timeout: int = 15) -> str | None:
    """Fetch raw XML from feed URL."""
    try:
        resp = requests.get(
            feed_url,
            headers={"User-Agent": _rotate_ua()},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as e:
        log.warning("Feed fetch failed %s: %s", feed_url, e)
        return None


def parse_feed(xml: str) -> list[dict]:
    """Parse RSS/Atom XML into list of article dicts."""
    feed = feedparser.parse(xml)
    items = []
    for entry in feed.entries:
        link = entry.get("link", "").strip()
        if not link:
            continue
        link = clean_url(link)
        title = entry.get("title", "").strip()
        published_at = _parse_published(entry)
        items.append({
            "url": link,
            "title": title or None,
            "published_at": published_at,
        })
    return items


def ingest_source(source: dict) -> list[int]:
    """Fetch one feed, parse, insert new articles. Returns list of new article IDs."""
    source_id = source["id"]
    feed_url = source["feed_url"]

    xml = fetch_feed(feed_url)
    if xml is None:
        db.mark_source_checked(source_id, failed=True)
        return []

    items = parse_feed(xml)
    if not items:
        db.mark_source_checked(source_id, failed=False)
        return []

    new_ids = db.insert_articles(source_id, items)
    db.mark_source_checked(source_id, failed=False)
    log.info("Ingested %d new from %s (%d parsed)", len(new_ids), source["name"], len(items))
    return new_ids


def ingest_all_due() -> list[int]:
    """Run ingestion for all due sources. Returns all new article IDs."""
    from config import RSS
    sources = db.get_sources_due()

    # Skip sources with too many consecutive failures
    healthy = [s for s in sources if s["consecutive_failures"] < RSS.max_consecutive_failures]
    if len(healthy) < len(sources):
        skipped = len(sources) - len(healthy)
        log.warning("Skipping %d unhealthy sources (>%d consecutive failures)",
                     skipped, RSS.max_consecutive_failures)

    all_new = []
    for source in healthy:
        try:
            new_ids = ingest_source(source)
            all_new.extend(new_ids)
        except Exception:
            log.exception("Error ingesting source %s", source.get("name"))
            db.mark_source_checked(source["id"], failed=True)
    return all_new
