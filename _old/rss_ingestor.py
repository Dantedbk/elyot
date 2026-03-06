"""
RSS ingestor (Meridian-style): fetch feeds, parse, store new items, return IDs for queue.
"""

import random
import time
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import feedparser
import requests

from database import (
    get_sources_due,
    insert_ingested_items,
    update_source_last_checked,
)

USER_AGENTS = [
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
]
TRACKING_PARAMS = frozenset({"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"})


def _clean_url(url: str) -> str:
    try:
        p = urlparse(url)
        q = parse_qs(p.query, keep_blank_values=True)
        q_clean = {k: v for k, v in q.items() if k.lower() not in TRACKING_PARAMS}
        new_query = urlencode(q_clean, doseq=True)
        return urlunparse((p.scheme, p.netloc, p.path, p.params, new_query, p.fragment))
    except Exception:
        return url


def _parse_feed(xml: str, feed_url: str) -> list[dict]:
    """Parse RSS/Atom XML into list of {id, link, title, published_at}."""
    parsed = feedparser.parse(xml)
    out = []
    for e in parsed.entries:
        link = getattr(e, "link", None) or (e.get("links") or [{}])[0].get("href")
        if not link:
            continue
        link = _clean_url(link.strip())
        item_id = getattr(e, "id", None) or getattr(e, "guid", None) or link
        if isinstance(item_id, dict):
            item_id = item_id.get("content", link)
        title = (e.get("title") or "").strip() or "Untitled"
        pub = e.get("published_parsed") or e.get("updated_parsed")
        published_at = None
        if pub:
            try:
                published_at = time.strftime("%Y-%m-%d %H:%M:%S", pub)
            except Exception:
                pass
        out.append({"id": str(item_id), "link": link, "title": title, "published_at": published_at})
    return out


def fetch_feed(feed_url: str) -> str | None:
    """Fetch feed XML; return None on failure."""
    try:
        r = requests.get(
            feed_url,
            headers={"User-Agent": random.choice(USER_AGENTS), "Referer": "https://www.google.com/"},
            timeout=30,
        )
        r.raise_for_status()
        return r.text
    except requests.RequestException:
        return None


def ingest_source(source: dict) -> list[int]:
    """
    Fetch one source's feed, parse, insert new items. Update last_checked.
    Returns list of newly inserted ingested_items ids.
    """
    feed_url = source["feed_url"]
    xml = fetch_feed(feed_url)
    if not xml:
        return []
    items = _parse_feed(xml, feed_url)
    if not items:
        update_source_last_checked(source["id"])
        return []
    inserted = insert_ingested_items(source["id"], items)
    update_source_last_checked(source["id"])
    return inserted


def ingest_all_due(limit_sources: int | None = None) -> list[int]:
    """Run ingestion for due sources; return all new item ids. limit_sources caps how many sources to process."""
    sources = get_sources_due()
    if limit_sources is not None and limit_sources > 0:
        sources = sources[:limit_sources]
    all_ids = []
    for s in sources:
        all_ids.extend(ingest_source(s))
    return all_ids
