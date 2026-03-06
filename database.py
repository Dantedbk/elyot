"""
SQLite schema and helpers for RSS pipeline (Meridian-style).
Tables: data_sources (RSS feeds), ingested_items (articles from feeds).
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent / "data" / "meridian.db"
FEEDS_PATH = Path(__file__).parent / "feeds.json"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    cur = conn.execute(f"PRAGMA table_info({table})")
    return any(r[1] == column for r in cur.fetchall())


def init_db() -> None:
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS data_sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            feed_url TEXT NOT NULL UNIQUE,
            scrape_frequency_minutes INTEGER NOT NULL DEFAULT 240,
            rss_paywall INTEGER NOT NULL DEFAULT 0,
            credibility TEXT,
            last_checked TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS ingested_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_source_id INTEGER NOT NULL REFERENCES data_sources(id),
            item_id_from_source TEXT NOT NULL,
            url_to_original TEXT NOT NULL,
            display_title TEXT,
            published_at TEXT,
            status TEXT DEFAULT 'NEW',
            content_body_text TEXT,
            processed_at TEXT,
            ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
            fail_reason TEXT,
            UNIQUE(data_source_id, item_id_from_source)
        );
        CREATE INDEX IF NOT EXISTS idx_ingested_status ON ingested_items(status);
        CREATE INDEX IF NOT EXISTS idx_ingested_source ON ingested_items(data_source_id);
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            total_articles INTEGER NOT NULL,
            total_sources INTEGER NOT NULL,
            used_articles INTEGER NOT NULL,
            used_sources INTEGER NOT NULL,
            tldr TEXT,
            clustering_params TEXT,
            model_author TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS newsletter (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
    """)
    for col in ("embedding_text", "analysis_payload", "embedding"):
        if not _column_exists(conn, "ingested_items", col):
            conn.execute(f"ALTER TABLE ingested_items ADD COLUMN {col} TEXT")
    conn.commit()
    conn.close()


def load_feeds_into_sources() -> int:
    """Load feeds.json into data_sources; return count inserted."""
    if not FEEDS_PATH.exists():
        return 0
    feeds = json.loads(FEEDS_PATH.read_text(encoding="utf-8"))
    conn = _get_conn()
    cur = conn.cursor()
    n = 0
    for f in feeds:
        cur.execute(
            """INSERT OR IGNORE INTO data_sources (name, feed_url, scrape_frequency_minutes, rss_paywall, credibility)
               VALUES (?, ?, ?, ?, ?)""",
            (
                f.get("name", ""),
                f["url"],
                int(f.get("scrape_frequency_minutes", 240)),
                1 if f.get("rss_paywall") else 0,
                f.get("credibility"),
            ),
        )
        if cur.rowcount:
            n += 1
    conn.commit()
    conn.close()
    return n


def get_sources_due() -> list[dict[str, Any]]:
    """Return sources that are due for a check (last_checked + scrape_frequency)."""
    conn = _get_conn()
    cur = conn.execute("""
        SELECT id, name, feed_url, scrape_frequency_minutes, rss_paywall, credibility
        FROM data_sources
        WHERE last_checked IS NULL
           OR datetime(last_checked) <= datetime('now', '-' || scrape_frequency_minutes || ' minutes')
        ORDER BY last_checked IS NULL DESC, last_checked ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def update_source_last_checked(source_id: int) -> None:
    conn = _get_conn()
    conn.execute("UPDATE data_sources SET last_checked = datetime('now') WHERE id = ?", (source_id,))
    conn.commit()
    conn.close()


def insert_ingested_items(source_id: int, items: list[dict]) -> list[int]:
    """Insert items; return list of newly inserted row ids."""
    conn = _get_conn()
    cur = conn.cursor()
    inserted = []
    for it in items:
        cur.execute("""
            INSERT OR IGNORE INTO ingested_items (data_source_id, item_id_from_source, url_to_original, display_title, published_at, status)
            VALUES (?, ?, ?, ?, ?, 'NEW')
        """, (source_id, it["id"], it["link"], it.get("title"), it.get("published_at")))
        if cur.rowcount:
            inserted.append(cur.lastrowid)
    conn.commit()
    conn.close()
    return inserted


def get_pending_item_ids(limit: int = 50) -> list[tuple[int, str]]:
    """Return (id, url_to_original) for items with status NEW, for processing."""
    conn = _get_conn()
    cur = conn.execute(
        "SELECT id, url_to_original FROM ingested_items WHERE status = 'NEW' ORDER BY ingested_at ASC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    return [(r[0], r[1]) for r in rows]


def get_items_by_ids(item_ids: list[int]) -> list[tuple[int, str]]:
    """Return (id, url_to_original) for given ids."""
    if not item_ids:
        return []
    conn = _get_conn()
    placeholders = ",".join("?" * len(item_ids))
    cur = conn.execute(
        f"SELECT id, url_to_original FROM ingested_items WHERE id IN ({placeholders})",
        item_ids,
    )
    rows = cur.fetchall()
    conn.close()
    return [(r[0], r[1]) for r in rows]


def mark_processed(item_id: int, content_body_text: str | None, fail_reason: str | None = None) -> None:
    status = "PROCESSED" if content_body_text else "FAILED_FETCH"
    conn = _get_conn()
    conn.execute(
        "UPDATE ingested_items SET status = ?, content_body_text = ?, processed_at = datetime('now'), fail_reason = ? WHERE id = ?",
        (status, content_body_text, fail_reason, item_id),
    )
    conn.commit()
    conn.close()


def get_ingested_items(limit: int = 100, status: str | None = None) -> list[dict]:
    conn = _get_conn()
    if status:
        cur = conn.execute(
            "SELECT * FROM ingested_items WHERE status = ? ORDER BY ingested_at DESC LIMIT ?",
            (status, limit),
        )
    else:
        cur = conn.execute("SELECT * FROM ingested_items ORDER BY ingested_at DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_sources() -> list[dict]:
    conn = _get_conn()
    cur = conn.execute("SELECT * FROM data_sources ORDER BY name")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_sources_with_stats(days: int = 7) -> list[dict]:
    """Return all sources with article_count_7d and last_checked."""
    conn = _get_conn()
    cur = conn.execute("""
        SELECT s.*,
               (SELECT COUNT(*) FROM ingested_items i
                WHERE i.data_source_id = s.id AND i.ingested_at >= datetime('now', ?)) AS article_count_7d
        FROM data_sources s
        ORDER BY s.name
    """, (f"-{days} days",))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def update_item_embedding(
    item_id: int,
    embedding_text: str | None,
    analysis_payload: str | None,
    embedding: str | None,
) -> None:
    """Store LLM representation and embedding for an ingested item."""
    conn = _get_conn()
    conn.execute(
        "UPDATE ingested_items SET embedding_text = ?, analysis_payload = ?, embedding = ? WHERE id = ?",
        (embedding_text, analysis_payload, embedding, item_id),
    )
    conn.commit()
    conn.close()


def get_last_report() -> dict | None:
    conn = _get_conn()
    cur = conn.execute("SELECT * FROM reports ORDER BY created_at DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def insert_report(
    title: str,
    content: str,
    total_articles: int,
    total_sources: int,
    used_articles: int,
    used_sources: int,
    tldr: str | None = None,
    clustering_params: str | None = None,
    model_author: str | None = None,
    created_at: str | None = None,
) -> int:
    conn = _get_conn()
    cur = conn.execute(
        """INSERT INTO reports (title, content, total_articles, total_sources, used_articles, used_sources, tldr, clustering_params, model_author, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, datetime('now')))""",
        (title, content, total_articles, total_sources, used_articles, used_sources, tldr, clustering_params, model_author, created_at),
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid or 0


def list_reports(limit: int = 50) -> list[dict]:
    conn = _get_conn()
    cur = conn.execute("SELECT * FROM reports ORDER BY created_at DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def _escape_like(s: str, escape: str = "\\") -> str:
    """Escape % and _ for SQL LIKE; use with ESCAPE clause."""
    return (s or "").replace(escape, escape + escape).replace("%", escape + "%").replace("_", escape + "_")


def get_report_by_slug_or_date(slug_or_date: str) -> dict | None:
    """Find report by date slug (yyyy-mm-dd) or date substring in created_at."""
    conn = _get_conn()
    like_arg = f"%{_escape_like(slug_or_date)}%"
    cur = conn.execute(
        "SELECT * FROM reports WHERE date(created_at) = ? OR created_at LIKE ? ESCAPE '\\' ORDER BY created_at DESC LIMIT 1",
        (slug_or_date, like_arg),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_events_for_date(start_iso: str, end_iso: str) -> tuple[list[dict], list[dict]]:
    """Return (sources, events) for ingested_items with embedding in [start, end]. Events have id, sourceId, url, title, publishDate, embedding, createdAt."""
    conn = _get_conn()
    cur_sources = conn.execute("SELECT id, name FROM data_sources ORDER BY name")
    sources = [dict(r) for r in cur_sources.fetchall()]
    cur = conn.execute(
        """SELECT id, data_source_id, url_to_original, display_title, published_at, embedding, ingested_at
           FROM ingested_items
           WHERE embedding IS NOT NULL AND embedding != '' AND processed_at IS NOT NULL
             AND published_at >= ? AND published_at <= ?""",
        (start_iso, end_iso),
    )
    events = []
    for r in cur.fetchall():
        emb = None
        if r[5]:
            try:
                emb = json.loads(r[5])
            except (json.JSONDecodeError, TypeError):
                pass
        events.append({
            "id": r[0],
            "sourceId": r[1],
            "url": r[2],
            "title": r[3],
            "publishDate": r[4],
            "contentFileKey": None,
            "embedding": emb,
            "createdAt": r[6],
        })
    conn.close()
    return sources, events


def subscribe_newsletter(email: str) -> bool:
    """Insert email; return True if inserted, False if duplicate."""
    conn = _get_conn()
    try:
        conn.execute("INSERT OR IGNORE INTO newsletter (email) VALUES (?)", (email.strip(),))
        conn.commit()
        inserted = conn.total_changes > 0
    finally:
        conn.close()
    return inserted


def create_source(
    name: str,
    feed_url: str,
    scrape_frequency_minutes: int = 240,
    rss_paywall: bool = False,
    credibility: str | None = None,
) -> int:
    conn = _get_conn()
    cur = conn.execute(
        """INSERT INTO data_sources (name, feed_url, scrape_frequency_minutes, rss_paywall, credibility)
           VALUES (?, ?, ?, ?, ?)""",
        (name, feed_url, scrape_frequency_minutes, 1 if rss_paywall else 0, credibility),
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid or 0


def delete_source(source_id: int) -> bool:
    conn = _get_conn()
    cur = conn.execute("DELETE FROM data_sources WHERE id = ?", (source_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def get_source_with_stats(source_id: int, days: int = 7) -> dict | None:
    conn = _get_conn()
    cur = conn.execute("SELECT * FROM data_sources WHERE id = ?", (source_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None
    source = dict(row)
    since = f"-{days} days"
    cur = conn.execute(
        """SELECT status, COUNT(*) FROM ingested_items WHERE data_source_id = ? AND ingested_at >= datetime('now', ?)
           GROUP BY status""",
        (source_id, since),
    )
    by_status = dict(cur.fetchall())
    cur = conn.execute(
        "SELECT COUNT(*) FROM ingested_items WHERE data_source_id = ? AND ingested_at >= datetime('now', ?)",
        (source_id, since),
    )
    source["article_count_7d"] = cur.fetchone()[0]
    source["by_status"] = by_status
    conn.close()
    return source


def get_source_items(
    source_id: int,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
) -> list[dict]:
    conn = _get_conn()
    if status:
        cur = conn.execute(
            "SELECT * FROM ingested_items WHERE data_source_id = ? AND status = ? ORDER BY ingested_at DESC LIMIT ? OFFSET ?",
            (source_id, status, limit, offset),
        )
    else:
        cur = conn.execute(
            "SELECT * FROM ingested_items WHERE data_source_id = ? ORDER BY ingested_at DESC LIMIT ? OFFSET ?",
            (source_id, limit, offset),
        )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_item_with_source(item_id: int) -> dict | None:
    """Return ingested item with its source row (for paywall branch)."""
    conn = _get_conn()
    cur = conn.execute(
        """SELECT i.*, s.rss_paywall FROM ingested_items i
           JOIN data_sources s ON i.data_source_id = s.id WHERE i.id = ?""",
        (item_id,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_latest_scraped(limit: int = 50) -> list[dict]:
    """Return recently processed articles from Meridian sources (title, url, text, source, credibility)."""
    conn = _get_conn()
    cur = conn.execute(
        """SELECT i.display_title, i.url_to_original, i.content_body_text, s.name AS source_name, s.credibility
           FROM ingested_items i
           JOIN data_sources s ON i.data_source_id = s.id
           WHERE i.status = 'PROCESSED' AND i.content_body_text IS NOT NULL
           ORDER BY i.processed_at DESC NULLS LAST, i.ingested_at DESC
           LIMIT ?""",
        (limit,),
    )
    rows = [
        {
            "title": r["display_title"] or "Untitled",
            "url": r["url_to_original"],
            "text": (r["content_body_text"] or "")[:500],
            "source": r["source_name"],
            "credibility": r["credibility"] or "medium",
        }
        for r in cur.fetchall()
    ]
    conn.close()
    return rows


def get_latest_for_export(limit: int = 500) -> list[dict]:
    """Full article data for ML export: title, url, text (full), source, credibility, analysis_payload if available."""
    conn = _get_conn()
    cur = conn.execute(
        """SELECT i.id, i.display_title, i.url_to_original, i.content_body_text, i.embedding_text, i.analysis_payload,
                  s.name AS source_name, s.credibility, i.published_at, i.processed_at
           FROM ingested_items i
           JOIN data_sources s ON i.data_source_id = s.id
           WHERE i.status = 'PROCESSED' AND i.content_body_text IS NOT NULL
           ORDER BY i.processed_at DESC NULLS LAST, i.ingested_at DESC
           LIMIT ?""",
        (limit,),
    )
    rows = []
    for r in cur.fetchall():
        analysis = None
        if r["analysis_payload"]:
            try:
                analysis = json.loads(r["analysis_payload"])
            except (json.JSONDecodeError, TypeError):
                pass
        rows.append({
            "id": r["id"],
            "title": r["display_title"] or "Untitled",
            "url": r["url_to_original"],
            "text": r["content_body_text"] or "",
            "source": r["source_name"],
            "credibility": r["credibility"] or "medium",
            "published_at": r["published_at"],
            "processed_at": r["processed_at"],
            "embedding_text": r["embedding_text"],
            "analysis": analysis,
        })
    conn.close()
    return rows


SOURCES_PATH = Path(__file__).parent / "sources.json"

# Feed host -> article domain for sources sync (Meridian sources)
_FEED_HOST_TO_DOMAIN = {
    "feeds.bbci.co.uk": "bbc.com",
    "rss.nytimes.com": "nytimes.com",
    "feeds.washingtonpost.com": "washingtonpost.com",
    "feeds.abcnews.com": "abcnews.go.com",
    "rsshub.app": None,  # path-dependent, handled below
}


def _domain_from_feed(feed: dict) -> tuple[str, str] | None:
    """Extract (domain, credibility) from feed. Returns None if skip."""
    from urllib.parse import urlparse

    url = feed.get("url") or ""
    cred = feed.get("credibility") or "medium"
    if cred not in ("high", "medium", "low"):
        cred = "medium"
    try:
        host = urlparse(url).netloc.lower().lstrip("www.")
        if not host:
            return None
        if host in _FEED_HOST_TO_DOMAIN:
            d = _FEED_HOST_TO_DOMAIN[host]
            if d:
                return (d, cred)
            if host == "rsshub.app":
                path = (urlparse(url).path or "").strip("/").split("/")
                if path and path[0] in ("reuters", "apnews"):
                    return (f"{path[0]}.com", cred)
        return (host, cred)
    except Exception:
        return None


def sync_sources_from_feeds() -> int:
    """Merge domains from feeds.json into sources.json. Returns count of domains added."""
    if not FEEDS_PATH.exists() or not SOURCES_PATH.exists():
        return 0
    feeds = json.loads(FEEDS_PATH.read_text(encoding="utf-8"))
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    seen: set[str] = set()
    for tier in ("high_credibility", "medium_credibility", "low_credibility"):
        seen.update(_normalize_domain(d) for d in sources.get(tier, []))
    added = 0
    for f in feeds:
        pair = _domain_from_feed(f)
        if not pair:
            continue
        domain, cred = pair
        tier = f"{cred}_credibility"
        norm = _normalize_domain(domain)
        if norm in seen:
            continue
        lst = sources.get(tier, [])
        if norm not in [_normalize_domain(x) for x in lst]:
            lst.append(domain)
            sources[tier] = lst
            seen.add(norm)
            added += 1
    SOURCES_PATH.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    return added


def _normalize_domain(domain: str) -> str:
    return (domain or "").lower().lstrip("www.")
