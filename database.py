"""
Database layer — SQLite with proper schema for market sentiment analysis.
Tracks: sources, articles, entities, sentiment signals, and aggregated market signals.
"""

import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DB_PATH = Path("data/elyot.db")
KG_DB_PATH = Path("data/kg.db")


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db():
    """Create all tables and indexes."""
    conn = _conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS data_sources (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        name            TEXT NOT NULL,
        feed_url        TEXT NOT NULL UNIQUE,
        scrape_freq_min INTEGER NOT NULL DEFAULT 60,
        rss_paywall     INTEGER NOT NULL DEFAULT 0,
        credibility     TEXT NOT NULL DEFAULT 'medium'
            CHECK(credibility IN ('high', 'medium', 'low')),
        category        TEXT NOT NULL DEFAULT 'general',
        consecutive_failures INTEGER NOT NULL DEFAULT 0,
        last_checked    TEXT,
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS articles (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id       INTEGER NOT NULL REFERENCES data_sources(id) ON DELETE CASCADE,
        url             TEXT NOT NULL,
        url_hash        TEXT NOT NULL UNIQUE,
        title           TEXT,
        published_at    TEXT,
        status          TEXT NOT NULL DEFAULT 'new'
            CHECK(status IN ('new', 'processing', 'processed', 'failed')),
        body            TEXT,
        body_length     INTEGER NOT NULL DEFAULT 0,
        retry_count     INTEGER NOT NULL DEFAULT 0,
        fail_reason     TEXT,
        ingested_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        processed_at    TEXT
    );

    CREATE TABLE IF NOT EXISTS entities (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        name            TEXT NOT NULL,
        entity_type     TEXT NOT NULL DEFAULT 'unknown'
            CHECK(entity_type IN (
                'company', 'sector', 'commodity', 'currency', 'index',
                'person', 'country', 'crypto', 'unknown'
            )),
        canonical_name  TEXT,
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_entity_name_type
        ON entities(name, entity_type);

    CREATE TABLE IF NOT EXISTS article_entities (
        article_id      INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
        entity_id       INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
        mention_count   INTEGER NOT NULL DEFAULT 1,
        PRIMARY KEY (article_id, entity_id)
    );

    CREATE TABLE IF NOT EXISTS sentiment_scores (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        article_id      INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
        entity_id       INTEGER REFERENCES entities(id) ON DELETE SET NULL,
        sentence        TEXT NOT NULL,
        score           REAL NOT NULL,
        magnitude       REAL NOT NULL DEFAULT 0.0,
        label           TEXT NOT NULL CHECK(label IN ('positive', 'negative', 'neutral', 'mixed')),
        market_relevance REAL NOT NULL DEFAULT 0.0,
        scored_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS market_signals (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        entity_id       INTEGER REFERENCES entities(id) ON DELETE SET NULL,
        keyword         TEXT,
        window_hours    INTEGER NOT NULL,
        article_count   INTEGER NOT NULL,
        source_count    INTEGER NOT NULL,
        avg_score       REAL NOT NULL,
        weighted_score  REAL NOT NULL,
        score_std       REAL NOT NULL DEFAULT 0.0,
        trend           TEXT CHECK(trend IN ('rising', 'falling', 'stable', 'new')),
        top_phrases     TEXT,
        computed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS reports (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        title           TEXT NOT NULL,
        slug            TEXT NOT NULL UNIQUE,
        content         TEXT,
        summary         TEXT,
        signal_snapshot TEXT,
        total_articles  INTEGER NOT NULL DEFAULT 0,
        total_sources   INTEGER NOT NULL DEFAULT 0,
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS watchlist (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        keyword         TEXT NOT NULL UNIQUE,
        priority        REAL NOT NULL DEFAULT 1.0,
        added_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS keyword_history (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        keyword         TEXT NOT NULL,
        window_hours    INTEGER NOT NULL,
        tfidf_score     REAL NOT NULL,
        article_count   INTEGER NOT NULL DEFAULT 0,
        recorded_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE INDEX IF NOT EXISTS idx_kh_keyword ON keyword_history(keyword);
    CREATE INDEX IF NOT EXISTS idx_kh_recorded ON keyword_history(recorded_at);

    -- Performance indexes
    CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(status);
    CREATE INDEX IF NOT EXISTS idx_articles_source ON articles(source_id);
    CREATE INDEX IF NOT EXISTS idx_articles_published ON articles(published_at);
    CREATE INDEX IF NOT EXISTS idx_articles_ingested ON articles(ingested_at);
    CREATE INDEX IF NOT EXISTS idx_sentiment_article ON sentiment_scores(article_id);
    CREATE INDEX IF NOT EXISTS idx_sentiment_entity ON sentiment_scores(entity_id);
    CREATE INDEX IF NOT EXISTS idx_sentiment_scored ON sentiment_scores(scored_at);
    CREATE INDEX IF NOT EXISTS idx_signals_entity ON market_signals(entity_id);
    CREATE INDEX IF NOT EXISTS idx_signals_computed ON market_signals(computed_at);
    CREATE INDEX IF NOT EXISTS idx_signals_window ON market_signals(window_hours);
    """)
    conn.commit()
    conn.close()
    log.info("Database initialized at %s", DB_PATH)


# ---------------------------------------------------------------------------
# Source management
# ---------------------------------------------------------------------------

def upsert_source(name: str, feed_url: str, freq: int = 60,
                  paywall: bool = False, credibility: str = "medium",
                  category: str = "general") -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO data_sources (name, feed_url, scrape_freq_min, rss_paywall, credibility, category)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(feed_url) DO UPDATE SET
            name=excluded.name,
            scrape_freq_min=excluded.scrape_freq_min,
            rss_paywall=excluded.rss_paywall,
            credibility=excluded.credibility,
            category=excluded.category
        RETURNING id
    """, (name, feed_url, freq, int(paywall), credibility, category))
    row = cur.fetchone()
    conn.commit()
    source_id = row[0]
    conn.close()
    return source_id


def get_sources_due() -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT * FROM data_sources
        WHERE last_checked IS NULL
           OR datetime(last_checked, '+' || scrape_freq_min || ' minutes') <= datetime('now')
        ORDER BY last_checked ASC NULLS FIRST
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_source_checked(source_id: int, failed: bool = False):
    conn = _conn()
    if failed:
        conn.execute("""
            UPDATE data_sources
            SET last_checked = strftime('%Y-%m-%dT%H:%M:%SZ', 'now'),
                consecutive_failures = consecutive_failures + 1
            WHERE id = ?
        """, (source_id,))
    else:
        conn.execute("""
            UPDATE data_sources
            SET last_checked = strftime('%Y-%m-%dT%H:%M:%SZ', 'now'),
                consecutive_failures = 0
            WHERE id = ?
        """, (source_id,))
    conn.commit()
    conn.close()


def get_all_sources() -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT ds.*,
            (SELECT COUNT(*) FROM articles WHERE source_id = ds.id) AS article_count,
            (SELECT COUNT(*) FROM articles WHERE source_id = ds.id AND status = 'processed') AS processed_count,
            (SELECT COUNT(*) FROM articles WHERE source_id = ds.id AND status = 'failed') AS failed_count
        FROM data_sources ds ORDER BY ds.name
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Article management
# ---------------------------------------------------------------------------

def url_hash(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:32]


def insert_articles(source_id: int, items: list[dict]) -> list[int]:
    """Insert new articles, skip duplicates by url_hash. Returns list of new IDs."""
    conn = _conn()
    new_ids = []
    for item in items:
        h = url_hash(item["url"])
        cur = conn.execute("""
            INSERT OR IGNORE INTO articles (source_id, url, url_hash, title, published_at)
            VALUES (?, ?, ?, ?, ?)
        """, (source_id, item["url"], h, item.get("title"), item.get("published_at")))
        if cur.lastrowid and cur.rowcount > 0:
            new_ids.append(cur.lastrowid)
    conn.commit()
    conn.close()
    return new_ids


def get_pending_articles(limit: int = 50) -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT a.*, ds.credibility, ds.rss_paywall, ds.name AS source_name
        FROM articles a
        JOIN data_sources ds ON a.source_id = ds.id
        WHERE a.status = 'new'
        ORDER BY a.ingested_at ASC
        LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_retryable_articles(max_retries: int = 3, limit: int = 20) -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT a.*, ds.credibility, ds.rss_paywall, ds.name AS source_name
        FROM articles a
        JOIN data_sources ds ON a.source_id = ds.id
        WHERE a.status = 'failed' AND a.retry_count < ?
        ORDER BY a.ingested_at ASC
        LIMIT ?
    """, (max_retries, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_article_processing(article_id: int):
    conn = _conn()
    conn.execute("UPDATE articles SET status = 'processing' WHERE id = ?", (article_id,))
    conn.commit()
    conn.close()


def mark_article_processed(article_id: int, body: str, title: str | None = None):
    conn = _conn()
    conn.execute("""
        UPDATE articles
        SET status = 'processed',
            body = ?,
            body_length = ?,
            title = COALESCE(?, title),
            processed_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
        WHERE id = ?
    """, (body, len(body), title, article_id))
    conn.commit()
    conn.close()


def mark_article_failed(article_id: int, reason: str):
    conn = _conn()
    conn.execute("""
        UPDATE articles
        SET status = 'failed',
            fail_reason = ?,
            retry_count = retry_count + 1,
            processed_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
        WHERE id = ?
    """, (reason, article_id))
    conn.commit()
    conn.close()


def get_processed_articles(limit: int = 100, hours: int | None = None) -> list[dict]:
    conn = _conn()
    if hours:
        rows = conn.execute("""
            SELECT a.*, ds.name AS source_name, ds.credibility, ds.category
            FROM articles a
            JOIN data_sources ds ON a.source_id = ds.id
            WHERE a.status = 'processed'
              AND a.processed_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ? || ' hours')
            ORDER BY a.processed_at DESC
            LIMIT ?
        """, (str(-hours), limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT a.*, ds.name AS source_name, ds.credibility, ds.category
            FROM articles a
            JOIN data_sources ds ON a.source_id = ds.id
            WHERE a.status = 'processed'
            ORDER BY a.processed_at DESC
            LIMIT ?
        """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_article_stats() -> dict:
    conn = _conn()
    row = conn.execute("""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN status='new' THEN 1 ELSE 0 END) AS pending,
            SUM(CASE WHEN status='processing' THEN 1 ELSE 0 END) AS processing,
            SUM(CASE WHEN status='processed' THEN 1 ELSE 0 END) AS processed,
            SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed
        FROM articles
    """).fetchone()
    conn.close()
    return dict(row)


# ---------------------------------------------------------------------------
# Entity management
# ---------------------------------------------------------------------------

def upsert_entity(name: str, entity_type: str = "unknown",
                  canonical_name: str | None = None) -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO entities (name, entity_type, canonical_name)
        VALUES (?, ?, ?)
        ON CONFLICT(name, entity_type) DO UPDATE SET
            canonical_name = COALESCE(excluded.canonical_name, entities.canonical_name)
        RETURNING id
    """, (name, entity_type, canonical_name))
    row = cur.fetchone()
    conn.commit()
    entity_id = row[0]
    conn.close()
    return entity_id


def link_article_entity(article_id: int, entity_id: int, mention_count: int = 1):
    conn = _conn()
    conn.execute("""
        INSERT INTO article_entities (article_id, entity_id, mention_count)
        VALUES (?, ?, ?)
        ON CONFLICT(article_id, entity_id) DO UPDATE SET
            mention_count = excluded.mention_count
    """, (article_id, entity_id, mention_count))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Sentiment storage
# ---------------------------------------------------------------------------

def insert_sentiment(article_id: int, entity_id: int | None, sentence: str,
                     score: float, magnitude: float, label: str,
                     market_relevance: float = 0.0) -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO sentiment_scores
            (article_id, entity_id, sentence, score, magnitude, label, market_relevance)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        RETURNING id
    """, (article_id, entity_id, sentence, score, magnitude, label, market_relevance))
    row = cur.fetchone()
    conn.commit()
    sid = row[0]
    conn.close()
    return sid


def insert_sentiments_batch(rows: list[dict]):
    """Bulk insert sentiment scores."""
    conn = _conn()
    conn.executemany("""
        INSERT INTO sentiment_scores
            (article_id, entity_id, sentence, score, magnitude, label, market_relevance)
        VALUES (:article_id, :entity_id, :sentence, :score, :magnitude, :label, :market_relevance)
    """, rows)
    conn.commit()
    conn.close()


def get_sentiments_for_entity(entity_id: int, hours: int = 24, limit: int = 100) -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT ss.*, a.title, a.url, ds.name AS source_name, ds.credibility
        FROM sentiment_scores ss
        JOIN articles a ON ss.article_id = a.id
        JOIN data_sources ds ON a.source_id = ds.id
        WHERE ss.entity_id = ?
          AND ss.scored_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ? || ' hours')
        ORDER BY ss.scored_at DESC
        LIMIT ?
    """, (entity_id, str(-hours), limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Market signals
# ---------------------------------------------------------------------------

def insert_signal(entity_id: int | None, keyword: str | None,
                  window_hours: int, article_count: int, source_count: int,
                  avg_score: float, weighted_score: float, score_std: float,
                  trend: str, top_phrases: list[dict] | None = None) -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO market_signals
            (entity_id, keyword, window_hours, article_count, source_count,
             avg_score, weighted_score, score_std, trend, top_phrases)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING id
    """, (entity_id, keyword, window_hours, article_count, source_count,
          avg_score, weighted_score, score_std, trend,
          json.dumps(top_phrases) if top_phrases else None))
    row = cur.fetchone()
    conn.commit()
    sid = row[0]
    conn.close()
    return sid


def get_latest_signals(window_hours: int | None = None,
                       limit: int = 50) -> list[dict]:
    conn = _conn()
    if window_hours:
        rows = conn.execute("""
            SELECT ms.*,
                e.name AS entity_name, e.entity_type, e.canonical_name
            FROM market_signals ms
            LEFT JOIN entities e ON ms.entity_id = e.id
            WHERE ms.window_hours = ?
            ORDER BY ms.computed_at DESC
            LIMIT ?
        """, (window_hours, limit)).fetchall()
    else:
        # Get the latest computation batch
        rows = conn.execute("""
            SELECT ms.*,
                e.name AS entity_name, e.entity_type, e.canonical_name
            FROM market_signals ms
            LEFT JOIN entities e ON ms.entity_id = e.id
            ORDER BY ms.computed_at DESC
            LIMIT ?
        """, (limit,)).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        if d.get("top_phrases"):
            try:
                d["top_phrases"] = json.loads(d["top_phrases"])
            except (json.JSONDecodeError, TypeError):
                d["top_phrases"] = []
        result.append(d)
    conn.close()
    return result


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def insert_report(title: str, slug: str, content: str, summary: str | None,
                  signal_snapshot: dict | None, total_articles: int,
                  total_sources: int) -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO reports (title, slug, content, summary, signal_snapshot,
                             total_articles, total_sources)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        RETURNING id
    """, (title, slug, content, summary,
          json.dumps(signal_snapshot) if signal_snapshot else None,
          total_articles, total_sources))
    row = cur.fetchone()
    conn.commit()
    rid = row[0]
    conn.close()
    return rid


def get_reports(limit: int = 20) -> list[dict]:
    conn = _conn()
    rows = conn.execute("""
        SELECT * FROM reports ORDER BY created_at DESC LIMIT ?
    """, (limit,)).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        if d.get("signal_snapshot"):
            try:
                d["signal_snapshot"] = json.loads(d["signal_snapshot"])
            except (json.JSONDecodeError, TypeError):
                d["signal_snapshot"] = None
        result.append(d)
    conn.close()
    return result


def get_report_by_slug(slug: str) -> dict | None:
    conn = _conn()
    row = conn.execute("SELECT * FROM reports WHERE slug = ?", (slug,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    if d.get("signal_snapshot"):
        try:
            d["signal_snapshot"] = json.loads(d["signal_snapshot"])
        except (json.JSONDecodeError, TypeError):
            d["signal_snapshot"] = None
    return d


# ---------------------------------------------------------------------------
# Watchlist management
# ---------------------------------------------------------------------------

def get_watchlist() -> list[dict]:
    conn = _conn()
    rows = conn.execute("SELECT * FROM watchlist ORDER BY priority DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_watchlist_keyword(keyword: str, priority: float = 1.0) -> int:
    conn = _conn()
    cur = conn.execute("""
        INSERT INTO watchlist (keyword, priority) VALUES (?, ?)
        ON CONFLICT(keyword) DO UPDATE SET priority = excluded.priority
        RETURNING id
    """, (keyword.lower().strip(), priority))
    row = cur.fetchone()
    conn.commit()
    wid = row[0]
    conn.close()
    return wid


def remove_watchlist_keyword(keyword: str):
    conn = _conn()
    conn.execute("DELETE FROM watchlist WHERE keyword = ?", (keyword.lower().strip(),))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Keyword history
# ---------------------------------------------------------------------------

def insert_keyword_history(keyword: str, window_hours: int,
                           tfidf_score: float, article_count: int = 0):
    conn = _conn()
    conn.execute("""
        INSERT INTO keyword_history (keyword, window_hours, tfidf_score, article_count)
        VALUES (?, ?, ?, ?)
    """, (keyword, window_hours, tfidf_score, article_count))
    conn.commit()
    conn.close()


def insert_keyword_history_batch(rows: list[dict]):
    """Bulk insert keyword history records."""
    conn = _conn()
    conn.executemany("""
        INSERT INTO keyword_history (keyword, window_hours, tfidf_score, article_count)
        VALUES (:keyword, :window_hours, :tfidf_score, :article_count)
    """, rows)
    conn.commit()
    conn.close()


def get_keyword_baseline(keyword: str, window_hours: int,
                         lookback_count: int = 10) -> float | None:
    """Get rolling average TF-IDF score for a keyword as baseline.
    Returns None if no history exists.
    """
    conn = _conn()
    row = conn.execute("""
        SELECT AVG(tfidf_score) AS avg_score
        FROM (
            SELECT tfidf_score FROM keyword_history
            WHERE keyword = ? AND window_hours = ?
            ORDER BY recorded_at DESC
            LIMIT ?
        )
    """, (keyword, window_hours, lookback_count)).fetchone()
    conn.close()
    if row and row["avg_score"] is not None:
        return row["avg_score"]
    return None


def get_keyword_baselines_batch(keywords: list[str], window_hours: int,
                                lookback_count: int = 10) -> dict[str, float]:
    """Get rolling average TF-IDF baselines for multiple keywords."""
    conn = _conn()
    result = {}
    for kw in keywords:
        row = conn.execute("""
            SELECT AVG(tfidf_score) AS avg_score
            FROM (
                SELECT tfidf_score FROM keyword_history
                WHERE keyword = ? AND window_hours = ?
                ORDER BY recorded_at DESC
                LIMIT ?
            )
        """, (kw, window_hours, lookback_count)).fetchone()
        if row and row["avg_score"] is not None:
            result[kw] = row["avg_score"]
    conn.close()
    return result


# ---------------------------------------------------------------------------
# Load feeds.json into sources
# ---------------------------------------------------------------------------

def load_feeds_from_json(path: str = "feeds.json"):
    """Seed DB from feeds.json."""
    import json as _json
    p = Path(path)
    if not p.exists():
        log.warning("feeds.json not found at %s", path)
        return
    with open(p) as f:
        feeds = _json.load(f)
    for feed in feeds:
        upsert_source(
            name=feed["name"],
            feed_url=feed["url"],
            freq=feed.get("scrape_frequency_minutes", 60),
            paywall=feed.get("rss_paywall", False),
            credibility=feed.get("credibility", "medium"),
            category=feed.get("category", "general"),
        )
    log.info("Loaded %d feeds from %s", len(feeds), path)


# ===================================================================
# Knowledge Graph database — separate SQLite file at data/kg.db
# ===================================================================

def _kg_conn() -> sqlite3.Connection:
    KG_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(KG_DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_kg_db():
    """Create knowledge graph tables."""
    conn = _kg_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS kg_nodes (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        name            TEXT NOT NULL,
        entity_type     TEXT NOT NULL DEFAULT 'unknown',
        canonical_name  TEXT,
        description     TEXT,
        properties      TEXT,
        source          TEXT NOT NULL DEFAULT 'system',
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
        updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_kg_node_name_type
        ON kg_nodes(name, entity_type);

    CREATE TABLE IF NOT EXISTS kg_edges (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id       INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
        target_id       INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
        relation        TEXT NOT NULL,
        sentiment       REAL NOT NULL DEFAULT 0.0,
        weight          REAL NOT NULL DEFAULT 1.0,
        properties      TEXT,
        evidence        TEXT,
        source          TEXT NOT NULL DEFAULT 'system',
        created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
    );
    CREATE INDEX IF NOT EXISTS idx_kg_edge_source ON kg_edges(source_id);
    CREATE INDEX IF NOT EXISTS idx_kg_edge_target ON kg_edges(target_id);
    CREATE INDEX IF NOT EXISTS idx_kg_edge_relation ON kg_edges(relation);
    CREATE UNIQUE INDEX IF NOT EXISTS idx_kg_edge_unique
        ON kg_edges(source_id, target_id, relation);

    CREATE TABLE IF NOT EXISTS kg_aliases (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id         INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
        alias           TEXT NOT NULL UNIQUE
    );
    CREATE INDEX IF NOT EXISTS idx_kg_alias_node ON kg_aliases(node_id);
    """)
    conn.commit()
    conn.close()
    log.info("Knowledge graph DB initialized at %s", KG_DB_PATH)


# ---------------------------------------------------------------------------
# KG Node CRUD
# ---------------------------------------------------------------------------

def kg_upsert_node(name: str, entity_type: str = "unknown",
                   canonical_name: str | None = None,
                   description: str | None = None,
                   properties: dict | None = None,
                   source: str = "system") -> int:
    conn = _kg_conn()
    cur = conn.execute("""
        INSERT INTO kg_nodes (name, entity_type, canonical_name, description, properties, source)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(name, entity_type) DO UPDATE SET
            canonical_name = COALESCE(excluded.canonical_name, kg_nodes.canonical_name),
            description = COALESCE(excluded.description, kg_nodes.description),
            properties = COALESCE(excluded.properties, kg_nodes.properties),
            updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')
        RETURNING id
    """, (name, entity_type, canonical_name, description,
          json.dumps(properties) if properties else None, source))
    row = cur.fetchone()
    conn.commit()
    nid = row[0]
    conn.close()
    return nid


def kg_get_nodes(search: str | None = None, entity_type: str | None = None,
                 limit: int = 200) -> list[dict]:
    conn = _kg_conn()
    sql = """
        SELECT n.*,
            (SELECT COUNT(*) FROM kg_edges WHERE source_id = n.id OR target_id = n.id) AS edge_count
        FROM kg_nodes n WHERE 1=1
    """
    params: list = []
    if search:
        sql += " AND (n.name LIKE ? OR n.canonical_name LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    if entity_type:
        sql += " AND n.entity_type = ?"
        params.append(entity_type)
    sql += " ORDER BY n.name LIMIT ?"
    params.append(min(limit, 1000))
    rows = conn.execute(sql, params).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        if d.get("properties"):
            try:
                d["properties"] = json.loads(d["properties"])
            except (json.JSONDecodeError, TypeError):
                d["properties"] = None
        result.append(d)
    conn.close()
    return result


def kg_get_node(node_id: int) -> dict | None:
    conn = _kg_conn()
    row = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (node_id,)).fetchone()
    if not row:
        conn.close()
        return None
    d = dict(row)
    if d.get("properties"):
        try:
            d["properties"] = json.loads(d["properties"])
        except (json.JSONDecodeError, TypeError):
            d["properties"] = None
    # Fetch edges
    edges_out = conn.execute("""
        SELECT e.*, t.name AS target_name, t.entity_type AS target_type
        FROM kg_edges e
        JOIN kg_nodes t ON e.target_id = t.id
        WHERE e.source_id = ?
    """, (node_id,)).fetchall()
    edges_in = conn.execute("""
        SELECT e.*, s.name AS source_name, s.entity_type AS source_type
        FROM kg_edges e
        JOIN kg_nodes s ON e.source_id = s.id
        WHERE e.target_id = ?
    """, (node_id,)).fetchall()
    d["edges_out"] = [dict(e) for e in edges_out]
    d["edges_in"] = [dict(e) for e in edges_in]
    # Fetch aliases
    aliases = conn.execute(
        "SELECT alias FROM kg_aliases WHERE node_id = ?", (node_id,)
    ).fetchall()
    d["aliases"] = [a["alias"] for a in aliases]
    conn.close()
    return d


def kg_delete_node(node_id: int):
    conn = _kg_conn()
    conn.execute("DELETE FROM kg_nodes WHERE id = ?", (node_id,))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# KG Edge CRUD
# ---------------------------------------------------------------------------

def kg_add_edge(source_id: int, target_id: int, relation: str,
                sentiment: float = 0.0,
                weight: float = 1.0, properties: dict | None = None,
                evidence: list | None = None,
                source: str = "system") -> int:
    conn = _kg_conn()
    cur = conn.execute("""
        INSERT INTO kg_edges (source_id, target_id, relation, sentiment, weight, properties, evidence, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
            sentiment = excluded.sentiment,
            weight = excluded.weight,
            properties = COALESCE(excluded.properties, kg_edges.properties),
            evidence = COALESCE(excluded.evidence, kg_edges.evidence)
        RETURNING id
    """, (source_id, target_id, relation, max(-1.0, min(1.0, sentiment)), weight,
          json.dumps(properties) if properties else None,
          json.dumps(evidence) if evidence else None,
          source))
    row = cur.fetchone()
    conn.commit()
    eid = row[0]
    conn.close()
    return eid


def kg_delete_edge(edge_id: int):
    conn = _kg_conn()
    conn.execute("DELETE FROM kg_edges WHERE id = ?", (edge_id,))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# KG Graph retrieval
# ---------------------------------------------------------------------------

def kg_get_graph(entity_type: str | None = None,
                 relation: str | None = None) -> dict:
    """Return full graph data (nodes + edges) for visualization."""
    conn = _kg_conn()

    # Nodes
    node_sql = "SELECT n.*, (SELECT COUNT(*) FROM kg_edges WHERE source_id = n.id OR target_id = n.id) AS edge_count FROM kg_nodes n"
    node_params: list = []
    if entity_type:
        node_sql += " WHERE n.entity_type = ?"
        node_params.append(entity_type)

    node_rows = conn.execute(node_sql, node_params).fetchall()
    nodes = []
    for r in node_rows:
        d = dict(r)
        if d.get("properties"):
            try:
                d["properties"] = json.loads(d["properties"])
            except (json.JSONDecodeError, TypeError):
                d["properties"] = None
        nodes.append(d)

    # Edges
    edge_sql = """
        SELECT e.*,
            s.name AS source_name, s.entity_type AS source_type,
            t.name AS target_name, t.entity_type AS target_type
        FROM kg_edges e
        JOIN kg_nodes s ON e.source_id = s.id
        JOIN kg_nodes t ON e.target_id = t.id
    """
    edge_params: list = []
    if relation:
        edge_sql += " WHERE e.relation = ?"
        edge_params.append(relation)
    if entity_type:
        # Filter edges to only include those connecting filtered nodes
        node_ids = {n["id"] for n in nodes}
        if node_ids:
            placeholders = ",".join("?" * len(node_ids))
            where_clause = " WHERE " if not relation else " AND "
            edge_sql += f"{where_clause}(e.source_id IN ({placeholders}) OR e.target_id IN ({placeholders}))"
            edge_params += list(node_ids) + list(node_ids)

    edge_rows = conn.execute(edge_sql, edge_params).fetchall()
    edges = []
    for r in edge_rows:
        d = dict(r)
        if d.get("properties"):
            try:
                d["properties"] = json.loads(d["properties"])
            except (json.JSONDecodeError, TypeError):
                d["properties"] = None
        if d.get("evidence"):
            try:
                d["evidence"] = json.loads(d["evidence"])
            except (json.JSONDecodeError, TypeError):
                d["evidence"] = None
        edges.append(d)

    conn.close()
    return {"nodes": nodes, "edges": edges}


def kg_get_relations() -> list[str]:
    """Return distinct relation types in the graph."""
    conn = _kg_conn()
    rows = conn.execute("SELECT DISTINCT relation FROM kg_edges ORDER BY relation").fetchall()
    conn.close()
    return [r["relation"] for r in rows]


def kg_get_entity_types() -> list[str]:
    """Return distinct entity types in the graph."""
    conn = _kg_conn()
    rows = conn.execute("SELECT DISTINCT entity_type FROM kg_nodes ORDER BY entity_type").fetchall()
    conn.close()
    return [r["entity_type"] for r in rows]


def kg_add_alias(node_id: int, alias: str):
    conn = _kg_conn()
    conn.execute("""
        INSERT OR IGNORE INTO kg_aliases (node_id, alias) VALUES (?, ?)
    """, (node_id, alias.lower().strip()))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# KG Seeding from ENTITY_ALIASES
# ---------------------------------------------------------------------------

def seed_kg_from_aliases():
    """Populate the knowledge graph from nlp_pipeline.ENTITY_ALIASES.

    Creates nodes for each canonical entity and adds aliases.
    Also creates known relationships (product_of, ticker_of, etc.).
    """
    from nlp_pipeline import ENTITY_ALIASES

    conn = _kg_conn()
    node_cache: dict[str, int] = {}

    # Phase 1: create all canonical nodes and record aliases
    for alias, (canonical, etype) in ENTITY_ALIASES.items():
        key = f"{canonical}::{etype}"
        if key not in node_cache:
            cur = conn.execute("""
                INSERT INTO kg_nodes (name, entity_type, canonical_name, source)
                VALUES (?, ?, ?, 'system')
                ON CONFLICT(name, entity_type) DO UPDATE SET
                    updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')
                RETURNING id
            """, (canonical, etype, canonical))
            node_cache[key] = cur.fetchone()[0]

        # Add alias
        conn.execute("""
            INSERT OR IGNORE INTO kg_aliases (node_id, alias) VALUES (?, ?)
        """, (node_cache[key], alias.lower().strip()))

    conn.commit()

    # Phase 2: add known relationships
    # Product relationships
    _PRODUCT_RELATIONS = {
        "ChatGPT": "OpenAI", "GPT-4": "OpenAI", "GPT-4o": "OpenAI",
        "DALL-E": "OpenAI", "Codex": "OpenAI", "Sora": "OpenAI",
        "Claude": "Anthropic", "Gemini": "Google", "Bard": "Google",
        "Copilot": "Microsoft", "Azure": "Microsoft", "Xbox": "Microsoft",
        "AWS": "Amazon", "Alexa": "Amazon", "Prime": "Amazon",
        "iPhone": "Apple", "iPad": "Apple", "Mac": "Apple",
        "Instagram": "Meta", "WhatsApp": "Meta",
        "YouTube": "Google", "Android": "Google", "Chrome": "Google",
        "Model S": "Tesla", "Cybertruck": "Tesla", "Autopilot": "Tesla",
    }
    for product, company in _PRODUCT_RELATIONS.items():
        prod_key = f"{product}::company"
        comp_key = f"{company}::company"
        if prod_key not in node_cache:
            cur = conn.execute("""
                INSERT INTO kg_nodes (name, entity_type, canonical_name, source)
                VALUES (?, 'company', ?, 'system')
                ON CONFLICT(name, entity_type) DO UPDATE SET
                    updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')
                RETURNING id
            """, (product, product))
            node_cache[prod_key] = cur.fetchone()[0]
        if comp_key not in node_cache:
            cur = conn.execute("""
                INSERT INTO kg_nodes (name, entity_type, canonical_name, source)
                VALUES (?, 'company', ?, 'system')
                ON CONFLICT(name, entity_type) DO UPDATE SET
                    updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')
                RETURNING id
            """, (company, company))
            node_cache[comp_key] = cur.fetchone()[0]
        conn.execute("""
            INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
            VALUES (?, ?, 'product_of', 1.0, 'system')
            ON CONFLICT(source_id, target_id, relation) DO NOTHING
        """, (node_cache[prod_key], node_cache[comp_key]))

    # Competitor relationships
    _COMPETITORS = [
        ("OpenAI", "Anthropic"), ("OpenAI", "Google"),
        ("Google", "Microsoft"), ("Google", "Apple"),
        ("Apple", "Microsoft"), ("Apple", "Samsung"),
        ("Amazon", "Microsoft"), ("Meta", "Google"),
        ("Nvidia", "AMD"), ("Nvidia", "Intel"),
        ("Tesla", "Rivian"), ("Tesla", "Lucid"),
        ("Bitcoin", "Ethereum"),
    ]
    for a, b in _COMPETITORS:
        # Find the node keys — they could be company or crypto
        a_id = None
        b_id = None
        for key, nid in node_cache.items():
            if key.startswith(f"{a}::"):
                a_id = nid
            if key.startswith(f"{b}::"):
                b_id = nid
        if a_id and b_id:
            conn.execute("""
                INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
                VALUES (?, ?, 'competitor_of', -0.3, 'system')
                ON CONFLICT(source_id, target_id, relation) DO NOTHING
            """, (a_id, b_id))
            conn.execute("""
                INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
                VALUES (?, ?, 'competitor_of', -0.3, 'system')
                ON CONFLICT(source_id, target_id, relation) DO NOTHING
            """, (b_id, a_id))

    # Sector membership
    _SECTOR_MEMBERS = {
        "AI": ["OpenAI", "Google", "Microsoft", "Nvidia", "Meta"],
        "Semiconductors": ["Nvidia", "AMD", "Intel"],
        "EVs": ["Tesla", "Rivian", "Lucid"],
        "Crypto": ["Bitcoin", "Ethereum", "XRP", "Solana"],
    }
    for sector, members in _SECTOR_MEMBERS.items():
        sector_key = f"{sector}::sector"
        if sector_key not in node_cache:
            continue
        for member in members:
            member_id = None
            for key, nid in node_cache.items():
                if key.startswith(f"{member}::"):
                    member_id = nid
                    break
            if member_id:
                conn.execute("""
                    INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
                    VALUES (?, ?, 'sector_member', 0.7, 'system')
                    ON CONFLICT(source_id, target_id, relation) DO NOTHING
                """, (member_id, node_cache[sector_key]))

    # Correlation relationships — assets that move together
    _CORRELATIONS = [
        ("Bitcoin", "Ethereum", 0.85),
        ("Bitcoin", "Solana", 0.7),
        ("Bitcoin", "XRP", 0.65),
        ("Ethereum", "Solana", 0.75),
        ("Ethereum", "XRP", 0.6),
        ("Nvidia", "AMD", 0.6),
        ("Apple", "Microsoft", 0.4),
        ("Google", "Meta", 0.45),
    ]
    for a, b, sent in _CORRELATIONS:
        a_id = b_id = None
        for key, nid in node_cache.items():
            if key.startswith(f"{a}::"):
                a_id = nid
            if key.startswith(f"{b}::"):
                b_id = nid
        if a_id and b_id:
            conn.execute("""
                INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
                VALUES (?, ?, 'correlates_with', ?, 'system')
                ON CONFLICT(source_id, target_id, relation) DO NOTHING
            """, (a_id, b_id, sent))
            conn.execute("""
                INSERT INTO kg_edges (source_id, target_id, relation, sentiment, source)
                VALUES (?, ?, 'correlates_with', ?, 'system')
                ON CONFLICT(source_id, target_id, relation) DO NOTHING
            """, (b_id, a_id, sent))

    conn.commit()
    conn.close()
    log.info("Knowledge graph seeded from ENTITY_ALIASES")
