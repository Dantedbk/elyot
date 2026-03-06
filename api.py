"""
Elyot API — FastAPI REST layer for the market sentiment inference engine.

Endpoints:
    /api/sources          - Manage RSS sources
    /api/ingest           - Trigger RSS ingestion
    /api/process          - Enqueue articles for processing
    /api/queue            - Queue status
    /api/articles         - Browse processed articles
    /api/articles/stats   - Pipeline statistics
    /api/insights         - Generate market insights (TF-IDF + entities + sentiment)
    /api/signals          - View aggregated market signals
    /api/signals/compute  - Compute new signals from recent articles
    /api/entities         - Browse extracted entities with sentiment
    /api/reports          - Generated report storage
    /api/config           - Pipeline configuration (read-only, no secrets)
    /api/health           - Health check
"""

import logging
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import database as db
import rss_ingestor
import worker
from config import RSS, public_config
from sentiment import generate_insights, compute_signals, run_grounded_keyword_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
log = logging.getLogger("elyot.api")

app = FastAPI(title="Elyot", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
def startup():
    db.init_db()
    db.init_kg_db()
    db.seed_kg_from_aliases()
    db.load_feeds_from_json()
    worker.start_worker()
    _start_scheduler()
    log.info("Elyot API started")


# ---------------------------------------------------------------------------
# Scheduler — periodically ingest + enqueue
# ---------------------------------------------------------------------------

def _scheduler_loop():
    while True:
        try:
            new_ids = rss_ingestor.ingest_all_due()
            if new_ids:
                worker.enqueue_pending()
                log.info("Scheduler: ingested %d new articles", len(new_ids))
        except Exception:
            log.exception("Scheduler error")
        time.sleep(RSS.scheduler_interval_minutes * 60)


def _start_scheduler():
    t = threading.Thread(target=_scheduler_loop, daemon=True, name="elyot-scheduler")
    t.start()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    limit: int | None = None

class ProcessRequest(BaseModel):
    limit: int | None = None
    article_ids: list[int] | None = None

class InsightsRequest(BaseModel):
    hours: int = 24
    limit: int = 200
    max_keywords: int | None = None
    extra_stop_words: list[str] | None = None
    max_df_pct: float | None = None
    include_steps: bool = False

class ComputeSignalsRequest(BaseModel):
    hours: int = 24
    limit: int = 500
    windows: list[int] | None = None

class KeywordPipelineRequest(BaseModel):
    hours: int = 24
    limit: int = 200

class WatchlistAddRequest(BaseModel):
    keyword: str
    priority: float = 1.0

class WatchlistRemoveRequest(BaseModel):
    keyword: str

class CreateSourceRequest(BaseModel):
    name: str
    feed_url: str
    scrape_freq_min: int = 60
    rss_paywall: bool = False
    credibility: str = "medium"
    category: str = "general"

class KGNodeRequest(BaseModel):
    name: str
    entity_type: str = "unknown"
    canonical_name: str | None = None
    description: str | None = None
    properties: dict | None = None

class KGEdgeRequest(BaseModel):
    source_id: int
    target_id: int
    relation: str
    sentiment: float = 0.0
    weight: float = 1.0
    properties: dict | None = None


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    stats = db.get_article_stats()
    return {
        "status": "ok",
        "queue_size": worker.queue_size(),
        "articles": stats,
    }


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

@app.get("/api/sources")
def list_sources():
    return db.get_all_sources()


@app.post("/api/sources")
def create_source(req: CreateSourceRequest):
    sid = db.upsert_source(
        req.name, req.feed_url, req.scrape_freq_min,
        req.rss_paywall, req.credibility, req.category,
    )
    return {"id": sid, "status": "created"}


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: int):
    conn = db._conn()
    conn.execute("DELETE FROM data_sources WHERE id = ?", (source_id,))
    conn.commit()
    conn.close()
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Ingestion & Processing
# ---------------------------------------------------------------------------

@app.post("/api/ingest")
def ingest(req: IngestRequest | None = None):
    new_ids = rss_ingestor.ingest_all_due()
    if new_ids:
        worker.enqueue_pending()
    return {"new_articles": len(new_ids), "ids": new_ids[:50]}


@app.post("/api/process")
def process(req: ProcessRequest | None = None):
    if req and req.article_ids:
        count = worker.enqueue_ids(req.article_ids)
    else:
        limit = req.limit if req else None
        count = worker.enqueue_pending(limit)
    return {"enqueued": count, "queue_size": worker.queue_size()}


@app.get("/api/queue")
def queue_status():
    stats = db.get_article_stats()
    return {
        "queue_size": worker.queue_size(),
        "articles": stats,
    }


# ---------------------------------------------------------------------------
# Articles
# ---------------------------------------------------------------------------

@app.get("/api/articles")
def list_articles(limit: int = 50, hours: int | None = None):
    articles = db.get_processed_articles(limit=min(limit, 500), hours=hours)
    return {"articles": articles, "count": len(articles)}


@app.get("/api/articles/stats")
def article_stats():
    return db.get_article_stats()


# ---------------------------------------------------------------------------
# Insights (TF-IDF + Entity + Sentiment analysis)
# ---------------------------------------------------------------------------

@app.post("/api/insights")
def insights(req: InsightsRequest | None = None):
    if req is None:
        req = InsightsRequest()
    articles = db.get_processed_articles(limit=req.limit, hours=req.hours)
    if not articles:
        raise HTTPException(404, "No processed articles found")

    result = generate_insights(
        articles,
        max_words=req.max_keywords,
        extra_stop_words=req.extra_stop_words,
        max_df_pct=req.max_df_pct,
        include_steps=req.include_steps,
    )
    return result


# ---------------------------------------------------------------------------
# Signals (Aggregated market sentiment)
# ---------------------------------------------------------------------------

@app.get("/api/signals")
def list_signals(window: int | None = None, limit: int = 50):
    signals = db.get_latest_signals(window_hours=window, limit=min(limit, 200))
    return {"signals": signals, "count": len(signals)}


@app.post("/api/signals/compute")
def compute_market_signals(req: ComputeSignalsRequest | None = None):
    if req is None:
        req = ComputeSignalsRequest()
    articles = db.get_processed_articles(limit=req.limit, hours=req.hours)
    if not articles:
        raise HTTPException(404, "No processed articles found")

    signals = compute_signals(articles, windows=req.windows)
    return {
        "signals_computed": len(signals),
        "article_count": len(articles),
        "signals": signals,
    }


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

@app.get("/api/entities")
def list_entities(limit: int = 50):
    conn = db._conn()
    rows = conn.execute("""
        SELECT e.*,
            COUNT(ae.article_id) AS article_count,
            AVG(ss.score) AS avg_sentiment
        FROM entities e
        LEFT JOIN article_entities ae ON e.id = ae.entity_id
        LEFT JOIN sentiment_scores ss ON e.id = ss.entity_id
        GROUP BY e.id
        ORDER BY article_count DESC
        LIMIT ?
    """, (min(limit, 200),)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/entities/{entity_id}/sentiment")
def entity_sentiment(entity_id: int, hours: int = 24):
    scores = db.get_sentiments_for_entity(entity_id, hours=hours)
    if not scores:
        raise HTTPException(404, "No sentiment data for entity")
    return {
        "entity_id": entity_id,
        "scores": scores,
        "count": len(scores),
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

@app.get("/api/reports")
def list_reports(limit: int = 20):
    return db.get_reports(limit)


@app.get("/api/reports/{slug}")
def get_report(slug: str):
    report = db.get_report_by_slug(slug)
    if not report:
        raise HTTPException(404, "Report not found")
    return report


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@app.get("/api/config")
def get_config():
    return public_config()


# ---------------------------------------------------------------------------
# Keyword Pipeline
# ---------------------------------------------------------------------------

@app.post("/api/keywords/analyze")
def analyze_keywords(req: KeywordPipelineRequest | None = None):
    if req is None:
        req = KeywordPipelineRequest()
    articles = db.get_processed_articles(limit=req.limit, hours=req.hours)
    if not articles:
        raise HTTPException(404, "No processed articles found")

    result = run_grounded_keyword_pipeline(articles, window_hours=req.hours)
    return {
        "grounded_signals": result["grounded_signals"],
        "keywords": result["keywords"],
        "corpus_stats": result["corpus_stats"],
        "stored_signals_count": result["stored_signals_count"],
        "article_count": len(articles),
    }


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------

@app.get("/api/watchlist")
def list_watchlist():
    return db.get_watchlist()


@app.post("/api/watchlist")
def add_to_watchlist(req: WatchlistAddRequest):
    wid = db.add_watchlist_keyword(req.keyword, req.priority)
    return {"id": wid, "keyword": req.keyword, "status": "added"}


@app.delete("/api/watchlist")
def remove_from_watchlist(req: WatchlistRemoveRequest):
    db.remove_watchlist_keyword(req.keyword)
    return {"keyword": req.keyword, "status": "removed"}


# ---------------------------------------------------------------------------
# Knowledge Graph
# ---------------------------------------------------------------------------

@app.get("/api/kg/graph")
def kg_graph(entity_type: str | None = None, relation: str | None = None):
    return db.kg_get_graph(entity_type=entity_type, relation=relation)


@app.get("/api/kg/meta")
def kg_meta():
    return {
        "relations": db.kg_get_relations(),
        "entity_types": db.kg_get_entity_types(),
    }


@app.get("/api/kg/nodes")
def kg_list_nodes(search: str | None = None, entity_type: str | None = None,
                 limit: int = 200):
    return db.kg_get_nodes(search=search, entity_type=entity_type, limit=limit)


@app.get("/api/kg/nodes/{node_id}")
def kg_get_node(node_id: int):
    node = db.kg_get_node(node_id)
    if not node:
        raise HTTPException(404, "Node not found")
    return node


@app.post("/api/kg/nodes")
def kg_create_node(req: KGNodeRequest):
    nid = db.kg_upsert_node(
        req.name, req.entity_type, req.canonical_name,
        req.description, req.properties, source="manual",
    )
    return {"id": nid, "status": "created"}


@app.delete("/api/kg/nodes/{node_id}")
def kg_delete_node(node_id: int):
    db.kg_delete_node(node_id)
    return {"status": "deleted"}


@app.post("/api/kg/edges")
def kg_create_edge(req: KGEdgeRequest):
    eid = db.kg_add_edge(
        req.source_id, req.target_id, req.relation,
        req.sentiment, req.weight, req.properties, source="manual",
    )
    return {"id": eid, "status": "created"}


@app.delete("/api/kg/edges/{edge_id}")
def kg_delete_edge(edge_id: int):
    db.kg_delete_edge(edge_id)
    return {"status": "deleted"}


@app.post("/api/kg/seed")
def kg_seed():
    db.seed_kg_from_aliases()
    graph = db.kg_get_graph()
    return {
        "status": "seeded",
        "node_count": len(graph["nodes"]),
        "edge_count": len(graph["edges"]),
    }
