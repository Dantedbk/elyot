"""FastAPI backend: sources + scrape; RSS pipeline (Meridian-style) with queue worker."""

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from article_scraper import scrape_articles_async
from config import (
    get_config_for_api,
    scrape_concurrency_max,
    scrape_timeout_per_url,
    scrape_whitelist_scrape_candidates,
    scrape_whitelist_search_size,
    scheduler_interval_minutes,
)
from database import (
    create_source as db_create_source,
    delete_source,
    get_events_for_date,
    get_last_report,
    get_report_by_slug_or_date,
    get_source_items,
    get_source_with_stats,
    get_sources_with_stats,
    get_latest_scraped,
    get_latest_for_export,
    init_db,
    insert_report,
    list_reports,
    load_feeds_into_sources,
    sync_sources_from_feeds,
    subscribe_newsletter,
)
from report_utils import ensure_date, generate_report_slug, parse_slug_to_date
from rss_ingestor import ingest_all_due
from worker import (
    enqueue_item_ids,
    enqueue_pending,
    processing_queue,
    start_worker_thread,
)
from insights import generate_insights, run_step_tfidf, run_step_phrases, run_step_sentiment

app = FastAPI(title="Article Scraper API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_scheduler_running = False


@app.on_event("startup")
def startup():
    init_db()
    load_feeds_into_sources()
    sync_sources_from_feeds()
    start_worker_thread()

    # Background scheduler (Meridian-style); interval from config
    def scheduler():
        global _scheduler_running
        _scheduler_running = True
        interval = max(1, scheduler_interval_minutes())
        while _scheduler_running:
            try:
                new_ids = ingest_all_due(limit_sources=None)
                if new_ids:
                    enqueue_item_ids(new_ids)
            except Exception:
                pass
            time.sleep(60 * interval)

    threading.Thread(target=scheduler, daemon=True).start()


SOURCES_PATH = Path(__file__).parent / "sources.json"


def _load_sources() -> dict:
    if not SOURCES_PATH.exists():
        return {"high_credibility": [], "medium_credibility": [], "low_credibility": []}
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def _normalize_domain(domain: str) -> str:
    return (domain or "").lower().lstrip("www.")


def _credibility(source: str | None, sources: dict) -> str | None:
    if not source:
        return None
    norm = _normalize_domain(source)
    for tier in ("high_credibility", "medium_credibility", "low_credibility"):
        for d in sources.get(tier, []):
            if norm == _normalize_domain(d) or norm.endswith(
                "." + _normalize_domain(d)
            ):
                return tier.replace("_credibility", "")
    return None


class ScrapeRequest(BaseModel):
    keyword: str
    max: int = 5
    concurrency: int = 12
    whitelist_only: bool = False
    timeout_per_url: int | None = None
    whitelist_search_size: int | None = None
    whitelist_scrape_candidates: int | None = None


def _allowed_domains_from_sources(sources: dict) -> set[str]:
    out = set()
    for tier in ("high_credibility", "medium_credibility", "low_credibility"):
        for d in sources.get(tier, []):
            out.add(_normalize_domain(d))
    return out


@app.get("/api/config")
def get_config():
    """Read-only pipeline knobs (no secrets)."""
    return get_config_for_api()


@app.get("/api/sources")
def get_sources():
    return _load_sources()


@app.post("/api/scrape")
async def post_scrape(req: ScrapeRequest):
    if not req.keyword.strip():
        raise HTTPException(400, "keyword is required")
    sources = _load_sources()
    allowed = _allowed_domains_from_sources(sources) if req.whitelist_only else None
    timeout = (
        req.timeout_per_url
        if req.timeout_per_url is not None
        else scrape_timeout_per_url()
    )
    concurrency_cap = scrape_concurrency_max()
    raw = await scrape_articles_async(
        req.keyword,
        max_search=min(req.max, concurrency_cap),
        timeout_per_url=timeout,
        concurrency=min(req.concurrency, concurrency_cap),
        allowed_domains=allowed,
        whitelist_search_size=req.whitelist_search_size,
        whitelist_scrape_candidates=req.whitelist_scrape_candidates,
    )
    articles = [
        {
            "title": a.title,
            "url": a.url,
            "text": a.text,
            "source": a.source,
            "credibility": _credibility(a.source, sources),
        }
        for a in raw
    ]
    return {"articles": articles}


# ---- RSS pipeline (Meridian-style) ----


class FeedCreate(BaseModel):
    name: str
    url: str
    scrape_frequency_minutes: int = 240
    rss_paywall: bool = False
    credibility: str | None = None


@app.get("/api/feeds")
def get_feeds(include_stats: bool = False):
    if include_stats:
        return {"feeds": get_sources_with_stats(days=7)}
    from database import get_sources

    return {"feeds": get_sources()}


@app.post("/api/feeds")
def post_feed(body: FeedCreate):
    try:
        feed_id = db_create_source(
            name=body.name,
            feed_url=body.url,
            scrape_frequency_minutes=body.scrape_frequency_minutes,
            rss_paywall=body.rss_paywall,
            credibility=body.credibility,
        )
        return {"id": feed_id, "success": True}
    except sqlite3.IntegrityError:
        raise HTTPException(409, "A feed with this URL already exists")


@app.get("/api/feeds/{feed_id:int}")
def get_feed_detail(
    feed_id: int, limit: int = 50, offset: int = 0, status: str | None = None
):
    source = get_source_with_stats(feed_id, days=7)
    if not source:
        raise HTTPException(404, "Feed not found")
    items = get_source_items(feed_id, limit=limit, offset=offset, status=status)
    return {"feed": source, "items": items}


@app.delete("/api/feeds/{feed_id:int}")
def delete_feed(feed_id: int):
    if not delete_source(feed_id):
        raise HTTPException(404, "Feed not found")
    return {"success": True}


@app.post("/api/ingest")
def post_ingest(limit_sources: int | None = None):
    """Run RSS ingestion for due sources; enqueue new items. Optional limit_sources caps how many feeds to poll."""
    new_ids = ingest_all_due(limit_sources=limit_sources)
    enqueue_item_ids(new_ids)
    return {"ingested": len(new_ids), "enqueued": len(new_ids)}


@app.get("/api/ingested")
def get_ingested(limit: int = 100, status: str | None = None):
    from database import get_ingested_items

    return {"items": get_ingested_items(limit=limit, status=status)}


class ProcessRequest(BaseModel):
    limit: int = 50
    item_ids: list[int] | None = None


@app.post("/api/process")
def post_process(req: ProcessRequest):
    """Enqueue NEW items for processing (by limit or by explicit item_ids)."""
    if req.item_ids:
        enqueue_item_ids(req.item_ids)
        return {"enqueued": len(req.item_ids)}
    n = enqueue_pending(limit=req.limit)
    return {"enqueued": n}


@app.get("/api/queue")
def get_queue_size():
    return {"size": processing_queue.qsize()}


@app.get("/api/latest")
def get_latest(limit: int = 30):
    """Recently scraped articles from Meridian sources (RSS pipeline)."""
    items = get_latest_scraped(limit=min(limit, 100))
    return {"articles": items}


def _resolve_insights_articles(req: "InsightsRequest | None") -> list[dict]:
    """Resolve articles from request (search results or Latest from DB)."""
    if req and req.articles and len(req.articles) > 0:
        return [
            {
                "title": a.get("title", ""),
                "text": a.get("text", ""),
                "source": a.get("source", "Unknown"),
            }
            for a in req.articles
        ]
    limit = min((req.limit if req else 50), 100)
    from database import get_latest_for_export
    return get_latest_for_export(limit=limit)


class InsightsRequest(BaseModel):
    articles: list[dict] | None = None
    limit: int = 50
    include_steps: bool = False
    max_words: int = 50
    phrases_per_word: int = 30
    max_phrases_per_source: int = 3
    extra_stop_words: list[str] | None = None
    max_df_pct: float | None = 85.0


@app.post("/api/insights/generate")
def post_insights_generate(req: InsightsRequest | None = None):
    """Generate ML insights. Pass articles in body (from search) or omit to use Latest (RSS pipeline).
    Set include_steps=True to return intermediate step outputs for debugging."""
    articles = _resolve_insights_articles(req)
    if not articles:
        raise HTTPException(400, "No articles to analyze. Run a search or ingest + process first.")
    include_steps = bool(req and req.include_steps)
    max_words = (req.max_words if req else 50)
    phrases_per_word = (req.phrases_per_word if req else 30)
    max_phrases_per_source = (req.max_phrases_per_source if req else 3)
    extra_stop_words = (req.extra_stop_words if req else None)
    max_df_pct = (req.max_df_pct if req else 85.0)
    insights = generate_insights(
        articles,
        max_words=max_words,
        phrases_per_word=phrases_per_word,
        max_phrases_per_source=max_phrases_per_source,
        extra_stop_words=extra_stop_words,
        max_df_pct=max_df_pct,
        include_steps=include_steps,
    )
    if not insights:
        raise HTTPException(503, "Insights generation failed.")
    return insights


class StepTfidfRequest(BaseModel):
    articles: list[dict] | None = None
    limit: int = 50
    max_features: int = 50
    extra_stop_words: list[str] | None = None
    max_df_pct: float | None = 85.0


@app.post("/api/insights/step/tfidf")
def post_insights_step_tfidf(req: StepTfidfRequest | None = None):
    """Step 1: Cross-relevance word extraction via TF-IDF. Returns top_words with df, idf for debugging."""
    articles = _resolve_insights_articles(req)
    if not articles:
        raise HTTPException(400, "No articles to analyze.")
    return run_step_tfidf(
        articles,
        max_features=(req.max_features if req else 50),
        extra_stop_words=(req.extra_stop_words if req else None),
        max_df_pct=(req.max_df_pct if req else 85.0),
    )


class StepPhrasesRequest(BaseModel):
    articles: list[dict] | None = None
    limit: int = 50
    top_words: list[dict] | list[list] | None = None  # from step1 or [{word, tfidf_score}, ...]
    phrases_per_word: int = 30
    max_phrases_per_source: int = 3


@app.post("/api/insights/step/phrases")
def post_insights_step_phrases(req: StepPhrasesRequest | None = None):
    """Step 2: Retrieve sentences containing each top word. Pass top_words from step/tfidf or omit to run step1 first."""
    articles = _resolve_insights_articles(req)
    if not articles:
        raise HTTPException(400, "No articles to analyze.")
    top_words = None
    if req and req.top_words and len(req.top_words) > 0:
        tw = req.top_words
        top_words = [
            tw[i] if isinstance(tw[i], dict) else {"word": tw[i][0], "tfidf_score": tw[i][1]}
            for i in range(len(tw))
        ]
    if not top_words:
        step1 = run_step_tfidf(articles, max_features=50)
        top_words = step1["top_words"]
    return run_step_phrases(
        articles,
        top_words,
        phrases_per_word=(req.phrases_per_word if req else 30),
        max_phrases_per_source=(req.max_phrases_per_source if req else 3),
    )


class StepSentimentRequest(BaseModel):
    phrases_per_word: dict[str, list[dict]] | None = None  # from step2


@app.post("/api/insights/step/sentiment")
def post_insights_step_sentiment(req: StepSentimentRequest | None = None):
    """Step 3: VADER sentiment on each phrase. Pass phrases_per_word from step/phrases."""
    if not req or not req.phrases_per_word:
        raise HTTPException(400, "No phrases_per_word. Run step/phrases first.")
    return run_step_sentiment(req.phrases_per_word)


@app.get("/api/export/latest")
def export_latest(limit: int = 500):
    """Export scraped articles as JSONL (ML-readable). Full text + optional Meridian analysis."""
    items = get_latest_for_export(limit=min(limit, 2000))
    lines = []
    for i, row in enumerate(items):
        rec = {
            "id": row["id"],
            "title": row["title"],
            "url": row["url"],
            "text": row["text"],
            "source": row["source"],
            "credibility": row["credibility"],
            "published_at": row["published_at"],
            "processed_at": row["processed_at"],
        }
        if row.get("embedding_text"):
            rec["embedding_text"] = row["embedding_text"]
        if row.get("analysis"):
            rec["analysis"] = row["analysis"]
        lines.append(json.dumps(rec, ensure_ascii=False))
    body = "\n".join(lines)
    return Response(
        content=body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="articles-latest.jsonl"'},
    )


# ---- Reports (Meridian-style) ----


class ReportCreate(BaseModel):
    title: str
    content: str
    total_articles: int
    total_sources: int
    used_articles: int
    used_sources: int
    tldr: str | None = None
    clustering_params: dict | None = None
    model_author: str | None = None
    created_at: str | None = None


@app.get("/api/reports/last")
def get_reports_last():
    report = get_last_report()
    if not report:
        raise HTTPException(404, "No report found")
    return _report_row_to_json(report)


@app.post("/api/reports")
def post_report(body: ReportCreate):
    insert_report(
        title=body.title,
        content=body.content,
        total_articles=body.total_articles,
        total_sources=body.total_sources,
        used_articles=body.used_articles,
        used_sources=body.used_sources,
        tldr=body.tldr,
        clustering_params=(
            json.dumps(body.clustering_params) if body.clustering_params else None
        ),
        model_author=body.model_author,
        created_at=body.created_at,
    )
    return {"success": True}


@app.get("/api/reports")
def get_reports_list(limit: int = 50):
    reports = list_reports(limit=limit)
    return {"reports": [_report_row_to_json(r) for r in reports]}


@app.get("/api/reports/{slug_or_date}")
def get_report_detail(slug_or_date: str):
    lookup = parse_slug_to_date(slug_or_date) or slug_or_date
    report = get_report_by_slug_or_date(lookup)
    if not report:
        raise HTTPException(404, "Report not found")
    return _report_row_to_json(report)


def _report_row_to_json(r: dict) -> dict:
    out = dict(r)
    if out.get("clustering_params") and isinstance(out["clustering_params"], str):
        try:
            out["clustering_params"] = json.loads(out["clustering_params"])
        except Exception:
            pass
    if out.get("created_at"):
        try:
            out["slug"] = generate_report_slug(ensure_date(out["created_at"]))
        except Exception:
            out["slug"] = (
                out["created_at"][:10] if isinstance(out["created_at"], str) else None
            )
    return out


# ---- Newsletter ----


class SubscribeRequest(BaseModel):
    email: str


@app.post("/api/subscribe")
def post_subscribe(body: SubscribeRequest):
    if not (body.email or "").strip():
        raise HTTPException(400, "email is required")
    subscribed = subscribe_newsletter(body.email.strip())
    return {
        "subscribed": subscribed,
        "message": "Subscribed" if subscribed else "Already subscribed",
    }


# ---- Events (30-hour window ending 7am UTC) ----


@app.get("/api/events")
def get_events(date: str | None = None):
    if date:
        try:
            end_dt = datetime.fromisoformat(date + "T07:00:00+00:00")
        except ValueError:
            raise HTTPException(400, "Invalid date format. Use yyyy-mm-dd")
    else:
        now = datetime.now(timezone.utc)
        end_dt = now.replace(hour=7, minute=0, second=0, microsecond=0)
        if now.hour < 7:
            end_dt = end_dt - timedelta(days=1)
    start_dt = end_dt - timedelta(hours=30)
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%S") + "Z"
    end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%S") + "Z"
    sources, events = get_events_for_date(start_iso, end_iso)
    return {
        "sources": [{"id": s["id"], "name": s["name"]} for s in sources],
        "events": events,
        "dateRange": {"startDate": start_iso, "endDate": end_iso},
    }
