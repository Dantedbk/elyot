"""
Async worker — processes articles from the queue with concurrency,
retry logic, and NLP analysis pipeline.

Unlike the original single-threaded blocking worker, this uses:
1. asyncio-based concurrent scraping (N articles simultaneously)
2. Retry with exponential backoff for failed articles
3. Automatic NLP analysis + sentiment scoring post-scrape
4. Persistent status tracking (processing state survives in DB)
"""

import asyncio
import logging
import queue
import threading
import time

import database as db
from article_scraper import scrape_url, ScrapedArticle
from config import SCRAPE, RSS
from nlp_pipeline import extract_entities, analyze_article
from sentiment import analyze_article_sentiment, run_grounded_keyword_pipeline

log = logging.getLogger(__name__)

# In-memory queue for article IDs to process
processing_queue: queue.Queue[tuple[int, str]] = queue.Queue()


def enqueue_pending(limit: int | None = None):
    """Fetch NEW articles from DB and add to processing queue."""
    limit = limit or RSS.process_batch_limit
    articles = db.get_pending_articles(limit)
    count = 0
    for a in articles:
        processing_queue.put((a["id"], a["url"]))
        count += 1

    # Also retry failed articles
    retryable = db.get_retryable_articles(max_retries=SCRAPE.retries, limit=limit // 5 + 1)
    for a in retryable:
        processing_queue.put((a["id"], a["url"]))
        count += 1

    log.info("Enqueued %d articles (%d new, %d retries)", count, len(articles), len(retryable))
    return count


def enqueue_ids(article_ids: list[int]):
    """Enqueue specific article IDs."""
    conn_articles = db.get_pending_articles(limit=len(article_ids) + 100)
    id_url_map = {a["id"]: a["url"] for a in conn_articles}
    count = 0
    for aid in article_ids:
        url = id_url_map.get(aid)
        if url:
            processing_queue.put((aid, url))
            count += 1
    return count


async def process_one(article_id: int, url: str):
    """Process a single article: scrape → analyze → store."""
    db.mark_article_processing(article_id)

    try:
        import httpx
        async with httpx.AsyncClient() as client:
            result = await scrape_url(client, url)

        if result is None:
            db.mark_article_failed(article_id, "scrape_returned_none")
            return

        if result.text_length < SCRAPE.min_content_length:
            db.mark_article_failed(article_id, f"too_short:{result.text_length}")
            return

        # Store scraped content
        db.mark_article_processed(article_id, result.text, result.title)

        # Run NLP analysis
        article_data = {
            "id": article_id,
            "body": result.text,
            "title": result.title or "",
            "url": url,
            "source": result.source,
        }
        _run_nlp_analysis(article_id, article_data)

        log.info("Processed article %d (%d chars) from %s",
                 article_id, result.text_length, result.source)

    except Exception as e:
        log.exception("Error processing article %d", article_id)
        db.mark_article_failed(article_id, str(e)[:200])


def _run_nlp_analysis(article_id: int, article_data: dict):
    """Extract entities and sentiment, store in DB."""
    try:
        analysis = analyze_article(article_data)

        # Store entities and link to article
        for ent in analysis["entities"]:
            if ent["count"] < 1:
                continue
            entity_id = db.upsert_entity(
                ent["canonical"], ent["type"], ent["canonical"]
            )
            db.link_article_entity(article_id, entity_id, ent["count"])

        # Score sentiment for each sentence
        sentiment_rows = []
        for item in analysis["sentence_map"]:
            from sentiment import score_sentence
            sent_score = score_sentence(item["sentence"])

            # Link to first matching entity, or None for general sentences
            entity_id = None
            if item["entities"]:
                first_ent = item["entities"][0]
                entity_id = db.upsert_entity(
                    first_ent["name"], first_ent["type"], first_ent["name"]
                )

            sentiment_rows.append({
                "article_id": article_id,
                "entity_id": entity_id,
                "sentence": item["sentence"][:500],
                "score": sent_score["compound"],
                "magnitude": abs(sent_score["compound"]),
                "label": sent_score["label"],
                "market_relevance": item["market_relevance"],
            })

        if sentiment_rows:
            db.insert_sentiments_batch(sentiment_rows)

    except Exception:
        log.exception("NLP analysis failed for article %d", article_id)


async def worker_loop_async():
    """Async worker loop — processes items from queue with concurrency."""
    sem = asyncio.Semaphore(4)  # Process up to 4 articles concurrently
    batch_counter = 0

    while True:
        tasks = []
        # Drain up to 4 items from queue
        for _ in range(4):
            try:
                article_id, url = processing_queue.get_nowait()
                async def _process(aid=article_id, u=url):
                    async with sem:
                        await process_one(aid, u)
                tasks.append(_process())
            except queue.Empty:
                break

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            batch_counter += len(tasks)
            # Run batch keyword pipeline every 20 processed articles
            if batch_counter >= 20:
                _run_keyword_pipeline_batch()
                batch_counter = 0
        else:
            # On idle, if we processed anything this cycle, run keyword pipeline
            if batch_counter > 0:
                _run_keyword_pipeline_batch()
                batch_counter = 0
            await asyncio.sleep(2)


def _run_keyword_pipeline_batch():
    """Run the grounded keyword pipeline on recently processed articles."""
    try:
        articles = db.get_processed_articles(limit=200, hours=24)
        if not articles:
            return
        result = run_grounded_keyword_pipeline(articles, window_hours=24)
        stored = result.get("stored_signals_count", 0)
        kw_count = len(result.get("keywords", []))
        log.info("Keyword pipeline: %d keywords, %d grounded signals stored",
                 kw_count, stored)
    except Exception:
        log.exception("Keyword pipeline batch failed")


def worker_thread_target():
    """Entry point for the background worker thread."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    log.info("Worker thread started")
    try:
        loop.run_until_complete(worker_loop_async())
    except Exception:
        log.exception("Worker thread crashed")
    finally:
        loop.close()


_worker_thread: threading.Thread | None = None


def start_worker():
    """Start the background worker thread."""
    global _worker_thread
    if _worker_thread and _worker_thread.is_alive():
        return
    _worker_thread = threading.Thread(
        target=worker_thread_target,
        daemon=True,
        name="elyot-worker",
    )
    _worker_thread.start()
    log.info("Worker thread launched")


def queue_size() -> int:
    return processing_queue.qsize()
