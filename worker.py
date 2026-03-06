"""
Queue worker (Meridian-style): process ingested_items with status NEW by scraping and updating DB.
Runs in a background thread; ingestor pushes new item IDs to the queue.
"""

import queue
import threading
from typing import Callable

from article_scraper import scrape_article, scrape_article_with_browser
from config import worker_browser_timeout_ms, worker_scrape_timeout
from database import get_item_with_source, get_items_by_ids, get_pending_item_ids, mark_processed
from representation import enrich_item

# In-process queue of (item_id, url) to process. Ingestor or API can put batches here.
processing_queue: queue.Queue[tuple[int, str]] = queue.Queue()


# Meridian-style: minimum content length to consider fetch successful (avoid stub/partial pages)
_MIN_CONTENT_CHARS = 80


def process_one(item_id: int, url: str) -> None:
    """Scrape one URL, update ingested_items, optionally run LLM representation + embeddings.
    Meridian-style: fetch-first, browser fallback for paywall or when fetch returns too little."""
    row = get_item_with_source(item_id)
    if row is None:
        mark_processed(item_id, None, "item_or_source_not_found")
        return
    use_browser = row.get("rss_paywall")
    article = None
    if use_browser:
        article = scrape_article_with_browser(url, timeout=worker_browser_timeout_ms())
    else:
        article = scrape_article(url, timeout=worker_scrape_timeout())
        if not article or not article.text or len(article.text.strip()) < _MIN_CONTENT_CHARS:
            article = scrape_article_with_browser(url, timeout=worker_browser_timeout_ms())
    if article and article.text:
        mark_processed(item_id, article.text, None)
        try:
            enrich_item(item_id, article.title or "", url, article.text)
        except Exception:
            pass
    else:
        mark_processed(item_id, None, "fetch_or_extract_failed")


def worker_loop() -> None:
    """Consume from processing_queue and process each (item_id, url)."""
    while True:
        try:
            item_id, url = processing_queue.get(timeout=5)
        except queue.Empty:
            continue
        try:
            process_one(item_id, url)
        except Exception:
            mark_processed(item_id, None, "exception")
        processing_queue.task_done()


def start_worker_thread() -> threading.Thread:
    """Start the background worker thread; return the thread."""
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    return t


def enqueue_pending(limit: int = 50) -> int:
    """Load NEW items from DB into processing_queue; return count enqueued."""
    rows = get_pending_item_ids(limit=limit)
    for item_id, url in rows:
        processing_queue.put((item_id, url))
    return len(rows)


def enqueue_item_ids(item_ids: list[int]) -> None:
    """Enqueue by fetching (id, url) from DB for each id."""
    for item_id, url in get_items_by_ids(item_ids):
        processing_queue.put((item_id, url))
