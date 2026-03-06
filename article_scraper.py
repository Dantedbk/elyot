"""
Async article scraper — concurrent content extraction with rate limiting.
Uses trafilatura for content extraction, httpx for async HTTP, with
per-domain cooldown and retry logic.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import trafilatura

from config import SCRAPE

log = logging.getLogger(__name__)

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/17.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
]
_ua_idx = 0


def _rotate_ua() -> str:
    global _ua_idx
    ua = _USER_AGENTS[_ua_idx % len(_USER_AGENTS)]
    _ua_idx += 1
    return ua


@dataclass
class ScrapedArticle:
    title: str | None
    url: str
    text: str
    source: str
    text_length: int


# Per-domain rate limiter (shared across concurrent tasks)
_domain_last_access: dict[str, float] = {}
_domain_lock = asyncio.Lock()


async def _wait_for_domain(domain: str):
    """Ensure minimum cooldown between requests to the same domain."""
    async with _domain_lock:
        last = _domain_last_access.get(domain, 0.0)
        elapsed = time.monotonic() - last
        wait = SCRAPE.domain_cooldown_s - elapsed
        if wait > 0:
            await asyncio.sleep(wait)
        _domain_last_access[domain] = time.monotonic()


async def scrape_url(client: httpx.AsyncClient, url: str) -> ScrapedArticle | None:
    """Scrape a single URL with retries and domain rate limiting."""
    domain = urlparse(url).netloc
    for attempt in range(SCRAPE.retries):
        try:
            await _wait_for_domain(domain)
            resp = await client.get(
                url,
                headers={"User-Agent": _rotate_ua()},
                timeout=SCRAPE.timeout_per_url,
                follow_redirects=True,
            )
            resp.raise_for_status()
            html = resp.text
            if not html or len(html) < 200:
                return None

            text = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )
            if not text or len(text) < SCRAPE.min_content_length:
                return None

            meta = trafilatura.extract_metadata(html)
            title = meta.title if meta and meta.title else None

            return ScrapedArticle(
                title=title,
                url=url,
                text=text,
                source=domain,
                text_length=len(text),
            )
        except httpx.TimeoutException:
            log.debug("Timeout scraping %s (attempt %d)", url, attempt + 1)
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (403, 429, 451):
                log.debug("Blocked %s: %s", url, e.response.status_code)
                return None  # Don't retry on access blocks
            log.debug("HTTP error %s: %s (attempt %d)", url, e, attempt + 1)
        except Exception:
            log.debug("Scrape error %s (attempt %d)", url, attempt + 1, exc_info=True)

        if attempt < SCRAPE.retries - 1:
            await asyncio.sleep(1.5 * (attempt + 1))  # Backoff

    return None


async def scrape_batch(urls: list[str]) -> list[ScrapedArticle]:
    """Scrape multiple URLs concurrently with semaphore-based throttling."""
    sem = asyncio.Semaphore(SCRAPE.concurrency_max)

    async def _bounded(client: httpx.AsyncClient, url: str) -> ScrapedArticle | None:
        async with sem:
            return await scrape_url(client, url)

    async with httpx.AsyncClient() as client:
        tasks = [_bounded(client, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    articles = []
    for r in results:
        if isinstance(r, ScrapedArticle):
            articles.append(r)
        elif isinstance(r, Exception):
            log.debug("Batch scrape exception: %s", r)
    return articles


def scrape_url_sync(url: str) -> ScrapedArticle | None:
    """Synchronous wrapper for single URL scrape (for worker thread)."""
    return asyncio.run(
        _scrape_single(url)
    )


async def _scrape_single(url: str) -> ScrapedArticle | None:
    async with httpx.AsyncClient() as client:
        return await scrape_url(client, url)
