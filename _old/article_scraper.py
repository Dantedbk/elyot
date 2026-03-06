import argparse
import asyncio
import contextlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx
import requests
from ddgs import DDGS
import trafilatura

# Rotating UAs (Meridian-style) to reduce fingerprinting
USER_AGENTS = [
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; SM-S908B) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
]
UA = USER_AGENTS[0]  # default for sync session
TRACKING_PARAMS = frozenset({"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"})
RETRIES = 3
RETRY_DELAY_BASE = 1.0
DOMAIN_COOLDOWN_S = 2.0  # per-domain delay between requests (Meridian-style)

_local = threading.local()


def _session() -> requests.Session:
    if not getattr(_local, "session", None):
        s = requests.Session()
        s.headers.update({"User-Agent": random.choice(USER_AGENTS)})
        _local.session = s
    return _local.session


def _clean_url(url: str) -> str:
    """Strip tracking params (utm_*, fbclid, gclid) like Meridian."""
    try:
        p = urlparse(url)
        q = parse_qs(p.query, keep_blank_values=True)
        q_clean = {k: v for k, v in q.items() if k.lower() not in TRACKING_PARAMS}
        new_query = urlencode(q_clean, doseq=True)
        return urlunparse((p.scheme, p.netloc, p.path, p.params, new_query, p.fragment))
    except Exception:
        return url


BLOCKED = ("wikipedia.org", "wikimedia.org", "wiktionary.org", "wikiquote.org", "wikibooks.org", "wikiversity.org", "wikinews.org", "wikidata.org", "wiki.")

@contextlib.contextmanager
def _quiet_primp():
    orig = sys.stderr
    class _F:
        def __init__(self, s): self._s = s
        def write(self, x): self._s.write(x) if not ("Impersonate" in x and "does not exist" in x) else None
        def __getattr__(self, n): return getattr(self._s, n)
    sys.stderr = _F(orig)
    try:
        yield
    finally:
        sys.stderr = orig

def _blocked(url: str) -> bool:
    try:
        return any(b in (urlparse(url).netloc or "").lower() for b in BLOCKED)
    except Exception:
        return True


def _normalize_domain(domain: str) -> str:
    return (domain or "").lower().lstrip("www.")


def _url_allowed(url: str, allowed_domains: set[str] | None) -> bool:
    """If allowed_domains is None, allow; else allow only if url's host is in the set."""
    if allowed_domains is None:
        return True
    try:
        host = _normalize_domain(urlparse(url).netloc or "")
        if not host:
            return False
        if host in allowed_domains:
            return True
        return any(host == d or host.endswith("." + d) for d in allowed_domains)
    except Exception:
        return False

@dataclass
class Article:
    title: str
    url: str
    text: str
    source: str | None = None


# When whitelist is on: request more raw results and scrape more candidates so we still hit max_search after some fail
WHITELIST_SEARCH_SIZE = 60
WHITELIST_SCRAPE_CANDIDATES = 20  # scrape this many whitelisted URLs, then return first max_search that succeed


def search_articles(keyword: str, max_results: int = 10) -> list[dict]:
    out = []
    fetch = min(max_results * 2, 80)  # cap so DDG request is reasonable
    fetch = max(fetch, 20)
    with _quiet_primp():
        for r in DDGS().news(keyword, max_results=fetch):
            h = (r.get("url") or r.get("href") or "").strip()
            if h and not _blocked(h):
                out.append({"title": r.get("title", ""), "href": h})
                if len(out) >= max_results:
                    break
    return out

def _extract_article(html: str, url: str) -> Article | None:
    text = trafilatura.extract(html, include_comments=False, include_tables=False, no_fallback=False)
    if not (text and text.strip()):
        return None
    meta = trafilatura.extract_metadata(html)
    return Article(
        title=(meta.title if meta else None) or url,
        url=url,
        text=text.strip(),
        source=urlparse(url).netloc or None,
    )


def scrape_article(url: str, timeout: int = 15) -> Article | None:
    """Fetch and extract one article; retries with exponential backoff (Meridian-style)."""
    url = _clean_url(url)
    for attempt in range(RETRIES):
        try:
            resp = _session().get(url, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()
            out = _extract_article(resp.text, url)
            if out:
                return out
        except requests.RequestException:
            pass
        if attempt < RETRIES - 1:
            time.sleep(RETRY_DELAY_BASE * (2**attempt))
    return None


def scrape_article_with_browser(url: str, timeout: int = 30000) -> Article | None:
    """Optional paywall path: use Playwright headless browser, then trafilatura. Meridian-style cookie/paywall scripts."""
    url = _clean_url(url)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(
                user_agent=random.choice(USER_AGENTS),
                viewport={"width": 390, "height": 844},
            )
            page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            page.wait_for_timeout(2000)
            # Cookie consent / paywall removal (simplified Meridian-style)
            page.evaluate("""() => {
                const cookieButtons = Array.from(document.querySelectorAll('button, a')).filter(el =>
                    el.textContent && (el.textContent.toLowerCase().includes('accept') && (el.textContent.toLowerCase().includes('cookie') || el.textContent.toLowerCase().includes('consent')))
                );
                if (cookieButtons.length) cookieButtons[0].click();
            }""")
            page.wait_for_timeout(1000)
            page.evaluate("""() => {
                document.querySelectorAll('[id*="paywall" i], [class*="paywall" i], [id*="subscribe" i], [class*="subscribe" i], .modal, .modal-backdrop').forEach(el => el.remove());
                document.body.style.overflow = 'auto';
            }""")
            html = page.content()
        finally:
            browser.close()
    return _extract_article(html, url)


async def scrape_article_async(client: httpx.AsyncClient, url: str, timeout: int = 15) -> Article | None:
    """Fetch and extract one article with retries (Meridian-style)."""
    url = _clean_url(url)
    for attempt in range(RETRIES):
        try:
            r = await client.get(url, timeout=timeout, follow_redirects=True)
            r.raise_for_status()
            out = _extract_article(r.text, url)
            if out:
                return out
        except httpx.HTTPError:
            pass
        if attempt < RETRIES - 1:
            await asyncio.sleep(RETRY_DELAY_BASE * (2**attempt))
    return None


async def scrape_articles_async(
    keyword: str,
    max_search: int = 10,
    timeout_per_url: int = 15,
    concurrency: int = 12,
    allowed_domains: set[str] | None = None,
    whitelist_search_size: int | None = None,
    whitelist_scrape_candidates: int | None = None,
) -> list[Article]:
    """Async path: many concurrent fetches with httpx. allowed_domains=whitelist (exact sources only)."""
    urls = []
    seen = set()
    wl_search = whitelist_search_size if whitelist_search_size is not None else WHITELIST_SEARCH_SIZE
    wl_cap = whitelist_scrape_candidates if whitelist_scrape_candidates is not None else WHITELIST_SCRAPE_CANDIDATES
    raw_size = wl_search if allowed_domains else max_search
    url_cap = wl_cap if allowed_domains else None  # when whitelist on, collect more to scrape
    for item in search_articles(keyword, max_results=raw_size):
        url = (item.get("href") or "").strip()
        if url and not _blocked(url) and _url_allowed(url, allowed_domains) and url not in seen:
            seen.add(url)
            urls.append(url)
            if url_cap and len(urls) >= url_cap:
                break
            if not allowed_domains and len(urls) >= max_search:
                break
    if not urls:
        return []
    sem = asyncio.Semaphore(concurrency)
    domain_last: dict[str, float] = {}
    domain_lock = asyncio.Lock()

    async def fetch_one(client: httpx.AsyncClient, u: str) -> Article | None:
        async with sem:
            domain = (urlparse(u).netloc or "").lower()
            if domain:
                async with domain_lock:
                    now = time.monotonic()
                    last = domain_last.get(domain, 0)
                    wait = DOMAIN_COOLDOWN_S - (now - last)
                    if wait > 0:
                        await asyncio.sleep(wait)
                        now = time.monotonic()
                    domain_last[domain] = now
            return await scrape_article_async(client, u, timeout_per_url)

    async with httpx.AsyncClient(
        headers={"User-Agent": random.choice(USER_AGENTS)},
        timeout=timeout_per_url,
    ) as client:
        results = await asyncio.gather(*[fetch_one(client, u) for u in urls], return_exceptions=True)
    successful = [r for r in results if isinstance(r, Article)]
    return successful[:max_search]


def scrape_articles(
    keyword: str,
    max_search: int = 10,
    timeout_per_url: int = 15,
    workers: int = 5,
    allowed_domains: set[str] | None = None,
):
    """Scrape articles; workers>1 uses thread pool. allowed_domains=whitelist (exact sources only)."""
    urls = []
    seen = set()
    raw_size = WHITELIST_SEARCH_SIZE if allowed_domains else max_search
    url_cap = WHITELIST_SCRAPE_CANDIDATES if allowed_domains else None
    for item in search_articles(keyword, max_results=raw_size):
        url = (item.get("href") or "").strip()
        if url and not _blocked(url) and _url_allowed(url, allowed_domains) and url not in seen:
            seen.add(url)
            urls.append(url)
            if url_cap and len(urls) >= url_cap:
                break
            if not allowed_domains and len(urls) >= max_search:
                break
    if workers <= 1:
        count = 0
        for url in urls:
            if count >= max_search:
                break
            a = scrape_article(url, timeout=timeout_per_url)
            if a:
                yield a
                count += 1
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(urls) or 1)) as ex:
        futures = [ex.submit(scrape_article, url, timeout_per_url) for url in urls]
        count = 0
        for fut in as_completed(futures):
            if count >= max_search:
                break
            a = fut.result()
            if a:
                yield a
                count += 1

def main():
    p = argparse.ArgumentParser(description="Search news by keyword and scrape content.")
    p.add_argument("keyword", help="Search phrase")
    p.add_argument("-n", "--max", type=int, default=5, help="Max articles (default: 5)")
    p.add_argument("-o", "--output", help="Output file path")
    p.add_argument("--timeout", type=int, default=15, help="Timeout per URL (default: 15)")
    p.add_argument("-j", "--workers", type=int, default=5, help="Parallel workers (default: 5)")
    p.add_argument("--async", dest="use_async", action="store_true", help="Use async (httpx) path; -j is concurrency")
    p.add_argument("--whitelist", metavar="PATH", help="Only scrape domains in this sources.json (exact sources)")
    args = p.parse_args()
    allowed = None
    if args.whitelist:
        path = Path(args.whitelist)
        if not path.exists():
            sys.exit(f"Whitelist file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        allowed = set()
        for tier in ("high_credibility", "medium_credibility", "low_credibility"):
            for d in data.get(tier, []):
                allowed.add(_normalize_domain(d))
    if args.use_async:
        articles = asyncio.run(scrape_articles_async(args.keyword, max_search=args.max, timeout_per_url=args.timeout, concurrency=args.workers, allowed_domains=allowed))
    else:
        articles = list(scrape_articles(args.keyword, max_search=args.max, timeout_per_url=args.timeout, workers=args.workers, allowed_domains=allowed))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for a in articles:
                f.write(f"# {a.title}\nURL: {a.url}\n{f'Source: {a.source}\n' if a.source else ''}\n{a.text}\n\n---\n\n")
        print(f"Saved {len(articles)} article(s) to {args.output}")
    else:
        for a in articles:
            head = f"\n{'='*60}\nTitle: {a.title}\nURL: {a.url}\n{f'Source: {a.source}\n' if a.source else ''}\n"
            print(head + (a.text[:500] + "..." if len(a.text) > 500 else a.text))
        print(f"\nTotal: {len(articles)} article(s)")


if __name__ == "__main__":
    main()
