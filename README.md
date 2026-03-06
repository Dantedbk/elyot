# Article Scraper

Python script that takes a **keyword**, searches for articles (via DuckDuckGo), and **scrapes** the main text from each result.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**CLI**

```bash
# Search and scrape 5 articles (default)
python article_scraper.py "python web scraping"

# Scrape up to 10 articles
python article_scraper.py "machine learning" -n 10

# Save to a file
python article_scraper.py "climate change" -o articles.txt
```

**As a module**

```python
from article_scraper import scrape_articles, Article

for article in scrape_articles("routers networking", max_search=5):
    print(article.title)
    print(article.url)
    print(article.text[:500])
```

## What it does

1. **Search** – Uses DuckDuckGo **news** search to find articles for your keyword (news sites only).
2. **Filter** – Wikipedia and related sites (Wikimedia, Wiktionary, etc.) are excluded.
3. **Scrape** – Fetches each URL and uses [trafilatura](https://trafilatura.readthedocs.io/) to extract the main article text (ignoring nav, ads, etc.).

Results are returned as `Article` objects with `title`, `url`, `text`, and `source` (domain).

## API + TypeScript frontend

The backend serves **sources** and runs the **scraper** so the frontend can search and show articles with credibility badges.

**1. Install Python deps and run API**

```bash
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

**2. Install frontend deps and run dev server**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 . The Vite dev server proxies `/api` to the Python backend (port 8000). **Latest** shows scraped articles from Meridian sources (RSS feeds). **Search** uses DuckDuckGo keyword search. Articles are tagged with high/medium/low credibility.

**API**

- `GET /api/sources` – returns `{ high_credibility, medium_credibility, low_credibility }` from `sources.json`.
- `GET /api/latest` – recently scraped articles from Meridian sources (RSS pipeline). Primary data flow.
- `GET /api/export/latest` – export scraped articles as JSONL (ML-readable, full text + optional Meridian analysis).
- `POST /api/insights/generate?limit=50` – ML insights from scraped articles: TF-IDF word relevance, phrase retrieval, VADER sentiment.
- `POST /api/scrape` – body `{ "keyword": "...", "max": 5 }` – returns `{ "articles": [{ title, url, text, source, credibility }, ...] }`.

## CLI options

| Option            | Description                                          |
| ----------------- | ---------------------------------------------------- |
| `keyword`         | Search phrase (positional)                           |
| `-n`, `--max`     | Max number of articles to search/scrape (default: 5) |
| `-o`, `--output`  | Write results to a text file                         |
| `-j`, `--workers` | Parallel workers for scraping (default: 5)           |
| `--timeout`       | Request timeout per URL in seconds (default: 15)     |

- **Thread pool** (default): `workers > 1` fetches URLs in parallel with `requests`; each thread reuses a session.
- **Async path** (`--async`): uses `httpx` + asyncio with a semaphore and **per-domain cooldown** (2s between requests to the same host), plus retries and rotating user-agents. Example: `python article_scraper.py "AI" -n 15 --async -j 12`.

**Meridian-inspired behavior** (from the [meridian](meridian/) repo): URL cleaning (strip `utm_*`, `fbclid`, `gclid`), rotating user-agents, 3 retries with exponential backoff per article, and per-domain rate limiting in the async path to avoid hammering a single site.

The **API** uses the async path by default; request body can include `"concurrency": 12` (capped at 20).

### Whitelist (exact sources only)

- **CLI**: `--whitelist PATH` — only scrape URLs whose domain is in the given `sources.json` (any tier). Example: `python article_scraper.py "election" -n 10 --whitelist sources.json`.
- **API**: `POST /api/scrape` body: `"whitelist_only": true` — same filter using the server’s `sources.json`.
- **Frontend**: Check “Exact sources only” to restrict results to domains in the source tiers.

---

## RSS pipeline (Meridian-style)

The repo includes a **Python replica** of [Meridian](meridian/)’s RSS-based ingestion and queue processing. The **Meridian backend** (Cloudflare Workers, Durable Objects, Queues) lives in the `meridian/` folder; this section describes the in-repo Python equivalent.

### Flow

1. **Feeds** – `feeds.json` lists RSS sources (name, url, scrape_frequency_minutes, rss_paywall, credibility), aligned with `sources.json` domains where possible (BBC, NPR, Guardian, CNN, NYT, etc.).
2. **Ingestion** – `rss_ingestor.py` fetches each due feed, parses RSS/Atom (Meridian-style), and inserts new items into SQLite (`data/meridian.db`).
3. **Queue** – New item IDs are pushed to an in-process queue (replacing Meridian’s Cloudflare Queue).
4. **Worker** – A background thread (replacing Meridian’s Queue consumer + Workflow) pops items, runs `scrape_article()` (trafilatura), and updates `ingested_items` with `content_body_text` and status.

### API (RSS pipeline)

| Endpoint            | Description                                                                                                          |
| ------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `GET /api/feeds`    | List RSS sources (from DB, seeded from `feeds.json`).                                                                |
| `POST /api/ingest`  | Run ingestion for due sources; enqueue new items. Optional query: `limit_sources`. Returns `{ ingested, enqueued }`. |
| `GET /api/ingested` | List ingested items (optional `?limit=&status=`).                                                                    |
| `POST /api/process` | Enqueue NEW items for processing (body: `{ "limit": 50 }` or `{ "item_ids": [1,2,3] }`).                             |
| `GET /api/queue`    | Current queue size.                                                                                                  |
| `GET /api/config`   | Read-only pipeline config (scrape, rss, llm knobs; no secrets).                                                      |

On startup, the API initializes the DB, seeds `feeds.json` into `data_sources`, starts the worker thread, and starts a **scheduler** that runs ingestion every 15 minutes (configurable) and enqueues new IDs.

### Environment and pipeline controls

Pipeline knobs are read from environment variables with defaults in `config.py`. The frontend can read current values via `GET /api/config` (no secrets) and override some per request (e.g. scrape timeout, concurrency, whitelist caps).

| Variable                             | Default          | Description                                             |
| ------------------------------------ | ---------------- | ------------------------------------------------------- |
| **Scrape**                           |                  |                                                         |
| `SCRAPE_TIMEOUT_PER_URL`             | 15               | Timeout per URL (seconds).                              |
| `SCRAPE_CONCURRENCY_MAX`             | 20               | Max concurrency for async scrape.                       |
| `SCRAPE_WHITELIST_SEARCH_SIZE`       | 60               | DDG results to fetch when whitelist is on.              |
| `SCRAPE_WHITELIST_SCRAPE_CANDIDATES` | 20               | Max URLs to scrape when whitelist is on.                |
| `SCRAPE_RETRIES`                     | 3                | Retries per URL.                                        |
| `SCRAPE_DOMAIN_COOLDOWN_S`           | 2.0              | Per-domain delay (seconds) in async path.               |
| **RSS / worker**                     |                  |                                                         |
| `SCHEDULER_INTERVAL_MINUTES`         | 15               | Minutes between ingest runs.                            |
| `INGEST_DEFAULT_LIMIT_SOURCES`       | (none)           | If set, cap how many due sources to poll per run.       |
| `PROCESS_DEFAULT_LIMIT`              | 50               | Default limit for enqueue (process).                    |
| `WORKER_SCRAPE_TIMEOUT`              | 15               | Worker HTTP scrape timeout (seconds).                   |
| `WORKER_BROWSER_TIMEOUT_MS`          | 30000            | Worker browser (paywall) timeout (ms).                  |
| **LLM / embedding**                  |                  |                                                         |
| `ENABLE_LLM_REPRESENTATION`          | (off)            | Set to 1/true/yes to run LLM + embeddings after scrape. |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY`  |                  | For Gemini.                                             |
| `GEMINI_MODEL`                       | gemini-1.5-flash | Model name.                                             |
| `OPENAI_API_KEY`                     |                  | For OpenAI fallback.                                    |
| `OPENAI_MODEL`                       | gpt-4o-mini      | Model name.                                             |
| `OPENAI_BASE_URL`                    |                  | Optional base URL.                                      |
| `EMBEDDING_SERVICE_URL`              |                  | If set, use external embedding service.                 |
| `EMBEDDING_SERVICE_TOKEN`            |                  | Bearer token for embedding service.                     |
| `EMBEDDING_MODEL`                    | all-MiniLM-L6-v2 | In-process model when no service URL.                   |

**API overrides:** `POST /api/scrape` accepts optional body fields: `timeout_per_url`, `whitelist_search_size`, `whitelist_scrape_candidates`. `POST /api/ingest` accepts optional query `limit_sources`.

### Meridian backend (Cloudflare)

The full Meridian stack (Workers, Durable Objects per source, Queues, Workflows, R2) is in **`meridian/`**. To run it you need Cloudflare (Wrangler), PostgreSQL (Hyperdrive), R2, and the queue/workflow bindings. See `meridian/README.md` and `meridian/apps/backend/README.MD`. Our `feeds.json` and `sources.json` can be used to add equivalent sources in Meridian’s admin or seed.
#   e l y o t  
 