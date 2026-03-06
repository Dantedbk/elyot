"""
Pipeline config: single source of truth for env + defaults (hybrid Meridian).
No secrets; API keys stay in os.environ only.
"""

import os


def _int(key: str, default: int) -> int:
    v = os.environ.get(key)
    if v is None or v.strip() == "":
        return default
    try:
        return int(v.strip())
    except ValueError:
        return default


def _str(key: str, default: str) -> str:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip() or default


def _bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes")


# Scrape / keyword search
def scrape_timeout_per_url() -> int:
    return _int("SCRAPE_TIMEOUT_PER_URL", 15)


def scrape_concurrency_max() -> int:
    return _int("SCRAPE_CONCURRENCY_MAX", 20)


def scrape_whitelist_search_size() -> int:
    return _int("SCRAPE_WHITELIST_SEARCH_SIZE", 60)


def scrape_whitelist_scrape_candidates() -> int:
    return _int("SCRAPE_WHITELIST_SCRAPE_CANDIDATES", 20)


def scrape_retries() -> int:
    return _int("SCRAPE_RETRIES", 3)


def scrape_domain_cooldown_s() -> float:
    v = os.environ.get("SCRAPE_DOMAIN_COOLDOWN_S", "2.0").strip()
    try:
        return float(v)
    except ValueError:
        return 2.0


# RSS / worker
def scheduler_interval_minutes() -> int:
    return _int("SCHEDULER_INTERVAL_MINUTES", 15)


def ingest_default_limit_sources() -> int | None:
    v = os.environ.get("INGEST_DEFAULT_LIMIT_SOURCES", "").strip()
    if not v:
        return None
    try:
        n = int(v)
        return n if n > 0 else None
    except ValueError:
        return None


def process_default_limit() -> int:
    return _int("PROCESS_DEFAULT_LIMIT", 50)


def worker_scrape_timeout() -> int:
    return _int("WORKER_SCRAPE_TIMEOUT", 15)


def worker_browser_timeout_ms() -> int:
    return _int("WORKER_BROWSER_TIMEOUT_MS", 30000)


# LLM / embedding (read-only for GET /api/config; no API keys)
def enable_llm_representation() -> bool:
    return _bool("ENABLE_LLM_REPRESENTATION", False)


def gemini_model() -> str:
    return _str("GEMINI_MODEL", "gemini-1.5-flash")


def openai_model() -> str:
    return _str("OPENAI_MODEL", "gpt-4o-mini")


def embedding_model() -> str:
    return _str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def embedding_service_url() -> str:
    return _str("EMBEDDING_SERVICE_URL", "")


def embedding_service_used() -> bool:
    return bool(embedding_service_url())


def get_config_for_api() -> dict:
    """Read-only pipeline knobs for GET /api/config (no secrets)."""
    return {
        "scrape": {
            "timeout_per_url": scrape_timeout_per_url(),
            "concurrency_max": scrape_concurrency_max(),
            "whitelist_search_size": scrape_whitelist_search_size(),
            "whitelist_scrape_candidates": scrape_whitelist_scrape_candidates(),
            "retries": scrape_retries(),
            "domain_cooldown_s": scrape_domain_cooldown_s(),
        },
        "rss": {
            "scheduler_interval_minutes": scheduler_interval_minutes(),
            "process_default_limit": process_default_limit(),
            "worker_scrape_timeout": worker_scrape_timeout(),
            "worker_browser_timeout_ms": worker_browser_timeout_ms(),
        },
        "llm": {
            "enable_llm_representation": enable_llm_representation(),
            "gemini_model": gemini_model(),
            "openai_model": openai_model(),
            "embedding_model": embedding_model(),
            "embedding_service_used": embedding_service_used(),
        },
    }
