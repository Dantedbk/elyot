"""
Elyot configuration — validated settings via frozen dataclasses.
All env vars read once at import; no secrets exposed via API.
"""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScrapeConfig:
    timeout_per_url: int = 15
    concurrency_max: int = 20
    retries: int = 3
    domain_cooldown_s: float = 2.0
    min_content_length: int = 120


@dataclass(frozen=True)
class RSSConfig:
    scheduler_interval_minutes: int = 15
    ingest_batch_limit: int = 100
    process_batch_limit: int = 50
    max_consecutive_failures: int = 5


@dataclass(frozen=True)
class NLPConfig:
    max_keywords: int = 60
    tfidf_max_df_pct: float = 85.0
    phrases_per_keyword: int = 30
    max_phrases_per_source: int = 3
    min_sentence_length: int = 20
    max_sentence_length: int = 500
    entity_min_mentions: int = 1


@dataclass(frozen=True)
class SignalConfig:
    windows_hours: list[int] = field(default_factory=lambda: [1, 6, 24, 72])
    min_articles_for_signal: int = 2
    trend_threshold: float = 0.15


@dataclass(frozen=True)
class KeywordPipelineConfig:
    spike_threshold: float = 2.0          # keyword is emerging if score > N× baseline
    min_sources_for_signal: int = 2       # cross-source agreement minimum
    watchlist_boost: float = 1.5          # boost factor for watchlist keywords
    entity_boost: float = 1.2             # boost for keywords matching known entities
    baseline_lookback: int = 10           # how many historical records for baseline
    max_phrases_per_keyword: int = 15     # phrases to keep per keyword in output
    ngram_dedup: bool = True              # subsume unigrams into containing n-grams
    phrase_relevance_threshold: float = 0.2   # min relevance score for phrase inclusion
    neutral_agreement_floor: float = 0.2      # floor for cross-source agreement on neutral keywords
    use_spacy_context: bool = True            # spaCy clause extraction for sentiment (primary engine)
    spacy_model: str = "en_core_web_sm"       # spaCy model for dependency parsing


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool = False
    gemini_model: str = "gemini-2.0-flash"
    openai_model: str = "gpt-4o-mini"


def _int(key: str, default: int) -> int:
    v = os.environ.get(key, "").strip()
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    v = os.environ.get(key, "").strip()
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes")


def _str(key: str, default: str) -> str:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip() or default


def load_config():
    """Load all config from environment. Called once at startup."""
    return {
        "scrape": ScrapeConfig(
            timeout_per_url=_int("SCRAPE_TIMEOUT_PER_URL", 15),
            concurrency_max=_int("SCRAPE_CONCURRENCY_MAX", 20),
            retries=_int("SCRAPE_RETRIES", 3),
            domain_cooldown_s=_float("SCRAPE_DOMAIN_COOLDOWN_S", 2.0),
            min_content_length=_int("SCRAPE_MIN_CONTENT_LENGTH", 120),
        ),
        "rss": RSSConfig(
            scheduler_interval_minutes=_int("SCHEDULER_INTERVAL_MINUTES", 15),
            ingest_batch_limit=_int("INGEST_BATCH_LIMIT", 100),
            process_batch_limit=_int("PROCESS_BATCH_LIMIT", 50),
            max_consecutive_failures=_int("MAX_CONSECUTIVE_FAILURES", 5),
        ),
        "nlp": NLPConfig(
            max_keywords=_int("NLP_MAX_KEYWORDS", 60),
            tfidf_max_df_pct=_float("NLP_TFIDF_MAX_DF_PCT", 85.0),
            phrases_per_keyword=_int("NLP_PHRASES_PER_KEYWORD", 30),
            max_phrases_per_source=_int("NLP_MAX_PHRASES_PER_SOURCE", 3),
            min_sentence_length=_int("NLP_MIN_SENTENCE_LENGTH", 20),
            max_sentence_length=_int("NLP_MAX_SENTENCE_LENGTH", 500),
            entity_min_mentions=_int("NLP_ENTITY_MIN_MENTIONS", 1),
        ),
        "signal": SignalConfig(
            min_articles_for_signal=_int("SIGNAL_MIN_ARTICLES", 2),
            trend_threshold=_float("SIGNAL_TREND_THRESHOLD", 0.15),
        ),
        "keyword_pipeline": KeywordPipelineConfig(
            spike_threshold=_float("KW_SPIKE_THRESHOLD", 2.0),
            min_sources_for_signal=_int("KW_MIN_SOURCES", 2),
            watchlist_boost=_float("KW_WATCHLIST_BOOST", 1.5),
            entity_boost=_float("KW_ENTITY_BOOST", 1.2),
            baseline_lookback=_int("KW_BASELINE_LOOKBACK", 10),
            max_phrases_per_keyword=_int("KW_MAX_PHRASES", 15),
            ngram_dedup=_bool("KW_NGRAM_DEDUP", True),
            phrase_relevance_threshold=_float("KW_PHRASE_RELEVANCE_THRESHOLD", 0.2),
            neutral_agreement_floor=_float("KW_NEUTRAL_AGREEMENT_FLOOR", 0.2),
            use_spacy_context=_bool("KW_USE_SPACY_CONTEXT", False),
            spacy_model=_str("KW_SPACY_MODEL", "en_core_web_sm"),
        ),

        "llm": LLMConfig(
            enabled=_bool("ENABLE_LLM", False),
            gemini_model=_str("GEMINI_MODEL", "gemini-2.0-flash"),
            openai_model=_str("OPENAI_MODEL", "gpt-4o-mini"),
        ),
    }


# Singleton
CFG = load_config()
SCRAPE: ScrapeConfig = CFG["scrape"]
RSS: RSSConfig = CFG["rss"]
NLP: NLPConfig = CFG["nlp"]
SIGNAL: SignalConfig = CFG["signal"]
KW_PIPELINE: KeywordPipelineConfig = CFG["keyword_pipeline"]
LLM: LLMConfig = CFG["llm"]


# Credibility weights for source-weighted sentiment
CREDIBILITY_WEIGHTS = {"high": 1.0, "medium": 0.7, "low": 0.4}


def public_config() -> dict:
    """Safe subset for GET /api/config — no secrets."""
    return {
        "scrape": {
            "timeout_per_url": SCRAPE.timeout_per_url,
            "concurrency_max": SCRAPE.concurrency_max,
            "retries": SCRAPE.retries,
            "domain_cooldown_s": SCRAPE.domain_cooldown_s,
        },
        "rss": {
            "scheduler_interval_minutes": RSS.scheduler_interval_minutes,
            "process_batch_limit": RSS.process_batch_limit,
        },
        "nlp": {
            "max_keywords": NLP.max_keywords,
            "tfidf_max_df_pct": NLP.tfidf_max_df_pct,
        },
        "signal": {
            "windows_hours": SIGNAL.windows_hours,
            "trend_threshold": SIGNAL.trend_threshold,
        },
        "keyword_pipeline": {
            "spike_threshold": KW_PIPELINE.spike_threshold,
            "min_sources_for_signal": KW_PIPELINE.min_sources_for_signal,
            "watchlist_boost": KW_PIPELINE.watchlist_boost,
            "entity_boost": KW_PIPELINE.entity_boost,
        },
        "llm": {"enabled": LLM.enabled},
    }
