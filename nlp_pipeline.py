"""
Market-focused NLP pipeline for entity extraction and keyword analysis.

Unlike the original TF-IDF-only approach, this module:
1. Extracts named entities (companies, sectors, commodities, people, countries)
2. Uses a financial lexicon for domain-aware keyword scoring
3. Maps sentences to their relevant entities for aspect-based sentiment
4. Handles entity aliasing (AAPL → Apple, BTC → Bitcoin)
5. Keyword discovery pipeline: TF-IDF → entity cross-ref → watchlist injection → spike detection
6. Phrase retrieval with source diversity capping
"""

import re
import logging
from collections import Counter, defaultdict
from typing import Any

import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)

from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

from config import NLP, KW_PIPELINE

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Financial entity aliases — maps short forms/tickers to canonical names
# ---------------------------------------------------------------------------
ENTITY_ALIASES: dict[str, tuple[str, str]] = {
    # Companies
    "aapl": ("Apple", "company"), "apple inc": ("Apple", "company"),
    "googl": ("Google", "company"), "goog": ("Google", "company"),
    "alphabet": ("Google", "company"), "google": ("Google", "company"),
    "msft": ("Microsoft", "company"), "microsoft": ("Microsoft", "company"),
    "amzn": ("Amazon", "company"), "amazon": ("Amazon", "company"),
    "tsla": ("Tesla", "company"), "tesla": ("Tesla", "company"),
    "meta": ("Meta", "company"), "facebook": ("Meta", "company"),
    "nvda": ("Nvidia", "company"), "nvidia": ("Nvidia", "company"),
    "nflx": ("Netflix", "company"), "netflix": ("Netflix", "company"),
    "jpmorgan": ("JPMorgan", "company"), "jpm": ("JPMorgan", "company"),
    "goldman sachs": ("Goldman Sachs", "company"), "gs": ("Goldman Sachs", "company"),
    "openai": ("OpenAI", "company"),
    "spacex": ("SpaceX", "company"),
    # Crypto
    "btc": ("Bitcoin", "crypto"), "bitcoin": ("Bitcoin", "crypto"),
    "eth": ("Ethereum", "crypto"), "ethereum": ("Ethereum", "crypto"),
    "xrp": ("XRP", "crypto"), "ripple": ("XRP", "crypto"),
    "sol": ("Solana", "crypto"), "solana": ("Solana", "crypto"),
    # Commodities
    "crude oil": ("Oil", "commodity"), "brent": ("Oil", "commodity"),
    "wti": ("Oil", "commodity"), "petroleum": ("Oil", "commodity"),
    "gold": ("Gold", "commodity"), "xau": ("Gold", "commodity"),
    "silver": ("Silver", "commodity"), "xag": ("Silver", "commodity"),
    "natural gas": ("Natural Gas", "commodity"),
    "copper": ("Copper", "commodity"),
    "wheat": ("Wheat", "commodity"), "corn": ("Corn", "commodity"),
    "soybean": ("Soybeans", "commodity"),
    # Indices
    "s&p 500": ("S&P 500", "index"), "s&p500": ("S&P 500", "index"),
    "sp500": ("S&P 500", "index"), "spy": ("S&P 500", "index"),
    "dow jones": ("Dow Jones", "index"), "djia": ("Dow Jones", "index"),
    "nasdaq": ("NASDAQ", "index"), "qqq": ("NASDAQ", "index"),
    "ftse": ("FTSE 100", "index"), "ftse 100": ("FTSE 100", "index"),
    "nikkei": ("Nikkei 225", "index"), "dax": ("DAX", "index"),
    # Currencies
    "usd": ("USD", "currency"), "us dollar": ("USD", "currency"),
    "eur": ("EUR", "currency"), "euro": ("EUR", "currency"),
    "gbp": ("GBP", "currency"), "pound": ("GBP", "currency"),
    "jpy": ("JPY", "currency"), "yen": ("JPY", "currency"),
    "cny": ("CNY", "currency"), "yuan": ("CNY", "currency"),
    # Sectors
    "artificial intelligence": ("AI", "sector"), "ai": ("AI", "sector"),
    "machine learning": ("AI", "sector"),
    "semiconductor": ("Semiconductors", "sector"), "semiconductors": ("Semiconductors", "sector"),
    "chip": ("Semiconductors", "sector"), "chips": ("Semiconductors", "sector"),
    "electric vehicle": ("EVs", "sector"), "ev": ("EVs", "sector"),
    "renewable energy": ("Renewables", "sector"), "solar": ("Renewables", "sector"),
    "real estate": ("Real Estate", "sector"),
    "healthcare": ("Healthcare", "sector"), "pharma": ("Healthcare", "sector"),
    "biotech": ("Biotech", "sector"), "biotechnology": ("Biotech", "sector"),
    "fintech": ("Fintech", "sector"),
    "cybersecurity": ("Cybersecurity", "sector"),
    # Central banks / key actors
    "federal reserve": ("Fed", "company"), "fed": ("Fed", "company"),
    "ecb": ("ECB", "company"), "european central bank": ("ECB", "company"),
    "imf": ("IMF", "company"), "world bank": ("World Bank", "company"),
    "sec": ("SEC", "company"),
    "opec": ("OPEC", "company"),
}

# ---------------------------------------------------------------------------
# Financial stop words — high-frequency news terms with no market signal
# ---------------------------------------------------------------------------
FINANCIAL_STOP_WORDS = frozenset({
    "said", "according", "news", "year", "years", "just", "state",
    "video", "time", "reuters", "ap", "told", "also", "new", "first",
    "last", "one", "two", "like", "made", "make", "day", "week", "month",
    "people", "world", "report", "cbs", "getty", "associated", "press",
    "photo", "image", "click", "read", "share", "comment", "comments",
    "subscribe", "sign", "newsletter", "published", "updated", "source",
    "officials", "official", "government", "says", "statement",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
})

# ---------------------------------------------------------------------------
# Market relevance lexicon — words that signal financial/market context
# ---------------------------------------------------------------------------
MARKET_LEXICON: dict[str, float] = {
    # Strong market signals (1.0)
    "rally": 1.0, "crash": 1.0, "surge": 1.0, "plunge": 1.0,
    "soar": 1.0, "tumble": 1.0, "skyrocket": 1.0, "tank": 1.0,
    "bull": 1.0, "bear": 1.0, "bullish": 1.0, "bearish": 1.0,
    "ipo": 1.0, "merger": 1.0, "acquisition": 1.0, "buyout": 1.0,
    "bankruptcy": 1.0, "default": 1.0, "recession": 1.0, "inflation": 1.0,
    "deflation": 1.0, "stagflation": 1.0, "bubble": 1.0,
    "earnings": 1.0, "revenue": 1.0, "profit": 1.0, "loss": 1.0,
    "dividend": 1.0, "buyback": 1.0, "split": 1.0,
    # Medium market signals (0.7)
    "growth": 0.7, "decline": 0.7, "rise": 0.7, "fall": 0.7,
    "gain": 0.7, "drop": 0.7, "increase": 0.7, "decrease": 0.7,
    "volatility": 0.7, "volatile": 0.7, "correction": 0.7,
    "outlook": 0.7, "forecast": 0.7, "estimate": 0.7, "guidance": 0.7,
    "upgrade": 0.7, "downgrade": 0.7,
    "tariff": 0.7, "tariffs": 0.7, "sanction": 0.7, "sanctions": 0.7,
    "trade": 0.7, "export": 0.7, "import": 0.7,
    "regulation": 0.7, "deregulation": 0.7, "subsidy": 0.7,
    "interest rate": 0.7, "rate hike": 0.7, "rate cut": 0.7,
    "quantitative": 0.7, "stimulus": 0.7,
    "supply chain": 0.7, "shortage": 0.7, "surplus": 0.7,
    "layoff": 0.7, "layoffs": 0.7, "hiring": 0.7,
    # Mild market signals (0.4)
    "market": 0.4, "stock": 0.4, "bond": 0.4, "yield": 0.4,
    "investment": 0.4, "investor": 0.4, "investors": 0.4,
    "fund": 0.4, "hedge": 0.4, "portfolio": 0.4,
    "economy": 0.4, "economic": 0.4, "gdp": 0.4,
    "employment": 0.4, "unemployment": 0.4, "jobs": 0.4,
    "consumer": 0.4, "spending": 0.4, "demand": 0.4,
    "deal": 0.4, "contract": 0.4, "partnership": 0.4,
    "launch": 0.4, "expansion": 0.4, "restructuring": 0.4,
}


def resolve_entity(name: str) -> tuple[str, str] | None:
    """Resolve a name to its canonical entity form.
    Returns (canonical_name, entity_type) or None.
    """
    key = name.lower().strip()
    if key in ENTITY_ALIASES:
        return ENTITY_ALIASES[key]
    return None


def extract_entities(text: str) -> list[dict]:
    """Extract market-relevant entities from text using pattern matching and alias lookup.

    Returns list of {"name": str, "type": str, "canonical": str, "count": int}
    """
    if not text:
        return []

    text_lower = text.lower()
    found: dict[str, dict] = {}

    # Check all known aliases against the text
    for alias, (canonical, etype) in ENTITY_ALIASES.items():
        # Word boundary match to avoid partial matches
        pattern = r'\b' + re.escape(alias) + r'\b'
        matches = re.findall(pattern, text_lower)
        if matches:
            key = f"{canonical}::{etype}"
            if key not in found:
                found[key] = {
                    "name": canonical,
                    "type": etype,
                    "canonical": canonical,
                    "count": 0,
                }
            found[key]["count"] += len(matches)

    # Also look for capitalized multi-word names that might be companies/people
    # (basic NER via capitalization heuristic)
    cap_pattern = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b')
    for match in cap_pattern.finditer(text):
        name = match.group(1)
        # Skip common non-entity phrases
        if name.lower() in FINANCIAL_STOP_WORDS:
            continue
        key = f"{name}::unknown"
        if key not in found:
            found[key] = {
                "name": name,
                "type": "unknown",
                "canonical": name,
                "count": 0,
            }
        found[key]["count"] += 1

    entities = list(found.values())
    entities.sort(key=lambda e: e["count"], reverse=True)
    return entities


def extract_sentences(text: str) -> list[str]:
    """Split text into sentences, filtering by length constraints."""
    if not text:
        return []
    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = text.split(". ")

    return [
        s.strip() for s in sentences
        if NLP.min_sentence_length <= len(s.strip()) <= NLP.max_sentence_length
    ]


def compute_market_relevance(sentence: str) -> float:
    """Score a sentence's market relevance based on financial lexicon matches.
    Returns 0.0-1.0 where 1.0 = highly market-relevant.
    """
    words = sentence.lower().split()
    if not words:
        return 0.0
    scores = []
    for word in words:
        clean = word.strip(".,;:!?\"'()[]")
        if clean in MARKET_LEXICON:
            scores.append(MARKET_LEXICON[clean])

    # Also check multi-word phrases
    sent_lower = sentence.lower()
    for phrase, score in MARKET_LEXICON.items():
        if " " in phrase and phrase in sent_lower:
            scores.append(score)

    if not scores:
        return 0.0
    return min(1.0, sum(scores) / max(len(scores), 1))


def map_sentences_to_entities(
    sentences: list[str],
    entities: list[dict],
) -> list[dict]:
    """Map each sentence to its mentioned entities and compute market relevance.

    Returns list of {
        "sentence": str,
        "entities": [{"name": str, "type": str}],
        "market_relevance": float
    }
    """
    result = []
    for sent in sentences:
        sent_lower = sent.lower()
        matched_entities = []
        for entity in entities:
            name_lower = entity["canonical"].lower()
            if name_lower in sent_lower:
                matched_entities.append({
                    "name": entity["canonical"],
                    "type": entity["type"],
                })
            else:
                # Check aliases
                for alias, (canonical, _) in ENTITY_ALIASES.items():
                    if canonical == entity["canonical"]:
                        pattern = r'\b' + re.escape(alias) + r'\b'
                        if re.search(pattern, sent_lower):
                            matched_entities.append({
                                "name": entity["canonical"],
                                "type": entity["type"],
                            })
                            break

        relevance = compute_market_relevance(sent)
        result.append({
            "sentence": sent,
            "entities": matched_entities,
            "market_relevance": relevance,
        })
    return result


def run_tfidf(
    articles: list[dict],
    max_features: int | None = None,
    extra_stop_words: list[str] | None = None,
    max_df_pct: float | None = None,
) -> dict[str, Any]:
    """TF-IDF keyword extraction with financial stop words.

    Returns {
        "keywords": [{"word", "tfidf_score", "df", "df_pct", "idf", "market_relevance"}],
        "corpus_stats": {"n_docs", "vocab_size"}
    }
    """
    max_features = max_features or NLP.max_keywords
    max_df_pct = max_df_pct or NLP.tfidf_max_df_pct

    corpus = []
    for a in articles:
        title = (a.get("title") or "").strip()
        text = (a.get("body") or a.get("text") or "").strip()
        corpus.append(f"{title} {text}")

    if not corpus or not any(c.strip() for c in corpus):
        return {"keywords": [], "corpus_stats": {"n_docs": 0, "vocab_size": 0}}

    stop = set(ENGLISH_STOP_WORDS) | set(FINANCIAL_STOP_WORDS)
    if extra_stop_words:
        stop |= {w.lower().strip() for w in extra_stop_words if w}

    n_docs = len(corpus)
    max_df_val = max_df_pct / 100.0 if max_df_pct and 0 < max_df_pct < 100 and n_docs >= 2 else 1.0

    vectorizer = TfidfVectorizer(
        max_features=max_features * 2,
        stop_words=list(stop),
        ngram_range=(1, 3),  # Up to trigrams for phrases like "interest rate hike"
        min_df=1,
        max_df=max_df_val,
    )

    X = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()
    scores = X.sum(axis=0).A1
    doc_freq = (X > 0).sum(axis=0).A1
    idf = vectorizer.idf_

    pairs = list(zip(feature_names, scores, doc_freq, idf))
    pairs.sort(key=lambda x: x[1], reverse=True)

    keywords = []
    for word, score, df, idf_val in pairs[:max_features]:
        if score <= 0:
            continue
        mkt_rel = MARKET_LEXICON.get(word.lower(), 0.0)
        # Boost market-relevant terms
        boosted_score = score * (1.0 + mkt_rel)
        keywords.append({
            "word": str(word),
            "tfidf_score": round(float(boosted_score), 4),
            "raw_tfidf": round(float(score), 4),
            "df": int(df),
            "df_pct": round(100 * df / n_docs, 1) if n_docs > 0 else 0,
            "idf": round(float(idf_val), 4),
            "market_relevance": mkt_rel,
        })

    # Re-sort by boosted score
    keywords.sort(key=lambda k: k["tfidf_score"], reverse=True)

    return {
        "keywords": keywords[:max_features],
        "corpus_stats": {"n_docs": n_docs, "vocab_size": len(feature_names)},
    }


def analyze_article(article: dict) -> dict:
    """Full NLP analysis of a single article.

    Returns {
        "entities": [...],
        "sentences": [...],
        "sentence_map": [...],
        "market_relevance": float  (average)
    }
    """
    text = article.get("body") or article.get("text") or ""
    title = article.get("title") or ""
    full_text = f"{title}. {text}" if title else text

    entities = extract_entities(full_text)
    sentences = extract_sentences(text)
    sentence_map = map_sentences_to_entities(sentences, entities)

    avg_relevance = 0.0
    if sentence_map:
        avg_relevance = sum(s["market_relevance"] for s in sentence_map) / len(sentence_map)

    return {
        "entities": entities,
        "sentences": sentences,
        "sentence_map": sentence_map,
        "market_relevance": round(avg_relevance, 4),
    }


# ---------------------------------------------------------------------------
# Keyword discovery pipeline
# ---------------------------------------------------------------------------

def dedup_ngrams(keywords: list[dict]) -> list[dict]:
    """Remove unigrams that are subsumed by higher-scoring bigrams/trigrams.

    If 'interest rate' scores higher than 'interest' alone, drop 'interest'.
    """
    if not KW_PIPELINE.ngram_dedup:
        return keywords

    # Separate multi-word from single-word
    multi_words = {kw["word"] for kw in keywords if " " in kw["word"]}
    result = []
    for kw in keywords:
        word = kw["word"]
        if " " not in word:
            # Fix #1.1: word-boundary check instead of substring check
            subsumed = any(word in mw.split() for mw in multi_words)
            if subsumed:
                continue
        result.append(kw)
    return result


def cross_reference_entities(keywords: list[dict]) -> list[dict]:
    """Tag keywords that match known entities from ENTITY_ALIASES.

    Adds 'entity_match' and 'entity_type' fields; boosts score for entity-matched keywords.
    """
    for kw in keywords:
        match = resolve_entity(kw["word"])
        if match:
            canonical, etype = match
            kw["entity_match"] = canonical
            kw["entity_type"] = etype
            kw["tfidf_score"] = round(kw["tfidf_score"] * KW_PIPELINE.entity_boost, 4)
        else:
            kw["entity_match"] = None
            kw["entity_type"] = None
    return keywords


def inject_watchlist(keywords: list[dict], watchlist: list[dict]) -> list[dict]:
    """Inject watchlist terms into keyword list with boosted priority.

    Watchlist items not already in keywords are added with a synthetic score.
    Existing keywords that match watchlist get a score boost.

    Args:
        keywords: output from run_tfidf + dedup + entity cross-ref
        watchlist: list of {"keyword": str, "priority": float}
    """
    if not watchlist:
        return keywords

    existing_words = {kw["word"].lower() for kw in keywords}
    top_score = keywords[0]["tfidf_score"] if keywords else 1.0

    for wl_item in watchlist:
        wl_word = wl_item["keyword"].lower().strip()
        # Boost existing keyword if it matches watchlist
        found = False
        for kw in keywords:
            if kw["word"].lower() == wl_word:
                kw["tfidf_score"] = round(
                    kw["tfidf_score"] * KW_PIPELINE.watchlist_boost * wl_item.get("priority", 1.0), 4
                )
                kw["watchlist"] = True
                found = True
                break
        if not found:
            # Inject as synthetic keyword with a score derived from priority
            synthetic_score = round(
                top_score * 0.5 * KW_PIPELINE.watchlist_boost * wl_item.get("priority", 1.0), 4
            )
            entity = resolve_entity(wl_word)
            keywords.append({
                "word": wl_word,
                "tfidf_score": synthetic_score,
                "raw_tfidf": 0.0,
                "df": 0,
                "df_pct": 0.0,
                "idf": 0.0,
                "market_relevance": MARKET_LEXICON.get(wl_word, 0.0),
                "entity_match": entity[0] if entity else None,
                "entity_type": entity[1] if entity else None,
                "watchlist": True,
            })

    # Re-sort by score
    keywords.sort(key=lambda k: k["tfidf_score"], reverse=True)
    return keywords


def detect_spikes(keywords: list[dict], baselines: dict[str, float]) -> list[dict]:
    """Flag keywords whose current TF-IDF score spikes above historical baseline.

    Args:
        keywords: ranked keyword list with tfidf_score
        baselines: {keyword: avg_tfidf_score} from keyword_history

    Returns keywords with 'is_emerging' and 'spike_ratio' fields added.
    """
    for kw in keywords:
        word = kw["word"]
        baseline = baselines.get(word)
        # Fix #1.4: for watchlist-injected keywords, compare boosted score
        score_for_spike = kw["tfidf_score"] if kw.get("watchlist") else kw["raw_tfidf"]
        if baseline and baseline > 0:
            ratio = score_for_spike / baseline
            kw["is_emerging"] = ratio >= KW_PIPELINE.spike_threshold
            kw["spike_ratio"] = round(ratio, 2)
        else:
            # No history = new keyword
            kw["is_emerging"] = True
            kw["spike_ratio"] = None
    return keywords


def _phrase_relevance_score(keyword: str, sentence: str) -> float:
    """Score how relevant a sentence is to a keyword (0.0–1.0).

    Components:
    - Word-boundary match (mandatory — returns 0.0 if keyword not present as whole token)
    - Proximity to nearest MARKET_LEXICON term
    - Market relevance of the sentence
    - Keyword centrality (bonus if keyword appears in first half)
    """
    kw_pattern = re.compile(r'\b' + re.escape(keyword) + r'\b', re.IGNORECASE)
    match = kw_pattern.search(sentence)
    if not match:
        return 0.0

    tokens = sentence.lower().split()
    n_tokens = len(tokens)
    if n_tokens == 0:
        return 0.0

    # Find keyword token position(s)
    kw_lower = keyword.lower()
    kw_positions = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,;:!?\"'()[]")
        if clean == kw_lower or kw_lower in clean:
            kw_positions.append(i)
    if not kw_positions:
        # Keyword is a multi-word phrase; find approximate position
        kw_positions = [match.start() * n_tokens // max(len(sentence), 1)]

    # Proximity: min token distance to nearest MARKET_LEXICON term
    market_positions = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,;:!?\"'()[]")
        if clean in MARKET_LEXICON:
            market_positions.append(i)

    if market_positions:
        min_dist = min(
            abs(kp - mp) for kp in kw_positions for mp in market_positions
        )
        # Normalize: 0 distance → 1.0, sentence-length distance → 0.0
        proximity = max(0.0, 1.0 - min_dist / max(n_tokens, 1))
    else:
        proximity = 0.0

    # Market relevance of the sentence
    mkt_rel = compute_market_relevance(sentence)

    # Keyword centrality: bonus if keyword appears in first half
    earliest_pos = min(kw_positions)
    centrality = 0.3 if earliest_pos < n_tokens / 2 else 0.0

    # Combine: base 0.2 (keyword is present) + 0.3 × proximity + 0.3 × mkt_rel + centrality
    score = 0.2 + 0.3 * proximity + 0.3 * mkt_rel + centrality
    return min(1.0, round(score, 4))


def extract_phrases(
    articles: list[dict],
    keywords: list[dict],
    phrases_per_keyword: int | None = None,
    max_per_source: int | None = None,
) -> dict[str, list[dict]]:
    """Retrieve sentences containing each keyword from articles.

    Applies relevance scoring: only phrases above phrase_relevance_threshold
    are included. Phrases are sorted by relevance before capping.

    Source diversity cap: limits phrases per source to prevent single-source domination.
    Returns {keyword: [{"phrase": str, "source": str, "article_id": int,
                        "highlight": {"start": int, "end": int},
                        "relevance_score": float}]}
    """
    phrases_per_keyword = phrases_per_keyword or KW_PIPELINE.max_phrases_per_keyword
    max_per_source = max_per_source or NLP.max_phrases_per_source
    relevance_threshold = KW_PIPELINE.phrase_relevance_threshold

    words = [kw["word"] for kw in keywords]
    # Collect candidates per keyword, then sort by relevance and cap
    candidates: dict[str, list[dict]] = {w: [] for w in words}
    seen: dict[str, set[str]] = {w: set() for w in words}
    source_count: dict[str, dict[str, int]] = {w: {} for w in words}

    # Pre-compile word-boundary patterns for each keyword
    kw_patterns = {
        w: re.compile(r'\b' + re.escape(w) + r'\b', re.IGNORECASE)
        for w in words
    }

    for article in articles:
        source = (article.get("source_name") or article.get("source") or "Unknown").strip()
        article_id = article.get("id", 0)
        article_url = (article.get("url") or "").strip()
        text = (article.get("body") or article.get("text") or "").strip()
        if not text:
            continue

        sentences = extract_sentences(text)
        for sent in sentences:
            norm = sent.strip()[:500]
            if not norm:
                continue

            for word in words:
                # Word-boundary match instead of substring check
                if not kw_patterns[word].search(norm):
                    continue
                if norm in seen[word]:
                    continue
                sc = source_count[word].get(source, 0)
                if sc >= max_per_source:
                    continue

                # Compute relevance score and gate
                rel_score = _phrase_relevance_score(word, norm)
                if rel_score < relevance_threshold:
                    continue

                seen[word].add(norm)
                source_count[word][source] = sc + 1

                # Find highlight span (first occurrence)
                sent_lower = norm.lower()
                word_lower = word.lower()
                idx = sent_lower.find(word_lower)
                highlight = {"start": idx, "end": idx + len(word_lower)} if idx >= 0 else None

                candidates[word].append({
                    "phrase": norm,
                    "source": source,
                    "article_id": article_id,
                    "url": article_url,
                    "highlight": highlight,
                    "relevance_score": rel_score,
                })

    # Sort by relevance score descending, then cap at phrases_per_keyword
    out: dict[str, list[dict]] = {}
    for word in words:
        sorted_phrases = sorted(candidates[word], key=lambda p: p["relevance_score"], reverse=True)
        out[word] = sorted_phrases[:phrases_per_keyword]

    return out


def run_keyword_pipeline(
    articles: list[dict],
    watchlist: list[dict] | None = None,
    baselines: dict[str, float] | None = None,
    max_keywords: int | None = None,
) -> dict[str, Any]:
    """Full keyword discovery pipeline.

    Steps:
    1. TF-IDF keyword extraction (batch across corpus)
    2. N-gram deduplication
    3. Entity cross-referencing
    4. Watchlist injection
    5. Spike detection vs historical baseline
    6. Phrase retrieval per keyword

    Returns {
        "keywords": [...],        # ranked keywords with entity/watchlist/spike metadata
        "phrases": {kw: [...]},   # sentences per keyword
        "corpus_stats": {...},
    }
    """
    # Step 1: TF-IDF
    tfidf_result = run_tfidf(articles, max_features=max_keywords)
    keywords = tfidf_result["keywords"]

    if not keywords:
        return {
            "keywords": [],
            "phrases": {},
            "corpus_stats": tfidf_result["corpus_stats"],
        }

    # Step 2: N-gram dedup
    keywords = dedup_ngrams(keywords)

    # Step 3: Entity cross-reference
    keywords = cross_reference_entities(keywords)

    # Step 4: Watchlist injection
    keywords = inject_watchlist(keywords, watchlist or [])

    # Step 5: Spike detection — skipped here; real baselines applied by
    # run_grounded_keyword_pipeline() after DB lookup (fix #1.2)

    # Step 6 (was step 6): Phrase retrieval
    phrases = extract_phrases(articles, keywords)

    return {
        "keywords": keywords,
        "phrases": phrases,
        "corpus_stats": tfidf_result["corpus_stats"],
    }
