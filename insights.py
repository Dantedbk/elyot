"""
Generate insights from multiple sources using ML (no LLM).
Three-pass pipeline: (1) TF-IDF word relevance, (2) phrase retrieval, (3) VADER sentiment.
Steps can be run individually for debugging; include_steps returns intermediate outputs.
"""

from typing import Any

import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("vader_lexicon", quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def _compound_to_label(compound: float) -> str:
    if compound > 0.05:
        return "positive"
    if compound < -0.05:
        return "negative"
    return "neutral"


# Extra stop words for news: generic high-TF words that rarely add insight
EXTRA_STOP_WORDS = frozenset({
    "said", "according", "news", "year", "years", "just", "state", "video",
    "time", "cbs", "reuters", "ap", "getty", "told", "also", "new", "first",
    "last", "one", "two", "like", "made", "make", "day", "week", "month",
})


def run_step_tfidf(
    articles: list[dict],
    max_features: int = 50,
    extra_stop_words: list[str] | None = None,
    max_df_pct: float | None = 85.0,
) -> dict[str, Any]:
    """
    Step 1: Cross-relevance word extraction via TF-IDF.
    Returns top words with tfidf_score, document frequency (df), and idf for debugging.
    extra_stop_words: additional words to exclude. max_df_pct: exclude words in >N% of docs.
    """
    corpus = []
    for a in articles:
        title = (a.get("title") or "").strip()
        text = (a.get("text") or "").strip()
        corpus.append(f"{title} {text}")
    if not corpus or not any(c.strip() for c in corpus):
        return {
            "top_words": [],
            "corpus_stats": {"n_docs": len(articles), "vocab_size": 0},
        }
    stop = set(ENGLISH_STOP_WORDS) | set(EXTRA_STOP_WORDS)
    if extra_stop_words:
        stop |= {w.lower().strip() for w in extra_stop_words if w}
    n_docs = len(corpus)
    max_df_val = 1.0
    if max_df_pct and 0 < max_df_pct < 100 and n_docs >= 2:
        max_df_val = max_df_pct / 100.0
    vectorizer = TfidfVectorizer(
        max_features=max_features * 2,
        stop_words=list(stop),
        ngram_range=(1, 2),
        min_df=1,
        max_df=max_df_val,
    )
    X = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()
    scores = X.sum(axis=0).A1
    doc_freq = (X > 0).sum(axis=0).A1  # documents containing each term
    idf = vectorizer.idf_
    n_docs = X.shape[0]
    pairs = list(zip(feature_names, scores, doc_freq, idf))
    pairs.sort(key=lambda x: x[1], reverse=True)
    top_words = [
        {
            "word": str(w),
            "tfidf_score": round(float(s), 4),
            "df": int(df),
            "df_pct": round(100 * df / n_docs, 1),
            "idf": round(float(idf_val), 4),
        }
        for w, s, df, idf_val in pairs[:max_features]
        if s > 0
    ]
    return {
        "top_words": top_words,
        "corpus_stats": {
            "n_docs": n_docs,
            "vocab_size": len(feature_names),
        },
    }


def _pass1_tfidf(articles: list[dict], max_features: int = 50) -> list[tuple[str, float]]:
    """Pass 1: Extract top relevant words via TF-IDF (internal, returns simple pairs)."""
    out = run_step_tfidf(articles, max_features=max_features)
    return [(w["word"], w["tfidf_score"]) for w in out["top_words"]]


def run_step_phrases(
    articles: list[dict],
    top_words: list[dict] | list[tuple[str, float]],
    phrases_per_word: int = 30,
    max_phrases_per_source: int = 3,
) -> dict[str, Any]:
    """
    Step 2: Retrieve sentences containing each top word.
    Prioritizes source diversity: caps phrases per source so insights come from different sources.
    top_words: from run_step_tfidf['top_words'] or list of (word, score) tuples.
    """
    if not top_words:
        return {"per_word": {}}
    words = [w["word"] if isinstance(w, dict) else w[0] for w in top_words]
    lower_to_original = {w.lower(): w for w in words}
    out: dict[str, list[dict[str, str]]] = {w: [] for w in words}
    seen: dict[str, set[str]] = {w: set() for w in words}
    source_count: dict[str, dict[str, int]] = {w: {} for w in words}
    for a in articles:
        source = (a.get("source") or "Unknown").strip()
        text = (a.get("text") or "").strip()
        if not text:
            continue
        try:
            sentences = sent_tokenize(text)
        except Exception:
            continue
        for sent in sentences:
            sent_lower = sent.lower()
            norm = sent.strip()[:300]
            if not norm:
                continue
            for lower_w, orig_w in lower_to_original.items():
                if lower_w not in sent_lower:
                    continue
                if norm in seen[orig_w]:
                    continue
                sc = source_count[orig_w].get(source, 0)
                if sc >= max_phrases_per_source:
                    continue
                if len(out[orig_w]) >= phrases_per_word:
                    continue
                seen[orig_w].add(norm)
                source_count[orig_w][source] = sc + 1
                out[orig_w].append({"phrase": norm, "source": source})
    return {"per_word": out}


def run_step_sentiment(
    phrases_per_word: dict[str, list[dict[str, str]]] | dict[str, list[tuple[str, str]]],
) -> dict[str, Any]:
    """
    Step 3: VADER sentiment on each phrase.
    phrases_per_word: from run_step_phrases['per_word'] or dict[word, list[(phrase, source)]].
    """
    analyzer = SentimentIntensityAnalyzer()
    out: dict[str, list[dict[str, Any]]] = {}
    for word, pairs in phrases_per_word.items():
        out[word] = []
        for item in pairs:
            if isinstance(item, dict):
                phrase, source = item.get("phrase", ""), item.get("source", "Unknown")
            else:
                phrase, source = item[0], item[1]
            scores = analyzer.polarity_scores(phrase)
            compound = scores["compound"]
            out[word].append({
                "phrase": phrase,
                "source": source,
                "sentiment": {
                    "compound": round(compound, 3),
                    "label": _compound_to_label(compound),
                },
            })
    return {"per_word": out}


def _pass3_sentiment(
    phrases_per_word: dict[str, list[tuple[str, str]]],
) -> dict[str, list[dict[str, Any]]]:
    """Pass 3 internal: VADER sentiment on each phrase."""
    raw = run_step_sentiment(phrases_per_word)
    return raw["per_word"]


def generate_insights(
    articles: list[dict],
    max_words: int = 50,
    phrases_per_word: int = 30,
    max_phrases_per_source: int = 3,
    extra_stop_words: list[str] | None = None,
    max_df_pct: float | None = 85.0,
    include_steps: bool = False,
) -> dict[str, Any] | None:
    """
    Generate insights from articles via ML: TF-IDF, phrase retrieval, VADER sentiment.
    Returns dict with top_words (word, tfidf_score, phrases), article_count, source_count.
    If include_steps=True, adds steps: { step1_tfidf, step2_phrases, step3_sentiment } for debugging.
    """
    if not articles:
        return None
    step1 = run_step_tfidf(
        articles,
        max_features=max_words,
        extra_stop_words=extra_stop_words,
        max_df_pct=max_df_pct,
    )
    top_words_raw = step1["top_words"]
    if not top_words_raw:
        result = {
            "top_words": [],
            "article_count": len(articles),
            "source_count": len({a.get("source") or "Unknown" for a in articles}),
        }
        if include_steps:
            result["steps"] = {
                "step1_tfidf": step1,
                "step2_phrases": {"per_word": {}},
                "step3_sentiment": {"per_word": {}},
            }
        return result
    top_words_tuples = [(w["word"], w["tfidf_score"]) for w in top_words_raw]
    step2 = run_step_phrases(
        articles,
        top_words_raw,
        phrases_per_word=phrases_per_word,
        max_phrases_per_source=max_phrases_per_source,
    )
    step3 = run_step_sentiment(step2["per_word"])
    phrases_with_sentiment = step3["per_word"]
    top_words_out = []
    for w in top_words_raw:
        top_words_out.append({
            "word": w["word"],
            "tfidf_score": w["tfidf_score"],
            "phrases": phrases_with_sentiment.get(w["word"], []),
        })
    sources = list({a.get("source") or "Unknown" for a in articles})
    result = {
        "top_words": top_words_out,
        "article_count": len(articles),
        "source_count": len(sources),
        "sources_analyzed": sources,
    }
    if include_steps:
        result["steps"] = {
            "step1_tfidf": step1,
            "step2_phrases": step2,
            "step3_sentiment": step3,
        }
    return result
