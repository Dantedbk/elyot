"""
Sentiment scoring engine — financial-aware sentiment analysis.

Uses VADER as a base but augments it with:
1. Financial lexicon adjustments (VADER was trained on social media)
2. Source credibility weighting
3. Market relevance scoring
4. Aspect-based sentiment (per-entity, not just per-article)
5. Signal aggregation across time windows
"""

import math
import logging
import re
import statistics
from collections import defaultdict
from typing import Any

from config import CREDIBILITY_WEIGHTS, SIGNAL, NLP, KW_PIPELINE
import database as db
from nlp_pipeline import (
    extract_entities,
    extract_sentences,
    map_sentences_to_entities,
    compute_market_relevance,
    MARKET_LEXICON,
    ENTITY_ALIASES,
    resolve_entity,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Financial sentiment adjustments for VADER
# VADER was trained on social media; these corrections adapt it for financial text.
# Positive value = more positive sentiment, negative = more negative.
# ---------------------------------------------------------------------------
FINANCIAL_SENTIMENT_ADJUSTMENTS: dict[str, float] = {
    # Strong positive — base forms and inflected forms
    "rally": 2.5, "rallied": 2.5, "rallies": 2.5, "rallying": 2.5,
    "surge": 2.5, "surged": 2.5, "surges": 2.5, "surging": 2.5,
    "soar": 2.5, "soared": 2.5, "soars": 2.5, "soaring": 2.5,
    "boom": 2.0, "boomed": 2.0, "booming": 2.0,
    "skyrocket": 3.0, "skyrocketed": 3.0, "skyrocketing": 3.0,
    "upgrade": 2.0, "upgraded": 2.0, "upgrades": 2.0,
    "outperform": 2.0, "outperformed": 2.0, "outperforms": 2.0, "outperforming": 2.0,
    "beat": 1.5, "beats": 1.5, "beating": 1.5,  # override VADER's violence reading
    "exceeded": 1.5, "exceeds": 1.5, "exceeding": 1.5,
    "bullish": 2.0,
    "breakout": 1.5,
    "recovery": 1.5, "recovered": 1.5, "recovering": 1.5,
    "dividend": 1.0, "buyback": 1.0,
    "profit": 1.0, "profits": 1.0, "profitable": 1.5,
    "gain": 1.0, "gains": 1.0, "gained": 1.0,
    "rose": 1.5, "risen": 1.5, "rising": 1.0,
    "climbed": 1.5, "climbing": 1.0,
    "jumped": 2.0, "jumping": 1.5, "jump": 1.5,
    # Strong negative — base forms and inflected forms
    "crash": -3.0, "crashed": -3.0, "crashes": -3.0, "crashing": -3.0,
    "plunge": -2.5, "plunged": -2.5, "plunges": -2.5, "plunging": -2.5,
    "tumble": -2.5, "tumbled": -2.5, "tumbles": -2.5, "tumbling": -2.5,
    "tank": -2.5, "tanked": -2.5, "tanking": -2.5,
    "collapse": -3.0, "collapsed": -3.0, "collapses": -3.0, "collapsing": -3.0,
    "downgrade": -2.0, "downgraded": -2.0, "downgrades": -2.0,
    "underperform": -2.0, "underperformed": -2.0, "underperforming": -2.0,
    "miss": -1.5, "missed": -1.5, "misses": -1.5, "missing": -1.0,
    "bearish": -2.0,
    "breakdown": -1.5,
    "selloff": -2.0, "sell-off": -2.0,
    "bankruptcy": -3.0, "bankrupt": -3.0,
    "default": -2.5, "defaulted": -2.5,
    "recession": -2.0, "recessionary": -2.0,
    "layoff": -1.5, "layoffs": -1.5,
    "restructuring": -1.0,
    "inflation": -1.0, "inflationary": -1.5,
    "deficit": -1.5, "deficits": -1.5,
    "fell": -1.5, "fallen": -1.5, "falling": -1.0, "fall": -1.0,
    "dropped": -1.5, "dropping": -1.0, "drop": -1.0,
    "slid": -1.5, "sliding": -1.0, "slide": -1.0,
    "sank": -2.0, "sinking": -1.5, "sink": -1.5,
    "plummeted": -2.5, "plummeting": -2.5,
    "wiped": -2.0,
    "panicked": -1.5, "panic": -1.5,  # override VADER's default
    # Moderate signals
    "growth": 1.0, "expansion": 1.0, "innovation": 1.0,
    "decline": -1.0, "declined": -1.0, "declining": -1.0,
    "slowdown": -1.0, "slowing": -0.8,
    "contraction": -1.0,
    "volatile": -0.5, "volatility": -0.5, "uncertainty": -0.5,
    "tariff": -0.8, "tariffs": -0.8,
    "sanction": -1.0, "sanctions": -1.0, "sanctioned": -1.0,
    "regulation": -0.3, "deregulation": 0.5,
    "rate hike": -0.8, "rate cut": 0.8,
    "stimulus": 0.8, "quantitative easing": 0.5,
    "shortage": -0.8, "shortages": -0.8, "surplus": 0.3,
    "record": 1.0,  # "record revenue", "record highs"
    "grew": 1.0, "grow": 0.8, "growing": 0.8, "grown": 0.8,
    "slowed": -1.0, "stalled": -1.0, "stalling": -0.8,
    "weakened": -1.5, "weakening": -1.0, "weak": -1.0,
    "strengthened": 1.5, "strengthening": 1.0, "strong": 1.0,
    "topped": 1.0, "topping": 0.8,
    "cut": -0.8, "cuts": -0.8, "cutting": -0.8,  # job cuts, rate cuts context-dependent
    "losses": -1.5, "loss": -1.0,
    "demand": 0.5,
}


# ---------------------------------------------------------------------------
# Negative-concept nouns — when a positive verb ("surge") modifies these,
# the overall sentiment should be inverted.
# ---------------------------------------------------------------------------
_NEGATIVE_CONCEPTS: frozenset[str] = frozenset({
    "uninstallation", "uninstallations", "backlash", "criticism",
    "complaint", "complaints", "lawsuit", "lawsuits", "fine", "fines",
    "penalty", "penalties", "decline", "loss", "losses", "debt",
    "deficit", "failure", "failures", "scandal", "controversy",
    "ban", "bans", "restriction", "restrictions", "outage", "outages",
    "breach", "breaches", "hack", "hacks", "leak", "leaks",
    "fraud", "bankrupt", "bankruptcy", "recall", "recalls",
    "layoff", "layoffs", "firing", "firings", "cut", "cuts",
    "exodus", "protest", "protests", "boycott", "boycotts",
    "concern", "concerns", "worry", "worries", "fear", "fears",
    "risk", "risks", "threat", "threats", "warning", "warnings",
    "trouble", "troubles", "problem", "problems", "crisis",
    "downturn", "downfall", "collapse", "crash", "selloff",
    "erosion", "deterioration", "contraction", "shrinkage",
})


def _find_subject(token) -> "spacy.tokens.Token | None":
    """Walk the dependency tree to find the subject related to a sentiment token.
    Returns None if the only subject found is the token itself.
    """
    # If this token is an adjective/compound modifying a noun, return the noun
    if token.dep_ in ("amod", "compound", "nmod") and token.head.pos_ == "NOUN":
        return token.head
    # If this token is a verb, find its subject
    if token.pos_ == "VERB" or token.dep_ == "ROOT":
        for child in token.children:
            if child.dep_ in ("nsubj", "nsubjpass") and child.i != token.i:
                return child
    # Walk up to find the governing verb's subject
    head = token.head
    seen = {token.i}
    while head.i not in seen:
        seen.add(head.i)
        if head.pos_ == "VERB":
            for child in head.children:
                if child.dep_ in ("nsubj", "nsubjpass") and child.i != token.i:
                    return child
            break
        if head.dep_ == "ROOT":
            break
        head = head.head
    return None


def _is_negative_concept(text: str) -> bool:
    """Check if a noun/noun-phrase inherently carries negative meaning."""
    return text.lower().strip(".,;:!?\"'()[]") in _NEGATIVE_CONCEPTS


def _score_sentence_lexicon_only(sentence: str) -> dict:
    """Fallback scorer using simple lexicon lookup (no dependency parsing).
    Used when spaCy is not available.
    """
    tokens = sentence.lower().split()
    scores = []
    for tok in tokens:
        clean = tok.strip(".,;:!?\"'()[]")
        val = FINANCIAL_SENTIMENT_ADJUSTMENTS.get(clean)
        if val is not None:
            scores.append(val)
    if not scores:
        compound = 0.0
    else:
        raw = sum(scores)
        compound = raw / math.sqrt(raw * raw + 15)
    relevance = compute_market_relevance(sentence)
    label = "positive" if compound >= 0.1 else ("negative" if compound <= -0.1 else "neutral")
    return {
        "compound": round(compound, 4),
        "label": label,
        "market_relevance": round(relevance, 4),
    }


def score_sentence(sentence: str) -> dict:
    """Score a sentence using spaCy dependency-aware financial sentiment.

    Unlike bag-of-words (VADER), this engine:
    - Parses dependency structure to know *what* is surging/crashing
    - Detects negation via dependency relations (not just "not" before a word)
    - Inverts sentiment when positive verbs modify negative concepts
      (e.g. "uninstallations surge" → negative, not positive)

    Returns {
        "compound": float (-1.0 to 1.0),
        "label": "positive" | "negative" | "neutral" | "mixed",
        "market_relevance": float (0.0 to 1.0)
    }
    """
    nlp = _get_spacy_model()
    if nlp is None:
        return _score_sentence_lexicon_only(sentence)

    doc = nlp(sentence)
    token_scores: list[float] = []

    for token in doc:
        lemma = token.lemma_.lower()
        text_lower = token.text.lower()

        base_score = FINANCIAL_SENTIMENT_ADJUSTMENTS.get(text_lower)
        if base_score is None:
            base_score = FINANCIAL_SENTIMENT_ADJUSTMENTS.get(lemma)
        if base_score is None:
            continue

        # --- Negation detection via dependency tree ---
        # Check direct children for negation
        negated = any(
            child.dep_ == "neg"
            or child.text.lower() in ("not", "no", "never", "neither", "nor")
            for child in token.children
        )
        # Also check if the governing verb is negated (e.g. "did not report growth")
        if not negated and token.dep_ in ("dobj", "pobj", "attr"):
            negated = any(
                child.dep_ == "neg"
                or child.text.lower() in ("not", "no", "never", "neither", "nor")
                for child in token.head.children
            )
        if negated:
            base_score *= -0.8

        # --- Subject/concept inversion ---
        # If a positive-sentiment verb modifies a negative concept noun,
        # the overall sentiment is inverted.
        # e.g. "uninstallations surge" → surge (+2.5) × -1 because subject is negative
        subject = _find_subject(token)
        if subject is not None:
            # Check the subject token itself and its compound modifiers
            subj_tokens = [subject] + [
                c for c in subject.children if c.dep_ == "compound"
            ]
            if any(_is_negative_concept(t.text) for t in subj_tokens):
                base_score *= -1.0
        elif token.dep_ in ("nsubj", "nsubjpass") and token.pos_ == "NOUN":
            # Token IS itself the subject (e.g. "surge" as nsubj)
            # Check compound modifiers of the token itself
            compound_mods = [c for c in token.children if c.dep_ == "compound"]
            if any(_is_negative_concept(c.text) for c in compound_mods):
                base_score *= -1.0

        token_scores.append(base_score)

    # Compound scoring: VADER-style normalization
    if not token_scores:
        compound = 0.0
    else:
        raw = sum(token_scores)
        compound = raw / math.sqrt(raw * raw + 15)

    relevance = compute_market_relevance(sentence)

    if compound >= 0.1:
        label = "positive"
    elif compound <= -0.1:
        label = "negative"
    else:
        label = "neutral"

    return {
        "compound": round(compound, 4),
        "label": label,
        "market_relevance": round(relevance, 4),
    }


def analyze_article_sentiment(
    article: dict,
    entities: list[dict] | None = None,
) -> dict:
    """Full sentiment analysis of an article with entity-level breakdown.

    Args:
        article: dict with "body"/"text", "title", "source_name", "credibility"
        entities: pre-extracted entities (or will extract them)

    Returns {
        "overall": {"compound", "label", "market_relevance"},
        "entity_sentiments": [{"entity", "type", "avg_score", "sentences": [...]}],
        "top_sentences": [{"sentence", "compound", "label", "market_relevance", "entities"}],
        "sentence_count": int,
        "market_relevant_count": int,
    }
    """
    text = article.get("body") or article.get("text") or ""
    title = article.get("title") or ""
    full_text = f"{title}. {text}" if title else text

    if not entities:
        entities = extract_entities(full_text)

    sentences = extract_sentences(text)
    if not sentences:
        return {
            "overall": {"compound": 0.0, "label": "neutral", "market_relevance": 0.0},
            "entity_sentiments": [],
            "top_sentences": [],
            "sentence_count": 0,
            "market_relevant_count": 0,
        }

    # Score each sentence
    scored_sentences = []
    entity_scores: dict[str, list[dict]] = defaultdict(list)

    mapped = map_sentences_to_entities(sentences, entities)

    for item in mapped:
        sent = item["sentence"]
        matched_entities = item["entities"]
        relevance = item["market_relevance"]

        sentiment = score_sentence(sent)

        scored = {
            "sentence": sent,
            "compound": sentiment["compound"],
            "label": sentiment["label"],
            "market_relevance": relevance,
            "entities": [e["name"] for e in matched_entities],
        }
        scored_sentences.append(scored)

        # Track per-entity sentiment
        for ent in matched_entities:
            entity_scores[ent["name"]].append({
                "sentence": sent,
                "compound": sentiment["compound"],
                "label": sentiment["label"],
                "type": ent["type"],
            })

    # Overall sentiment: weighted by market relevance
    compounds = [s["compound"] for s in scored_sentences]
    relevances = [s["market_relevance"] for s in scored_sentences]

    weighted_sum = sum(c * max(r, 0.1) for c, r in zip(compounds, relevances))
    weight_total = sum(max(r, 0.1) for r in relevances)
    overall_compound = weighted_sum / weight_total if weight_total > 0 else 0.0
    overall_relevance = sum(relevances) / len(relevances) if relevances else 0.0

    if overall_compound >= 0.1:
        overall_label = "positive"
    elif overall_compound <= -0.1:
        overall_label = "negative"
    else:
        overall_label = "neutral"

    # Entity-level aggregation
    entity_sentiments = []
    for ent_name, scores_list in entity_scores.items():
        ent_compounds = [s["compound"] for s in scores_list]
        avg_score = statistics.mean(ent_compounds) if ent_compounds else 0.0
        entity_sentiments.append({
            "entity": ent_name,
            "type": scores_list[0]["type"] if scores_list else "unknown",
            "avg_score": round(avg_score, 4),
            "sentence_count": len(scores_list),
            "sentences": scores_list[:5],  # Top 5 sentences per entity
        })
    entity_sentiments.sort(key=lambda e: abs(e["avg_score"]), reverse=True)

    # Top sentences: most extreme + most market-relevant
    top_sentences = sorted(
        scored_sentences,
        key=lambda s: abs(s["compound"]) * max(s["market_relevance"], 0.1),
        reverse=True,
    )[:20]

    market_relevant_count = sum(1 for s in scored_sentences if s["market_relevance"] > 0.3)

    return {
        "overall": {
            "compound": round(overall_compound, 4),
            "label": overall_label,
            "market_relevance": round(overall_relevance, 4),
        },
        "entity_sentiments": entity_sentiments,
        "top_sentences": top_sentences,
        "sentence_count": len(sentences),
        "market_relevant_count": market_relevant_count,
    }


# ---------------------------------------------------------------------------
# Signal aggregation — compute market signals over time windows
# ---------------------------------------------------------------------------

def compute_signals(
    articles: list[dict],
    windows: list[int] | None = None,
) -> list[dict]:
    """Compute aggregated market signals from a set of articles.

    Groups sentiment by entity and keyword across time windows.

    Args:
        articles: processed articles with body/text, title, source_name, credibility
        windows: time windows in hours [1, 6, 24, 72]

    Returns list of signal dicts ready for DB insertion.
    """
    windows = windows or SIGNAL.windows_hours

    # Analyze all articles
    all_entity_scores: dict[str, list[dict]] = defaultdict(list)
    all_keyword_scores: dict[str, list[dict]] = defaultdict(list)

    for article in articles:
        credibility = article.get("credibility", "medium")
        cred_weight = CREDIBILITY_WEIGHTS.get(credibility, 0.5)
        source_name = article.get("source_name", "Unknown")

        result = analyze_article_sentiment(article)

        # Collect entity-level scores
        for ent in result["entity_sentiments"]:
            all_entity_scores[ent["entity"]].append({
                "compound": ent["avg_score"],
                "weight": cred_weight,
                "source": source_name,
                "type": ent["type"],
            })

        # Collect keyword-level from top sentences
        for sent in result["top_sentences"]:
            for word in sent["sentence"].lower().split():
                clean = word.strip(".,;:!?\"'()[]")
                if clean in MARKET_LEXICON:
                    all_keyword_scores[clean].append({
                        "compound": sent["compound"],
                        "weight": cred_weight,
                        "source": source_name,
                    })

    signals = []
    for window in windows:
        # Entity signals
        for entity_name, scores_list in all_entity_scores.items():
            if len(scores_list) < SIGNAL.min_articles_for_signal:
                continue

            compounds = [s["compound"] for s in scores_list]
            weights = [s["weight"] for s in scores_list]
            sources = set(s["source"] for s in scores_list)

            avg_score = statistics.mean(compounds)
            weighted_score = (
                sum(c * w for c, w in zip(compounds, weights))
                / sum(weights)
                if sum(weights) > 0 else 0.0
            )
            std = statistics.stdev(compounds) if len(compounds) > 1 else 0.0

            # Determine trend
            if abs(weighted_score) < SIGNAL.trend_threshold:
                trend = "stable"
            elif weighted_score > 0:
                trend = "rising"
            else:
                trend = "falling"

            top_phrases = [
                {"sentence": s.get("sentence", ""), "compound": s["compound"]}
                for s in sorted(scores_list, key=lambda x: abs(x["compound"]), reverse=True)[:5]
            ]

            # Find entity_id from DB
            etype = scores_list[0].get("type", "unknown")
            entity_id = db.upsert_entity(entity_name, etype, entity_name)

            sig_id = db.insert_signal(
                entity_id=entity_id,
                keyword=None,
                window_hours=window,
                article_count=len(scores_list),
                source_count=len(sources),
                avg_score=round(avg_score, 4),
                weighted_score=round(weighted_score, 4),
                score_std=round(std, 4),
                trend=trend,
                top_phrases=top_phrases,
            )
            signals.append({
                "id": sig_id,
                "entity": entity_name,
                "type": etype,
                "window_hours": window,
                "article_count": len(scores_list),
                "source_count": len(sources),
                "avg_score": round(avg_score, 4),
                "weighted_score": round(weighted_score, 4),
                "trend": trend,
            })

        # Keyword signals (for market terms without a specific entity)
        for keyword, scores_list in all_keyword_scores.items():
            if len(scores_list) < SIGNAL.min_articles_for_signal:
                continue

            compounds = [s["compound"] for s in scores_list]
            weights = [s["weight"] for s in scores_list]
            sources = set(s["source"] for s in scores_list)

            avg_score = statistics.mean(compounds)
            weighted_score = (
                sum(c * w for c, w in zip(compounds, weights))
                / sum(weights)
                if sum(weights) > 0 else 0.0
            )
            std = statistics.stdev(compounds) if len(compounds) > 1 else 0.0

            if abs(weighted_score) < SIGNAL.trend_threshold:
                trend = "stable"
            elif weighted_score > 0:
                trend = "rising"
            else:
                trend = "falling"

            db.insert_signal(
                entity_id=None,
                keyword=keyword,
                window_hours=window,
                article_count=len(scores_list),
                source_count=len(sources),
                avg_score=round(avg_score, 4),
                weighted_score=round(weighted_score, 4),
                score_std=round(std, 4),
                trend=trend,
            )

    return signals


# ---------------------------------------------------------------------------
# Keyword pipeline: phrase scoring + grounding
# ---------------------------------------------------------------------------

def score_keyword_phrases(
    phrases_by_keyword: dict[str, list[dict]],
    articles: list[dict],
) -> dict[str, list[dict]]:
    """Score each keyword's phrases with financial-aware VADER.

    When KW_PIPELINE.use_spacy_context is enabled, extracts the clause
    containing the keyword via spaCy dependency parsing and scores only
    that clause — mitigating VADER's bag-of-words context blindness.

    Args:
        phrases_by_keyword: output from extract_phrases — {keyword: [{phrase, source, article_id, highlight}]}
        articles: article list (used to look up credibility per article_id)

    Returns {keyword: [{phrase, source, article_id, highlight,
                        sentiment_score, sentiment_label, market_relevance,
                        keyword_alignment, sentiment_direction}]}
    """
    # Build article_id → credibility lookup
    cred_map = {}
    for a in articles:
        aid = a.get("id", 0)
        cred = a.get("credibility", "medium")
        cred_map[aid] = CREDIBILITY_WEIGHTS.get(cred, 0.7)

    # Load spaCy for clause extraction (always attempted; graceful fallback)
    nlp_spacy = _get_spacy_model()

    scored: dict[str, list[dict]] = {}
    for keyword, phrase_list in phrases_by_keyword.items():
        scored[keyword] = []
        for p in phrase_list:
            phrase_text = p["phrase"]
            sentiment_direction = "direct"

            # spaCy clause extraction path
            if nlp_spacy is not None:
                clause, direction = _extract_keyword_clause(
                    nlp_spacy, keyword, phrase_text
                )
                sentiment = score_sentence(clause)
                sentiment_direction = direction
            else:
                sentiment = score_sentence(phrase_text)

            # Keyword alignment: weight sentiment by proximity to keyword
            alignment = _keyword_alignment(
                keyword, phrase_text, sentiment["compound"]
            )

            scored[keyword].append({
                **p,
                "sentiment_score": sentiment["compound"],
                "sentiment_label": sentiment["label"],
                "market_relevance": sentiment["market_relevance"],
                "credibility_weight": cred_map.get(p.get("article_id", 0), 0.7),
                "keyword_alignment": alignment,
                "sentiment_direction": sentiment_direction,
            })
    return scored


# ---------------------------------------------------------------------------
# spaCy clause extraction (opt-in, gated by KW_PIPELINE.use_spacy_context)
# ---------------------------------------------------------------------------

_spacy_nlp = None


def _get_spacy_model():
    """Lazy-load spaCy model. Returns None if spaCy is unavailable."""
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    try:
        import spacy
        _spacy_nlp = spacy.load(KW_PIPELINE.spacy_model)
        return _spacy_nlp
    except (ImportError, OSError) as e:
        log.warning("spaCy not available (use_spacy_context=True but %s). Falling back to full-sentence scoring.", e)
        return None


def _extract_keyword_clause(nlp, keyword: str, phrase: str) -> tuple[str, str]:
    """Extract the clause containing the keyword using spaCy dependency parsing.

    Returns (clause_text, sentiment_direction) where:
    - clause_text: the subtree of the keyword's head verb
    - sentiment_direction: "direct" if keyword is subject (nsubj),
      "inverse" if keyword is object (dobj/pobj), "direct" otherwise
    """
    doc = nlp(phrase)
    kw_lower = keyword.lower()

    # Find the keyword token(s) in the parsed doc
    kw_tokens = []
    for tok in doc:
        if tok.text.lower() == kw_lower or kw_lower in tok.text.lower():
            kw_tokens.append(tok)

    if not kw_tokens:
        return phrase, "direct"

    # Use the first keyword token
    kw_tok = kw_tokens[0]

    # Walk up to the head verb
    head = kw_tok
    while head.dep_ != "ROOT" and head.head != head:
        if head.head.pos_ == "VERB":
            head = head.head
            break
        head = head.head

    # Extract the subtree of the head as the clause
    if head.pos_ == "VERB" or head.dep_ == "ROOT":
        clause_tokens = sorted(head.subtree, key=lambda t: t.i)
        clause_text = " ".join(t.text for t in clause_tokens)
    else:
        clause_text = phrase

    # Determine sentiment direction from dependency role
    if kw_tok.dep_ in ("nsubj", "nsubjpass"):
        direction = "direct"
    elif kw_tok.dep_ in ("dobj", "pobj", "iobj"):
        direction = "inverse"
    else:
        direction = "direct"

    return clause_text, direction


def _keyword_alignment(
    keyword: str,
    phrase: str,
    sentiment_compound: float,
    window: int = 5,
) -> float:
    """Measure how strongly sentiment-bearing words align with the keyword.

    Returns a multiplier (0.5–1.5): >1.0 when sentiment words are near the
    keyword, <1.0 when they are distant.  Used to weight phrase sentiment
    during grounding.
    """
    tokens = phrase.lower().split()
    n = len(tokens)
    if n == 0:
        return 1.0

    kw_lower = keyword.lower()
    kw_positions: list[int] = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,;:!?\"'()[]")
        if clean == kw_lower or kw_lower in clean:
            kw_positions.append(i)
    if not kw_positions:
        return 1.0

    # Find sentiment-bearing tokens (those in FINANCIAL_SENTIMENT_ADJUSTMENTS)
    sent_positions: list[int] = []
    for i, tok in enumerate(tokens):
        clean = tok.strip(".,;:!?\"'()[]")
        if clean in FINANCIAL_SENTIMENT_ADJUSTMENTS:
            sent_positions.append(i)
    if not sent_positions:
        return 1.0

    # Min distance between any keyword token and any sentiment token
    min_dist = min(
        abs(kp - sp) for kp in kw_positions for sp in sent_positions
    )

    if min_dist <= window:
        # Within window: boost proportional to closeness
        return 1.0 + 0.5 * (1.0 - min_dist / window)
    else:
        # Beyond window: mild penalty
        return max(0.5, 1.0 - 0.5 * (min_dist - window) / max(n, 1))


def ground_keyword_signals(
    keywords: list[dict],
    scored_phrases: dict[str, list[dict]],
) -> list[dict]:
    """Apply three grounding layers to keyword signals.

    Layer 1 — Entity Anchoring:
        Keywords tied to a known entity get higher confidence.
        Orphan keywords (no entity anchor) get confidence penalty.

    Layer 2 — Cross-Source Agreement:
        Signal only counts if min N distinct sources agree on sentiment direction.
        Confidence = agreeing_sources / total_sources.

    Layer 3 — Source Credibility Weighting:
        Weighted sentiment score using CREDIBILITY_WEIGHTS.

    Returns list of grounded keyword signals:
    [{
        "keyword": str,
        "grounded_score": float,
        "raw_avg_score": float,
        "confidence": float (0-1),
        "source_count": int,
        "phrase_count": int,
        "entity_anchors": [str],
        "is_emerging": bool,
        "spike_ratio": float | None,
        "sentiment_label": str,
        "top_phrases": [dict],
        "grounding": {
            "entity_anchored": bool,
            "cross_source_agreement": float,
            "credibility_weighted": bool,
        }
    }]
    """
    min_sources = KW_PIPELINE.min_sources_for_signal
    signals = []

    for kw in keywords:
        word = kw["word"]
        phrases = scored_phrases.get(word, [])

        if not phrases:
            continue

        # --- Layer 1: Entity Anchoring ---
        entity_anchors: list[str] = []
        entity_anchor_relevance: dict[str, float] = {}  # anchor → max relevance
        if kw.get("entity_match"):
            entity_anchors.append(kw["entity_match"])
            entity_anchor_relevance[kw["entity_match"]] = 1.0
        # Fix #1.3: scan phrase text for entity mentions, not the keyword
        # Co-occurrence gate: only anchor if keyword is also in this phrase
        kw_pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
        for p in phrases:
            if not kw_pattern.search(p["phrase"]):
                continue  # safety: skip phrases without the keyword
            phrase_rel = p.get("relevance_score", 0.5)
            for token in p["phrase"].lower().split():
                token_clean = token.strip(".,;:!?\"'()[]")
                match = resolve_entity(token_clean)
                if match and match[0] not in entity_anchors:
                    entity_anchors.append(match[0])
                    entity_anchor_relevance[match[0]] = phrase_rel
                elif match and match[0] in entity_anchor_relevance:
                    entity_anchor_relevance[match[0]] = max(
                        entity_anchor_relevance[match[0]], phrase_rel
                    )
        entity_anchored = len(entity_anchors) > 0

        # --- Layer 2: Cross-Source Agreement ---
        sources = set(p["source"] for p in phrases)
        source_count = len(sources)

        # Count sources by sentiment direction
        positive_sources = set()
        negative_sources = set()
        for p in phrases:
            if p["sentiment_score"] > 0.05:
                positive_sources.add(p["source"])
            elif p["sentiment_score"] < -0.05:
                negative_sources.add(p["source"])

        # Agreement = max directional sources / total sources
        max_directional = max(len(positive_sources), len(negative_sources))
        cross_source_agreement = max_directional / source_count if source_count > 0 else 0.0

        # Fix #2.1: floor for neutral keywords with sufficient sources
        if cross_source_agreement == 0.0 and source_count >= min_sources:
            cross_source_agreement = KW_PIPELINE.neutral_agreement_floor

        # Skip if not enough sources agree
        if source_count < min_sources:
            # Still include but with low confidence
            pass

        # --- Layer 3: Credibility-Weighted Sentiment ---
        # Weight by credibility × keyword alignment
        weighted_sum = sum(
            p["sentiment_score"] * p["credibility_weight"] * p.get("keyword_alignment", 1.0)
            for p in phrases
        )
        weight_total = sum(
            p["credibility_weight"] * p.get("keyword_alignment", 1.0)
            for p in phrases
        )
        grounded_score = weighted_sum / weight_total if weight_total > 0 else 0.0

        raw_avg = statistics.mean([p["sentiment_score"] for p in phrases])

        # Confidence = entity_factor × source_agreement × source_sufficiency
        # Keyword self-relevance: market terms get a floor even without entity anchoring
        entity_factor = 1.0 if entity_anchored else max(0.6, kw.get("market_relevance", 0.0))
        source_sufficiency = min(1.0, source_count / min_sources)
        confidence = entity_factor * cross_source_agreement * source_sufficiency
        confidence = round(min(1.0, confidence), 4)

        # Label
        if grounded_score >= 0.1:
            label = "positive"
        elif grounded_score <= -0.1:
            label = "negative"
        else:
            label = "neutral"

        # Top phrases sorted by impact
        top_phrases = sorted(
            phrases,
            key=lambda p: abs(p["sentiment_score"]) * max(p["market_relevance"], 0.1),
            reverse=True,
        )[:KW_PIPELINE.max_phrases_per_keyword]

        signals.append({
            "keyword": word,
            "grounded_score": round(grounded_score, 4),
            "raw_avg_score": round(raw_avg, 4),
            "confidence": confidence,
            "source_count": source_count,
            "phrase_count": len(phrases),
            "entity_anchors": entity_anchors,
            "entity_anchor_relevance": entity_anchor_relevance,
            "is_emerging": kw.get("is_emerging", False),
            "spike_ratio": kw.get("spike_ratio"),
            "sentiment_label": label,
            "market_relevance": kw.get("market_relevance", 0.0),
            "tfidf_score": kw.get("tfidf_score", 0.0),
            "watchlist": kw.get("watchlist", False),
            "top_phrases": [
                {
                    "phrase": p["phrase"],
                    "source": p["source"],
                    "url": p.get("url", ""),
                    "sentiment_score": p["sentiment_score"],
                    "sentiment_label": p["sentiment_label"],
                }
                for p in top_phrases
            ],
            "grounding": {
                "entity_anchored": entity_anchored,
                "cross_source_agreement": round(cross_source_agreement, 4),
                "credibility_weighted": True,
            },
        })

    # Sort by confidence × |grounded_score|
    signals.sort(key=lambda s: s["confidence"] * abs(s["grounded_score"]), reverse=True)
    return signals


def run_grounded_keyword_pipeline(
    articles: list[dict],
    watchlist: list[dict] | None = None,
    window_hours: int = 24,
) -> dict:
    """End-to-end keyword pipeline: discovery → scoring → grounding → storage.

    Orchestrates:
    1. run_keyword_pipeline (TF-IDF, dedup, entity xref, watchlist, spikes, phrases)
    2. score_keyword_phrases (financial VADER per phrase)
    3. ground_keyword_signals (entity anchoring, cross-source, credibility)
    4. Store keyword history + market signals

    Returns {
        "grounded_signals": [...],
        "keywords": [...],
        "corpus_stats": {...},
        "stored_signals_count": int,
    }
    """
    from nlp_pipeline import run_keyword_pipeline

    # Fetch watchlist and baselines from DB
    if watchlist is None:
        watchlist = db.get_watchlist()

    # Run discovery pipeline
    kw_result = run_keyword_pipeline(articles, watchlist=watchlist)
    keywords = kw_result["keywords"]
    phrases = kw_result["phrases"]

    if not keywords:
        return {
            "grounded_signals": [],
            "keywords": [],
            "corpus_stats": kw_result["corpus_stats"],
            "stored_signals_count": 0,
        }

    # Fetch baselines now and apply spike detection
    kw_words = [kw["word"] for kw in keywords]
    baselines = db.get_keyword_baselines_batch(
        kw_words, window_hours, KW_PIPELINE.baseline_lookback
    )
    from nlp_pipeline import detect_spikes
    keywords = detect_spikes(keywords, baselines)

    # Score phrases with sentiment
    scored_phrases = score_keyword_phrases(phrases, articles)

    # Ground the signals
    grounded = ground_keyword_signals(keywords, scored_phrases)

    # Store keyword history for future baseline
    # Fix #1.4: use boosted tfidf_score for watchlist keywords so their
    # baseline is non-zero and spike detection works correctly
    history_rows = [
        {
            "keyword": kw["word"],
            "window_hours": window_hours,
            "tfidf_score": kw["tfidf_score"] if kw.get("watchlist") else kw.get("raw_tfidf", kw["tfidf_score"]),
            "article_count": len(articles),
        }
        for kw in keywords
    ]
    db.insert_keyword_history_batch(history_rows)

    # Store grounded signals into market_signals table
    stored_count = 0
    for sig in grounded:
        # Find entity_id if entity-anchored
        entity_id = None
        if sig["entity_anchors"]:
            anchor = sig["entity_anchors"][0]
            entity_match = resolve_entity(anchor)
            if entity_match:
                entity_id = db.upsert_entity(entity_match[0], entity_match[1], entity_match[0])
            else:
                entity_id = db.upsert_entity(anchor, "unknown", anchor)

        db.insert_signal(
            entity_id=entity_id,
            keyword=sig["keyword"],
            window_hours=window_hours,
            article_count=sig["phrase_count"],
            source_count=sig["source_count"],
            avg_score=sig["raw_avg_score"],
            weighted_score=sig["grounded_score"],
            score_std=0.0,
            trend="new" if sig["is_emerging"] else (
                "rising" if sig["grounded_score"] > SIGNAL.trend_threshold
                else "falling" if sig["grounded_score"] < -SIGNAL.trend_threshold
                else "stable"
            ),
            top_phrases=sig["top_phrases"],
        )
        stored_count += 1

    return {
        "grounded_signals": grounded,
        "keywords": keywords,
        "corpus_stats": kw_result["corpus_stats"],
        "stored_signals_count": stored_count,
    }


def generate_insights(
    articles: list[dict],
    max_words: int | None = None,
    extra_stop_words: list[str] | None = None,
    max_df_pct: float | None = None,
    include_steps: bool = False,
) -> dict | None:
    """Generate market insights from articles.

    Combines TF-IDF keyword extraction with entity-aware, financial-tuned sentiment.

    Returns {
        "keywords": [...],   # TF-IDF with market relevance boost
        "entities": [...],    # Extracted entities with sentiment
        "signals": [...],     # Aggregated market signals
        "top_sentences": [...],
        "article_count": int,
        "source_count": int,
        "sources_analyzed": [str],
        "steps": {...}        # Debug output if include_steps=True
    }
    """
    if not articles:
        return None

    from nlp_pipeline import run_tfidf, analyze_article

    # Step 1: TF-IDF keywords with market relevance boosting
    tfidf_result = run_tfidf(
        articles,
        max_features=max_words,
        extra_stop_words=extra_stop_words,
        max_df_pct=max_df_pct,
    )

    # Step 2: Entity extraction + sentence mapping across all articles
    all_entities: dict[str, dict] = {}
    all_sentence_data: list[dict] = []

    for article in articles:
        analysis = analyze_article(article)
        for ent in analysis["entities"]:
            key = f"{ent['canonical']}::{ent['type']}"
            if key not in all_entities:
                all_entities[key] = ent
            else:
                all_entities[key]["count"] += ent["count"]
        all_sentence_data.extend(analysis["sentence_map"])

    # Step 3: Sentiment scoring with financial awareness
    entity_sentiments = {}
    for item in all_sentence_data:
        sentiment = score_sentence(item["sentence"])
        for ent in item["entities"]:
            key = ent["name"]
            if key not in entity_sentiments:
                entity_sentiments[key] = {
                    "entity": key,
                    "type": ent["type"],
                    "scores": [],
                    "phrases": [],
                }
            entity_sentiments[key]["scores"].append(sentiment["compound"])
            if len(entity_sentiments[key]["phrases"]) < NLP.phrases_per_keyword:
                entity_sentiments[key]["phrases"].append({
                    "phrase": item["sentence"],
                    "compound": sentiment["compound"],
                    "label": sentiment["label"],
                    "market_relevance": item["market_relevance"],
                })

    # Aggregate entity sentiments
    entities_out = []
    for key, data in entity_sentiments.items():
        avg = statistics.mean(data["scores"]) if data["scores"] else 0.0
        entities_out.append({
            "entity": data["entity"],
            "type": data["type"],
            "avg_sentiment": round(avg, 4),
            "mention_count": len(data["scores"]),
            "label": "positive" if avg > 0.1 else ("negative" if avg < -0.1 else "neutral"),
            "phrases": sorted(
                data["phrases"],
                key=lambda p: abs(p["compound"]) * max(p["market_relevance"], 0.1),
                reverse=True,
            ),
        })
    entities_out.sort(key=lambda e: e["mention_count"], reverse=True)

    # Step 4: Top sentences (most impactful)
    scored_sentences = []
    for item in all_sentence_data:
        sentiment = score_sentence(item["sentence"])
        scored_sentences.append({
            "sentence": item["sentence"],
            "compound": sentiment["compound"],
            "label": sentiment["label"],
            "market_relevance": item["market_relevance"],
            "entities": [e["name"] for e in item["entities"]],
        })
    top_sentences = sorted(
        scored_sentences,
        key=lambda s: abs(s["compound"]) * max(s["market_relevance"], 0.1),
        reverse=True,
    )[:30]

    sources = list({a.get("source_name") or a.get("source") or "Unknown" for a in articles})

    result = {
        "keywords": tfidf_result["keywords"],
        "entities": entities_out,
        "top_sentences": top_sentences,
        "corpus_stats": tfidf_result["corpus_stats"],
        "article_count": len(articles),
        "source_count": len(sources),
        "sources_analyzed": sources,
    }

    if include_steps:
        result["steps"] = {
            "tfidf": tfidf_result,
            "entity_count": len(all_entities),
            "sentence_count": len(all_sentence_data),
            "market_relevant_sentences": sum(
                1 for s in all_sentence_data if s["market_relevance"] > 0.3
            ),
        }

    return result
