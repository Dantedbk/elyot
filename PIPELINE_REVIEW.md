# Keyword Pipeline — Critical Logical Review

> Reviewed: `nlp_pipeline.py`, `sentiment.py`, `config.py`, `database.py`, `worker.py`, `api.py`

---

## 1. Bugs (Definite Logic Errors)

### 1.1 N-gram dedup uses substring matching instead of word-boundary matching

**File:** `nlp_pipeline.py` → `dedup_ngrams()`

```python
subsumed = any(word in mw for mw in multi_words)
```

`word in mw` is a **substring check**, not a word-boundary check. This means:

- `"at"` would be dropped if `"natural gas"` is a keyword (because `"at"` is a substring of `"natural"`)
- `"rate"` is dropped if `"interest rate"` exists — but "growth rate", "exchange rate", and "unemployment rate" are completely different concepts
- `"oil"` would be dropped if `"oil sector"` exists, losing standalone "oil" mentions

**Fix:** Use `word in mw.split()` (word-level check) instead of `word in mw` (substring check).

---

### 1.2 Double spike detection — first pass is always wasted

**File:** `nlp_pipeline.py` → `run_keyword_pipeline()` and `sentiment.py` → `run_grounded_keyword_pipeline()`

`run_keyword_pipeline()` calls `detect_spikes(keywords, baselines or {})` at step 5. When called from `run_grounded_keyword_pipeline()`, `baselines` is always `None` → `{}`, which means **every keyword is marked `is_emerging=True`** on the first pass.

Then `run_grounded_keyword_pipeline()` fetches real baselines from DB and calls `detect_spikes()` **again**, overwriting the first results.

The first spike detection pass is wasted work. Worse, `run_keyword_pipeline()` is a public function — if anyone calls it directly without running the second pass, they'll get incorrect `is_emerging=True` for everything.

**Fix:** Remove `detect_spikes()` from `run_keyword_pipeline()` and make it the caller's responsibility, or pass real baselines into `run_keyword_pipeline()` from the start.

---

### 1.3 Entity anchoring loop checks the keyword, not phrase content

**File:** `sentiment.py` → `ground_keyword_signals()`

```python
# Also check if phrases mention entities
for p in phrases:
    match = resolve_entity(word)   # ← 'word' is the KEYWORD, not the phrase
    if match and match[0] not in entity_anchors:
        entity_anchors.append(match[0])
        break
```

This rechecks the same keyword string for every phrase in the list. If `kw.get("entity_match")` already found a match, this loop adds the exact same entity (it's checking the same string). If `entity_match` was `None`, this loop will also return `None` — it can never find anything new.

**Intent:** Check if the *phrase content* mentions entities. **Reality:** Redundantly re-resolves the keyword.

**Fix:** Either remove the loop (it's dead logic) or iterate over phrase text:
```python
for p in phrases:
    for token in p["phrase"].lower().split():
        match = resolve_entity(token)
        if match and match[0] not in entity_anchors:
            entity_anchors.append(match[0])
```

---

### 1.4 Watchlist-injected keywords have permanent spike anomaly

**File:** `nlp_pipeline.py` → `inject_watchlist()` + `detect_spikes()`

Watchlist keywords injected as synthetic entries have `raw_tfidf: 0.0`. Historical records also store `raw_tfidf: 0.0` (see `run_grounded_keyword_pipeline()`).

Result chain:
1. First run: no history → `is_emerging=True` (correct)
2. Second run: baseline = `AVG(0.0)` = `0.0`. Since `baseline > 0` is `False`, falls back to `else` → `is_emerging=True, spike_ratio=None`
3. Every subsequent run: same — **permanently "emerging"**

A watchlist keyword that never organically appears in TF-IDF will be marked as emerging forever, which defeats the purpose of spike detection for watchlist terms.

**Fix:** Store the *boosted* `tfidf_score` in history for watchlist keywords, or skip spike detection for synthetic watchlist entries entirely.

---

## 2. Edge Cases & Gotchas

### 2.1 Cross-source agreement kills neutral keywords

If all phrases for a keyword score between -0.05 and 0.05 (neutral), then `positive_sources` and `negative_sources` are both empty. `max_directional = 0`, so `cross_source_agreement = 0.0`.

Confidence = `entity_factor × 0.0 × source_sufficiency = 0.0`

A keyword could be genuinely important (high TF-IDF, multiple sources) but have neutral/balanced sentiment. With confidence = 0, it sinks to the bottom of results and becomes invisible.

**Fix:** Set a floor on `cross_source_agreement` (e.g., 0.2) for keywords with multiple sources, or handle neutral consensus as a valid signal.

---

### 2.2 `compute_signals()` window parameter is cosmetic

The `windows` list generates separate signal entries per window value, but **all articles are processed identically regardless of window**. Time filtering is done upstream at the DB query level (`get_processed_articles(hours=24, limit=200)`), not within `compute_signals()`.

So signals for window=[1, 6, 24, 72] all contain the same data — just labeled differently.

**Fix:** Filter articles by `published_at` or `processed_at` relative to each window within `compute_signals()`.

---

### 2.3 VADER context-blindness with financial adjustments

`"surged"` gets +2.5 VADER score regardless of context:
- *"Bitcoin surged 10%"* → correctly positive
- *"Fears surged across markets"* → incorrectly mixed/positive
- *"Oil surged before crashing"* → first half dominates

This was observed in testing: `"New tariffs surged global trade fears"` scored as -0.026 (mixed) instead of strongly negative. The positive override on "surged" (+2.5) fights against the negative context of "fears" and "tariffs".

VADER is a bag-of-words model and cannot understand semantic roles, subjects vs. objects, or contextual sentiment.

**Impact:** Market-moving sentences with ambiguous verb-subject relations will systematically misclassify.

---

### 2.4 Concurrent pipeline runs create duplicate signals

The worker thread calls `_run_keyword_pipeline_batch()` while the API endpoint `POST /api/keywords/analyze` can simultaneously trigger `run_grounded_keyword_pipeline()`. Both write to `keyword_history` and `market_signals` without deduplication.

SQLite WAL handles concurrent access, but the same keywords could get their history stored twice in the same cycle, inflating baselines and creating duplicate signals.

---

### 2.5 Phrase extraction: same sentence appears under multiple keywords

A sentence containing "interest rate" and "inflation" will appear in both keywords' phrase lists. Not a bug, but it means sentiment from the same sentence gets weighted multiple times in grounding, inflating the influence of multi-topic sentences.

---

## 3. Performance Concerns

### 3.1 `get_keyword_baselines_batch()` runs N serial SQL queries

```python
for kw in keywords:
    row = conn.execute("""...""", (kw, window_hours, lookback_count)).fetchone()
```

With 60 keywords, this is 60 sequential round-trips. Could be batched into a single query with `WHERE keyword IN (...)` and window function `ROW_NUMBER()`.

---

### 3.2 `keyword_history` and `market_signals` grow unbounded

No pruning strategy exists for either table. Every pipeline run appends new rows. Over weeks/months, `keyword_history` will accumulate thousands of rows per keyword, and `market_signals` will balloon with duplicate signals.

**Fix:** Add a cleanup job: `DELETE FROM keyword_history WHERE recorded_at < datetime('now', '-30 days')`.

---

### 3.3 DB connections opened and closed per function call

Every database function creates a new connection with `_conn()` and closes it. This adds overhead, especially in hot paths like batch sentiment storage. A connection pool or context manager pattern would be more efficient.

---

## 4. Design Observations

### 4.1 Central banks classified as "company" entity type

```python
"federal reserve": ("Fed", "company"),
"ecb": ("ECB", "company"),
"imf": ("IMF", "company"),
```

The Fed, ECB, IMF, SEC, and OPEC are not companies. If any downstream logic differentiates by entity type (e.g., "show me company sentiment"), central bank signals would be misclassified. Should be `"institution"` or similar — but this would require a DB schema change since `entity_type` has a `CHECK` constraint.

---

### 4.2 No negation/modifier handling

"Not rising", "failed to rally", "unlikely to surge" — VADER has limited built-in negation handling, but the financial lexicon adjustments are applied as flat overrides (`analyzer.lexicon[word] = adjustment`), which bypass VADER's own negation logic for those words.

---

### 4.3 Watchlist backfill not implemented

Adding a watchlist term via `POST /api/watchlist` stores it in the DB, but no retroactive scan of existing processed articles happens. The keyword only becomes active on the next pipeline run, and even then, it won't appear in TF-IDF output if it's rare — it relies solely on the synthetic injection path.

---

## 5. Summary of Recommended Fixes

| Priority | Issue | Fix |
|----------|-------|-----|
| **P0** | N-gram dedup substring bug (#1.1) | `word in mw.split()` |
| **P0** | Entity anchoring loop is dead logic (#1.3) | Remove or fix to scan phrase content |
| **P1** | Double spike detection (#1.2) | Remove from `run_keyword_pipeline()` or pass real baselines |
| **P1** | Watchlist spike anomaly (#1.4) | Skip spike detection for synthetic entries |
| **P1** | Neutral keywords get zero confidence (#2.1) | Add agreement floor for multi-source keywords |
| **P2** | Window parameter cosmetic (#2.2) | Filter articles per window in `compute_signals()` |
| **P2** | Unbounded table growth (#3.2) | Add cleanup/pruning job |
| **P2** | Concurrent duplicate signals (#2.4) | Add dedup check or locking |
| **P3** | Baseline query N+1 (#3.1) | Batch SQL query |
| **P3** | VADER context blindness (#2.3) | Accept limitation; consider LLM fallback for ambiguous sentences |
| **P3** | Entity type taxonomy (#4.1) | Add "institution" type |
