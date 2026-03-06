import { useState, useEffect, useCallback, useRef } from "react";
import type {
  Sources,
  Article,
  ScrapeResponse,
  PipelineConfig,
  Feed,
  IngestedItem,
  Report,
  EventsResponse,
} from "./types";

const API = "/api";
type Tab = "latest" | "search" | "rss" | "insights" | "reports" | "config";

interface InsightsPhrase {
  phrase: string;
  source: string;
  sentiment: { compound: number; label: string };
}
interface InsightsWord {
  word: string;
  tfidf_score: number;
  phrases: InsightsPhrase[];
}
interface InsightsSteps {
  step1_tfidf?: { top_words: Array<{ word: string; tfidf_score: number; df?: number; df_pct?: number; idf?: number }>; corpus_stats?: { n_docs: number; vocab_size: number } };
  step2_phrases?: { per_word: Record<string, Array<{ phrase: string; source: string }>> };
  step3_sentiment?: { per_word: Record<string, Array<{ phrase: string; source: string; sentiment: { compound: number; label: string } }>> };
}
interface InsightsData {
  top_words: InsightsWord[];
  article_count?: number;
  source_count?: number;
  sources_analyzed?: string[];
  steps?: InsightsSteps;
}

function CredibilityBadge({
  credibility,
}: {
  credibility: Article["credibility"];
}) {
  if (!credibility) return null;
  const cls =
    credibility === "high"
      ? "badge badge-high"
      : credibility === "medium"
        ? "badge badge-medium"
        : "badge badge-low";
  return <span className={cls}>{credibility}</span>;
}

function Toast({
  message,
  type,
  onDismiss,
}: {
  message: string;
  type: "success" | "error";
  onDismiss: () => void;
}) {
  useEffect(() => {
    const t = setTimeout(onDismiss, 4000);
    return () => clearTimeout(t);
  }, [onDismiss]);
  return (
    <div className={`alert alert-${type}`} role="alert">
      {message}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("latest");
  const [sources, setSources] = useState<Sources | null>(null);
  const [config, setConfig] = useState<PipelineConfig | null>(null);
  const [keyword, setKeyword] = useState("");
  const [max, setMax] = useState(5);
  const [concurrency, setConcurrency] = useState(12);
  const [timeoutPerUrl, setTimeoutPerUrl] = useState(15);
  const [whitelistOnly, setWhitelistOnly] = useState(false);
  const [whitelistSearchSize, setWhitelistSearchSize] = useState<number | "">(
    "",
  );
  const [whitelistScrapeCandidates, setWhitelistScrapeCandidates] = useState<
    number | ""
  >("");
  const [articles, setArticles] = useState<Article[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<{
    message: string;
    type: "success" | "error";
  } | null>(null);

  const [feeds, setFeeds] = useState<Feed[]>([]);
  const [queueSize, setQueueSize] = useState<number | null>(null);
  const [ingested, setIngested] = useState<IngestedItem[]>([]);
  const [ingestedStatus, setIngestedStatus] = useState("");
  const [ingestLimit, setIngestLimit] = useState<number | "">("");
  const [processLimit, setProcessLimit] = useState(50);
  const [latestArticles, setLatestArticles] = useState<Article[]>([]);
  const [latestLoading, setLatestLoading] = useState(false);
  const [reports, setReports] = useState<Report[]>([]);
  const [lastReport, setLastReport] = useState<Report | null>(null);
  const [eventsDate, setEventsDate] = useState("");
  const [events, setEvents] = useState<EventsResponse | null>(null);
  const [insights, setInsights] = useState<InsightsData | null>(null);
  const [insightsLoading, setInsightsLoading] = useState(false);
  const [insightsIncludeSteps, setInsightsIncludeSteps] = useState(false);
  const [insightsWordFilter, setInsightsWordFilter] = useState("");
  const [insightsTopN, setInsightsTopN] = useState<number | "all">(20);
  const [insightsHiddenWords, setInsightsHiddenWords] = useState<Set<string>>(new Set());
  const [insightsExtraStopWords, setInsightsExtraStopWords] = useState("");
  const [insightsMaxDfPct, setInsightsMaxDfPct] = useState<number | "">(85);
  const insightsWordsRef = useRef<HTMLDivElement>(null);

  const showToast = useCallback(
    (message: string, type: "success" | "error") => {
      setError(null);
      setToast({ message, type });
    },
    [],
  );
  const dismissToast = useCallback(() => setToast(null), []);

  function downloadJsonl(content: string, filename: string) {
    const blob = new Blob([content], { type: "application/x-ndjson" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportSearchResults() {
    if (articles.length === 0) return;
    const lines = articles.map((a, i) =>
      JSON.stringify({
        id: i + 1,
        title: a.title,
        url: a.url,
        text: a.text,
        source: a.source,
        credibility: a.credibility,
        exported_at: new Date().toISOString(),
      }),
    );
    const filename = `articles-search-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jsonl`;
    downloadJsonl(lines.join("\n"), filename);
    showToast(`Exported ${articles.length} articles`, "success");
  }

  async function generateInsights(fromArticles?: Article[]) {
    setInsightsLoading(true);
    setError(null);
    try {
      const extraStop = insightsExtraStopWords
        ? insightsExtraStopWords.split(/[,\s]+/).filter(Boolean)
        : undefined;
      const body =
        fromArticles && fromArticles.length > 0
          ? {
              articles: fromArticles,
              include_steps: insightsIncludeSteps,
              extra_stop_words: extraStop,
              max_df_pct: insightsMaxDfPct !== "" ? insightsMaxDfPct : undefined,
            }
          : {
              limit: 50,
              include_steps: insightsIncludeSteps,
              extra_stop_words: extraStop,
              max_df_pct: insightsMaxDfPct !== "" ? insightsMaxDfPct : undefined,
            };
      const r = await fetch(`${API}/insights/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || r.statusText);
      }
      const data = await r.json();
      setInsights(data);
      setInsightsHiddenWords(new Set());
      showToast("Insights generated", "success");
      if (fromArticles && fromArticles.length > 0) setTab("insights");
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to generate insights",
      );
      setInsights(null);
    } finally {
      setInsightsLoading(false);
    }
  }

  async function exportLatest() {
    try {
      const r = await fetch(`${API}/export/latest?limit=500`);
      if (!r.ok) throw new Error("Export failed");
      const text = await r.text();
      if (!text.trim()) {
        showToast("No articles to export", "error");
        return;
      }
      const filename = `articles-latest-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jsonl`;
      downloadJsonl(text, filename);
      const count = text.trim().split("\n").length;
      showToast(`Exported ${count} articles`, "success");
    } catch {
      showToast("Export failed", "error");
    }
  }

  useEffect(() => {
    fetch(`${API}/sources`)
      .then((r) => r.json())
      .then(setSources)
      .catch(() =>
        setSources({
          high_credibility: [],
          medium_credibility: [],
          low_credibility: [],
        }),
      );
  }, []);
  useEffect(() => {
    fetch(`${API}/config`)
      .then((r) => r.json())
      .then(setConfig)
      .catch(() => setConfig(null));
  }, []);

  async function handleScrape(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setArticles([]);
    setLoading(true);
    try {
      const body: Record<string, unknown> = {
        keyword: keyword.trim(),
        max,
        concurrency,
        whitelist_only: whitelistOnly,
        timeout_per_url: timeoutPerUrl,
      };
      if (whitelistOnly && whitelistSearchSize !== "")
        body.whitelist_search_size = Number(whitelistSearchSize);
      if (whitelistOnly && whitelistScrapeCandidates !== "")
        body.whitelist_scrape_candidates = Number(whitelistScrapeCandidates);
      const res = await fetch(`${API}/scrape`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || res.statusText);
      }
      const data: ScrapeResponse = await res.json();
      setArticles(data.articles);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  async function loadFeeds() {
    const r = await fetch(`${API}/feeds?include_stats=true`);
    const data = await r.json();
    setFeeds(data.feeds || []);
  }
  async function loadQueue() {
    const r = await fetch(`${API}/queue`);
    const data = await r.json();
    setQueueSize(data.size ?? 0);
  }
  async function loadIngested() {
    const params = new URLSearchParams();
    params.set("limit", "50");
    if (ingestedStatus) params.set("status", ingestedStatus);
    const r = await fetch(`${API}/ingested?${params}`);
    const data = await r.json();
    setIngested(data.items || []);
  }
  async function runIngest() {
    setError(null);
    const url =
      ingestLimit !== ""
        ? `${API}/ingest?limit_sources=${Number(ingestLimit)}`
        : `${API}/ingest`;
    const r = await fetch(url, { method: "POST" });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      setError(d.detail || "Ingest failed");
      return;
    }
    const data = await r.json();
    await loadFeeds();
    await loadQueue();
    await loadIngested();
    showToast(
      `Ingested ${data.ingested} new items, enqueued ${data.enqueued}`,
      "success",
    );
  }
  async function runProcess() {
    setError(null);
    const r = await fetch(`${API}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ limit: processLimit }),
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      setError(d.detail || "Process enqueue failed");
      return;
    }
    const data = await r.json();
    await loadQueue();
    showToast(`Enqueued ${data.enqueued} items for processing`, "success");
  }
  async function loadReports() {
    const r = await fetch(`${API}/reports?limit=20`);
    const data = await r.json();
    setReports(data.reports || []);
  }
  async function loadLastReport() {
    try {
      const r = await fetch(`${API}/reports/last`);
      const data = await r.json();
      setLastReport(data);
    } catch {
      setLastReport(null);
    }
  }
  async function loadEvents() {
    if (!eventsDate.trim()) return;
    const r = await fetch(
      `${API}/events?date=${encodeURIComponent(eventsDate)}`,
    );
    const data = await r.json();
    setEvents(data);
  }

  async function loadLatest() {
    setLatestLoading(true);
    try {
      const r = await fetch(`${API}/latest?limit=50`);
      const data = await r.json();
      setLatestArticles(data.articles || []);
    } catch {
      setLatestArticles([]);
    } finally {
      setLatestLoading(false);
    }
  }

  useEffect(() => {
    if (tab === "latest") loadLatest();
  }, [tab]);
  useEffect(() => {
    if (tab === "rss") {
      loadFeeds();
      loadQueue();
      loadIngested();
    }
  }, [tab]);
  useEffect(() => {
    if (tab === "rss") loadIngested();
  }, [ingestedStatus]);
  useEffect(() => {
    if (tab === "reports") {
      loadReports();
      loadLastReport();
    }
  }, [tab]);

  return (
    <div className="app">
      <header className="page-header">
        <h1>Article Scraper</h1>
        <p>
          Meridian-style: RSS feeds → scrape → Latest. Keyword search uses{" "}
          <code
            style={{
              background: "var(--surface)",
              padding: "2px 6px",
              borderRadius: 4,
            }}
          >
            sources.json
          </code>
          .
        </p>
      </header>

      <nav className="tabs">
        <button
          type="button"
          className={`tab ${tab === "latest" ? "active" : ""}`}
          onClick={() => setTab("latest")}
        >
          Latest
        </button>
        <button
          type="button"
          className={`tab ${tab === "search" ? "active" : ""}`}
          onClick={() => setTab("search")}
        >
          Search
        </button>
        <button
          type="button"
          className={`tab ${tab === "rss" ? "active" : ""}`}
          onClick={() => setTab("rss")}
        >
          RSS Pipeline
        </button>
        <button
          type="button"
          className={`tab ${tab === "insights" ? "active" : ""}`}
          onClick={() => setTab("insights")}
        >
          Insights
        </button>
        <button
          type="button"
          className={`tab ${tab === "reports" ? "active" : ""}`}
          onClick={() => setTab("reports")}
        >
          Reports
        </button>
        <button
          type="button"
          className={`tab ${tab === "config" ? "active" : ""}`}
          onClick={() => setTab("config")}
        >
          Config
        </button>
      </nav>

      {error && <div className="alert alert-error">{error}</div>}
      {toast && (
        <Toast
          message={toast.message}
          type={toast.type}
          onDismiss={dismissToast}
        />
      )}

      {tab === "latest" && (
        <div className="card">
          <h2 className="card-title">Latest from Meridian sources</h2>
          <p style={{ color: "var(--muted)", fontSize: 14, marginBottom: 16 }}>
            Recently scraped articles from RSS feeds (BBC, Reuters, Guardian,
            NYT, etc.). Run ingest + process in RSS Pipeline to populate.
          </p>
          <div
            style={{
              display: "flex",
              gap: 8,
              marginBottom: 16,
              flexWrap: "wrap",
            }}
          >
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadLatest}
              disabled={latestLoading}
            >
              {latestLoading ? "Loading…" : "Refresh"}
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={exportLatest}
            >
              Export JSONL (ML)
            </button>
          </div>
          {latestArticles.length === 0 && !latestLoading && (
            <p style={{ color: "var(--muted)" }}>
              No scraped articles yet. Go to RSS Pipeline → Run ingest → Enqueue
              for process.
            </p>
          )}
          {latestArticles.map((a) => (
            <article key={a.url} className="article-card">
              <div className="article-meta">
                <CredibilityBadge credibility={a.credibility} />
                {a.source && (
                  <span style={{ fontSize: 13, color: "var(--muted)" }}>
                    {a.source}
                  </span>
                )}
              </div>
              <h2 className="article-title">
                <a href={a.url} target="_blank" rel="noopener noreferrer">
                  {a.title}
                </a>
              </h2>
              <p className="article-excerpt">{a.text}</p>
            </article>
          ))}
        </div>
      )}

      {tab === "search" && (
        <>
          <form onSubmit={handleScrape} className="card">
            <h2 className="card-title">Keyword search</h2>
            <div className="form-row">
              <div
                className="form-group"
                style={{ flex: "1 1 220px", minWidth: 0 }}
              >
                <label htmlFor="keyword">Keyword or phrase</label>
                <input
                  id="keyword"
                  type="text"
                  className="input"
                  value={keyword}
                  onChange={(e) => setKeyword(e.target.value)}
                  placeholder="e.g. ethereum, AI regulation"
                  required
                  style={{ width: "100%" }}
                />
              </div>
              <div className="form-group">
                <label htmlFor="max">Max results</label>
                <input
                  id="max"
                  type="number"
                  className="input"
                  min={1}
                  max={20}
                  value={max}
                  onChange={(e) => setMax(Number(e.target.value))}
                />
              </div>
              <div style={{ display: "flex", alignItems: "flex-end", gap: 12 }}>
                <label className="checkbox-group">
                  <input
                    type="checkbox"
                    checked={whitelistOnly}
                    onChange={(e) => setWhitelistOnly(e.target.checked)}
                  />
                  Exact sources only
                </label>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={loading}
                >
                  {loading ? "Searching…" : "Search"}
                </button>
              </div>
            </div>

            <details className="collapsible">
              <summary>Advanced options</summary>
              <div className="collapsible-content">
                <div className="form-row">
                  <div className="form-group">
                    <label htmlFor="concurrency">Concurrency</label>
                    <input
                      id="concurrency"
                      type="number"
                      className="input"
                      min={1}
                      max={20}
                      value={concurrency}
                      onChange={(e) => setConcurrency(Number(e.target.value))}
                    />
                  </div>
                  <div className="form-group">
                    <label htmlFor="timeout">Timeout per URL (s)</label>
                    <input
                      id="timeout"
                      type="number"
                      className="input"
                      min={5}
                      max={120}
                      value={timeoutPerUrl}
                      onChange={(e) => setTimeoutPerUrl(Number(e.target.value))}
                    />
                  </div>
                  {whitelistOnly && (
                    <>
                      <div className="form-group">
                        <label htmlFor="wl-search">Whitelist search size</label>
                        <input
                          id="wl-search"
                          type="number"
                          className="input"
                          min={10}
                          max={100}
                          value={whitelistSearchSize}
                          onChange={(e) =>
                            setWhitelistSearchSize(
                              e.target.value === ""
                                ? ""
                                : Number(e.target.value),
                            )
                          }
                          placeholder="Optional"
                          style={{ width: 90 }}
                        />
                      </div>
                      <div className="form-group">
                        <label htmlFor="wl-scrape">Whitelist scrape cap</label>
                        <input
                          id="wl-scrape"
                          type="number"
                          className="input"
                          min={5}
                          max={50}
                          value={whitelistScrapeCandidates}
                          onChange={(e) =>
                            setWhitelistScrapeCandidates(
                              e.target.value === ""
                                ? ""
                                : Number(e.target.value),
                            )
                          }
                          placeholder="Optional"
                          style={{ width: 90 }}
                        />
                      </div>
                    </>
                  )}
                </div>
              </div>
            </details>
          </form>

          {sources && (
            <details className="collapsible card">
              <summary>
                Source tiers (
                {sources.high_credibility.length +
                  sources.medium_credibility.length +
                  sources.low_credibility.length}{" "}
                domains)
              </summary>
              <div className="collapsible-content" style={{ marginTop: 12 }}>
                <div style={{ marginBottom: 12 }}>
                  <strong style={{ color: "var(--high)" }}>High:</strong>{" "}
                  {sources.high_credibility.join(", ")}
                </div>
                <div style={{ marginBottom: 12 }}>
                  <strong style={{ color: "var(--medium)" }}>Medium:</strong>{" "}
                  {sources.medium_credibility.join(", ")}
                </div>
                <div>
                  <strong style={{ color: "var(--low)" }}>Low:</strong>{" "}
                  {sources.low_credibility.join(", ")}
                </div>
              </div>
            </details>
          )}

          <section>
            {articles.length > 0 && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 12,
                  marginBottom: 16,
                  flexWrap: "wrap",
                }}
              >
                <p style={{ color: "var(--muted)", margin: 0, fontSize: 14 }}>
                  {articles.length} article(s)
                </p>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={exportSearchResults}
                >
                  Export JSONL (ML)
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => generateInsights(articles)}
                  disabled={insightsLoading}
                >
                  {insightsLoading ? "Generating…" : "Generate insights"}
                </button>
              </div>
            )}
            {articles.map((a) => (
              <article key={a.url} className="article-card">
                <div className="article-meta">
                  <CredibilityBadge credibility={a.credibility} />
                  {a.source && (
                    <span style={{ fontSize: 13, color: "var(--muted)" }}>
                      {a.source}
                    </span>
                  )}
                </div>
                <h2 className="article-title">
                  <a href={a.url} target="_blank" rel="noopener noreferrer">
                    {a.title}
                  </a>
                </h2>
                <p className="article-excerpt">
                  {a.text.slice(0, 280)}
                  {a.text.length > 280 ? "…" : ""}
                </p>
              </article>
            ))}
          </section>
        </>
      )}

      {tab === "insights" && (
        <div className="card">
          <h2 className="card-title">Insights from multiple sources</h2>
          <p style={{ color: "var(--muted)", fontSize: 14, marginBottom: 16 }}>
            ML pipeline: TF-IDF word relevance, phrase retrieval, VADER sentiment.
            Generate from search results (Search tab) or from Latest (RSS pipeline).
          </p>
          <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", marginBottom: 16 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={insightsIncludeSteps}
                onChange={(e) => setInsightsIncludeSteps(e.target.checked)}
              />
              <span>Include step debug output</span>
            </label>
            <details style={{ fontSize: 13 }}>
              <summary style={{ cursor: "pointer", color: "var(--muted)" }}>Word tuning</summary>
              <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 8 }}>
                <div>
                  <label style={{ display: "block", marginBottom: 4 }}>Extra stop words (comma-separated)</label>
                  <input
                    type="text"
                    placeholder="e.g. said, according, news"
                    value={insightsExtraStopWords}
                    onChange={(e) => setInsightsExtraStopWords(e.target.value)}
                    style={{ width: "100%", maxWidth: 280, padding: "6px 10px", borderRadius: 6, border: "1px solid var(--border)" }}
                  />
                </div>
                <div>
                  <label style={{ display: "block", marginBottom: 4 }}>Exclude words in &gt; % of docs (max_df_pct)</label>
                  <input
                    type="number"
                    min={50}
                    max={100}
                    placeholder="85"
                    value={insightsMaxDfPct}
                    onChange={(e) => setInsightsMaxDfPct(e.target.value === "" ? "" : Number(e.target.value))}
                    style={{ width: 80, padding: "6px 10px", borderRadius: 6, border: "1px solid var(--border)" }}
                  />
                </div>
              </div>
            </details>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => generateInsights()}
              disabled={insightsLoading}
            >
              {insightsLoading ? "Generating…" : "Generate from Latest"}
            </button>
          </div>
          {insights && (
            <div style={{ marginTop: 24 }}>
              {insights.top_words && insights.top_words.length > 0 ? (
                <div style={{ marginBottom: 20 }} ref={insightsWordsRef}>
                  <div className="config-section-title">Top words (TF-IDF)</div>
                  <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center", marginBottom: 12 }}>
                    <input
                      type="text"
                      placeholder="Filter words…"
                      value={insightsWordFilter}
                      onChange={(e) => setInsightsWordFilter(e.target.value)}
                      style={{ padding: "6px 10px", borderRadius: 6, border: "1px solid var(--border)", width: 140, fontSize: 13 }}
                    />
                    <select
                      value={insightsTopN}
                      onChange={(e) => setInsightsTopN(e.target.value === "all" ? "all" : Number(e.target.value))}
                      style={{ padding: "6px 10px", borderRadius: 6, border: "1px solid var(--border)", fontSize: 13 }}
                    >
                      <option value={10}>Top 10</option>
                      <option value={20}>Top 20</option>
                      <option value={50}>Top 50</option>
                      <option value="all">All</option>
                    </select>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => insightsWordsRef.current?.querySelectorAll("details").forEach((d) => d.setAttribute("open", ""))}
                    >
                      Expand all
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => insightsWordsRef.current?.querySelectorAll("details").forEach((d) => d.removeAttribute("open"))}
                    >
                      Collapse all
                    </button>
                    {insightsHiddenWords.size > 0 && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => setInsightsHiddenWords(new Set())}
                      >
                        Show hidden ({insightsHiddenWords.size})
                      </button>
                    )}
                  </div>
                  {insights.top_words
                    .filter((w) => !insightsHiddenWords.has(w.word))
                    .filter((w) => !insightsWordFilter || w.word.toLowerCase().includes(insightsWordFilter.toLowerCase()))
                    .slice(0, insightsTopN === "all" ? undefined : insightsTopN)
                    .map((w) => (
                    <details
                      key={w.word}
                      className="collapsible"
                      style={{ marginBottom: 12 }}
                    >
                      <summary style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <strong>{w.word}</strong>{" "}
                        <span style={{ color: "var(--muted)", fontSize: 13 }}>
                          score {w.tfidf_score.toFixed(3)}
                          {w.phrases.length > 0 &&
                            ` · ${w.phrases.length} phrase(s)`}
                        </span>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          style={{ marginLeft: "auto", padding: "2px 6px", fontSize: 11 }}
                          onClick={(e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            setInsightsHiddenWords((prev) => new Set(prev).add(w.word));
                          }}
                          title="Hide word"
                        >
                          ×
                        </button>
                      </summary>
                      <div
                        className="collapsible-content"
                        style={{ marginTop: 8 }}
                      >
                        {(() => {
                          const bySource = w.phrases.reduce(
                            (acc, p) => {
                              (acc[p.source] ??= []).push(p);
                              return acc;
                            },
                            {} as Record<string, typeof w.phrases>,
                          );
                          return Object.entries(bySource)
                            .sort(([a], [b]) => a.localeCompare(b))
                            .map(([source, phrases]) => (
                            <div
                              key={source}
                              style={{
                                marginBottom: 16,
                                paddingBottom: 16,
                                borderBottom: "1px solid var(--border)",
                              }}
                            >
                              <div
                                style={{
                                  fontSize: 12,
                                  color: "var(--muted)",
                                  fontWeight: 600,
                                  marginBottom: 8,
                                  textTransform: "uppercase",
                                  letterSpacing: "0.5px",
                                }}
                              >
                                {source}
                              </div>
                              {phrases.map((p, i) => {
                                const parts = p.phrase.split(
                                  new RegExp(`(${w.word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi"),
                                );
                                return (
                                  <div
                                    key={i}
                                    style={{
                                      padding: "8px 0",
                                      borderBottom:
                                        i < phrases.length - 1
                                          ? "1px solid var(--border)"
                                          : "none",
                                    }}
                                  >
                                    <p style={{ margin: "0 0 4px", fontSize: 14 }}>
                                      {parts.map((part, j) =>
                                        part.toLowerCase() === w.word.toLowerCase() ? (
                                          <mark
                                            key={j}
                                            style={{
                                              background: "var(--accent)",
                                              color: "var(--bg)",
                                              padding: "0 2px",
                                              borderRadius: 2,
                                            }}
                                          >
                                            {part}
                                          </mark>
                                        ) : (
                                          part
                                        ),
                                      )}
                                    </p>
                                    <span
                                      className={
                                        p.sentiment.label === "positive"
                                          ? "badge badge-high"
                                          : p.sentiment.label === "negative"
                                            ? "badge badge-low"
                                            : "badge badge-medium"
                                      }
                                      style={{ fontSize: 11 }}
                                    >
                                      {p.sentiment.label}
                                    </span>
                                  </div>
                                );
                              })}
                            </div>
                          ));
                        })()}
                      </div>
                    </details>
                  ))}
                </div>
              ) : (
                <p style={{ color: "var(--muted)" }}>
                  No significant words found. Ensure articles have content.
                </p>
              )}
              {(insights.article_count != null ||
                insights.source_count != null) && (
                <p
                  style={{ color: "var(--muted)", fontSize: 13, marginTop: 16 }}
                >
                  Analyzed {insights.article_count ?? 0} articles from{" "}
                  {insights.source_count ?? 0} sources.
                </p>
              )}
              {insights.steps && (
                <details className="collapsible" style={{ marginTop: 20 }}>
                  <summary className="config-section-title">Step debug output</summary>
                  <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 20 }}>
                    {insights.steps.step1_tfidf && (
                      <div>
                        <div style={{ fontWeight: 600, marginBottom: 8 }}>Step 1: TF-IDF (cross-relevance)</div>
                        <pre style={{ fontSize: 12, overflow: "auto", maxHeight: 300, padding: 12, background: "var(--bg-soft)", borderRadius: 6 }}>
                          {JSON.stringify(insights.steps.step1_tfidf, null, 2)}
                        </pre>
                      </div>
                    )}
                    {insights.steps.step2_phrases && (
                      <div>
                        <div style={{ fontWeight: 600, marginBottom: 8 }}>Step 2: Phrase retrieval</div>
                        <pre style={{ fontSize: 12, overflow: "auto", maxHeight: 300, padding: 12, background: "var(--bg-soft)", borderRadius: 6 }}>
                          {JSON.stringify(insights.steps.step2_phrases, null, 2)}
                        </pre>
                      </div>
                    )}
                    {insights.steps.step3_sentiment && (
                      <div>
                        <div style={{ fontWeight: 600, marginBottom: 8 }}>Step 3: VADER sentiment</div>
                        <pre style={{ fontSize: 12, overflow: "auto", maxHeight: 300, padding: 12, background: "var(--bg-soft)", borderRadius: 6 }}>
                          {JSON.stringify(insights.steps.step3_sentiment, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                </details>
              )}
              {insights.top_words &&
                insights.top_words.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    style={{ marginTop: 12 }}
                    onClick={async () => {
                      try {
                        const lines = insights.top_words.flatMap((w) => [
                          `## ${w.word} (${w.tfidf_score.toFixed(3)})`,
                          ...w.phrases.map(
                            (p) =>
                              `- ${p.phrase} [${p.source}] (${p.sentiment.label})`,
                          ),
                        ]);
                        const content = lines.join("\n");
                        await fetch(`${API}/reports`, {
                          method: "POST",
                          headers: { "Content-Type": "application/json" },
                          body: JSON.stringify({
                            title: `Insights ${new Date().toISOString().slice(0, 10)}`,
                            content,
                            total_articles: insights.article_count ?? 0,
                            total_sources: insights.source_count ?? 0,
                            used_articles: insights.article_count ?? 0,
                            used_sources: insights.source_count ?? 0,
                            tldr: `Top ${insights.top_words.length} words by TF-IDF`,
                            model_author: "ml-insights",
                          }),
                        });
                        showToast("Saved as report", "success");
                      } catch {
                        showToast("Failed to save report", "error");
                      }
                    }}
                  >
                    Save as report
                  </button>
                )}
            </div>
          )}
        </div>
      )}

      {tab === "rss" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="card">
            <h2 className="card-title">Pipeline actions</h2>
            <div className="form-row">
              <div className="form-group">
                <label>Run ingest</label>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={runIngest}
                  >
                    Run ingest
                  </button>
                  <input
                    type="number"
                    className="input"
                    min={1}
                    placeholder="Limit sources (optional)"
                    value={ingestLimit}
                    onChange={(e) =>
                      setIngestLimit(
                        e.target.value === "" ? "" : Number(e.target.value),
                      )
                    }
                    style={{ width: 140 }}
                  />
                </div>
              </div>
              <div className="form-group">
                <label>Enqueue for process</label>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={runProcess}
                  >
                    Enqueue
                  </button>
                  <input
                    type="number"
                    className="input"
                    min={1}
                    max={200}
                    value={processLimit}
                    onChange={(e) => setProcessLimit(Number(e.target.value))}
                    title="Limit"
                  />
                </div>
              </div>
              <div className="form-group">
                <label>Queue</label>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={loadQueue}
                  >
                    Refresh
                  </button>
                  {queueSize !== null && (
                    <span style={{ color: "var(--muted)", fontSize: 14 }}>
                      Size:{" "}
                      <strong style={{ color: "var(--text)" }}>
                        {queueSize}
                      </strong>
                    </span>
                  )}
                </div>
              </div>
            </div>
          </div>

          <div className="card">
            <h2 className="card-title">Feeds ({feeds.length})</h2>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadFeeds}
              style={{ marginBottom: 12 }}
            >
              Refresh feeds
            </button>
            <div className="list-compact">
              {feeds.slice(0, 30).map((f) => (
                <div key={f.id} className="list-item">
                  <strong>{f.name}</strong>
                  {f.article_count_7d != null && (
                    <span style={{ color: "var(--muted)" }}>
                      (7d: {f.article_count_7d})
                    </span>
                  )}
                </div>
              ))}
              {feeds.length > 30 && (
                <p
                  style={{
                    color: "var(--muted)",
                    marginTop: 8,
                    padding: "8px 0",
                  }}
                >
                  … and {feeds.length - 30} more
                </p>
              )}
            </div>
          </div>

          <div className="card">
            <h2 className="card-title">Ingested items</h2>
            <div
              style={{
                marginBottom: 12,
                display: "flex",
                gap: 8,
                alignItems: "center",
              }}
            >
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label>Status filter</label>
                <select
                  className="select"
                  value={ingestedStatus}
                  onChange={(e) => setIngestedStatus(e.target.value)}
                >
                  <option value="">All</option>
                  <option value="NEW">NEW</option>
                  <option value="PROCESSED">PROCESSED</option>
                  <option value="FAILED_FETCH">FAILED_FETCH</option>
                </select>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={loadIngested}
                style={{ alignSelf: "flex-end" }}
              >
                Refresh
              </button>
            </div>
            <div className="list-compact">
              {ingested.map((i) => (
                <div key={i.id} className="list-item">
                  <span style={{ color: "var(--muted)" }}>#{i.id}</span>
                  <span style={{ fontWeight: 600 }}>
                    {i.display_title || "Untitled"}
                  </span>
                  <span className="status-badge">{i.status}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {tab === "reports" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="card">
            <h2 className="card-title">Last report</h2>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadLastReport}
              style={{ marginBottom: 12 }}
            >
              Load last report
            </button>
            {lastReport ? (
              <div style={{ fontSize: 14 }}>
                <strong>{lastReport.title}</strong>
                <span style={{ color: "var(--muted)", marginLeft: 8 }}>
                  — {lastReport.created_at}
                </span>
              </div>
            ) : (
              <p style={{ color: "var(--muted)" }}>No report or not loaded.</p>
            )}
          </div>
          <div className="card">
            <h2 className="card-title">Reports</h2>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadReports}
              style={{ marginBottom: 12 }}
            >
              Refresh
            </button>
            <div className="list-compact">
              {reports.map((r) => (
                <div key={r.id} className="list-item">
                  {r.title}{" "}
                  <span style={{ color: "var(--muted)" }}>
                    — {r.created_at}
                  </span>
                </div>
              ))}
            </div>
          </div>
          <div className="card">
            <h2 className="card-title">Events by date</h2>
            <div className="form-row">
              <div className="form-group">
                <label htmlFor="events-date">Date</label>
                <input
                  id="events-date"
                  type="date"
                  className="input"
                  value={eventsDate}
                  onChange={(e) => setEventsDate(e.target.value)}
                  style={{ width: 160 }}
                />
              </div>
              <div className="form-group">
                <label>&nbsp;</label>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={loadEvents}
                >
                  Load events
                </button>
              </div>
            </div>
            {events && (
              <p style={{ color: "var(--muted)", fontSize: 14 }}>
                {events.events.length} events in range.
              </p>
            )}
          </div>
        </div>
      )}

      {tab === "config" && (
        <div className="card">
          <h2 className="card-title">Pipeline config (read-only)</h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() =>
              fetch(`${API}/config`)
                .then((r) => r.json())
                .then(setConfig)
            }
            style={{ marginBottom: 16 }}
          >
            Refresh
          </button>
          {config ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              <div className="config-section">
                <div className="config-section-title">Scrape</div>
                <div className="config-grid">
                  <div className="config-item">
                    <strong>Timeout per URL</strong>
                    <span>{config.scrape.timeout_per_url}s</span>
                  </div>
                  <div className="config-item">
                    <strong>Concurrency max</strong>
                    <span>{config.scrape.concurrency_max}</span>
                  </div>
                  <div className="config-item">
                    <strong>Whitelist search size</strong>
                    <span>{config.scrape.whitelist_search_size}</span>
                  </div>
                  <div className="config-item">
                    <strong>Whitelist scrape cap</strong>
                    <span>{config.scrape.whitelist_scrape_candidates}</span>
                  </div>
                  <div className="config-item">
                    <strong>Retries</strong>
                    <span>{config.scrape.retries}</span>
                  </div>
                  <div className="config-item">
                    <strong>Domain cooldown</strong>
                    <span>{config.scrape.domain_cooldown_s}s</span>
                  </div>
                </div>
              </div>
              <div className="config-section">
                <div className="config-section-title">RSS & worker</div>
                <div className="config-grid">
                  <div className="config-item">
                    <strong>Scheduler interval</strong>
                    <span>{config.rss.scheduler_interval_minutes} min</span>
                  </div>
                  <div className="config-item">
                    <strong>Process default limit</strong>
                    <span>{config.rss.process_default_limit}</span>
                  </div>
                  <div className="config-item">
                    <strong>Worker scrape timeout</strong>
                    <span>{config.rss.worker_scrape_timeout}s</span>
                  </div>
                  <div className="config-item">
                    <strong>Browser timeout</strong>
                    <span>{config.rss.worker_browser_timeout_ms}ms</span>
                  </div>
                </div>
              </div>
              <div className="config-section">
                <div className="config-section-title">LLM & embeddings</div>
                <div className="config-grid">
                  <div className="config-item">
                    <strong>LLM representation</strong>
                    <span>
                      {config.llm.enable_llm_representation ? "On" : "Off"}
                    </span>
                  </div>
                  <div className="config-item">
                    <strong>Gemini model</strong>
                    <span>{config.llm.gemini_model}</span>
                  </div>
                  <div className="config-item">
                    <strong>OpenAI model</strong>
                    <span>{config.llm.openai_model}</span>
                  </div>
                  <div className="config-item">
                    <strong>Embedding model</strong>
                    <span>{config.llm.embedding_model}</span>
                  </div>
                  <div className="config-item">
                    <strong>Embedding service</strong>
                    <span>
                      {config.llm.embedding_service_used ? "Yes" : "No"}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <p style={{ color: "var(--muted)" }}>Load failed or not loaded.</p>
          )}
        </div>
      )}
    </div>
  );
}
