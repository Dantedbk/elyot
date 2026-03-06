import { useState, useEffect, useCallback } from "react";
import type {
  Source, Article, InsightsResponse, Signal, ArticleStats,
  KeywordPipelineResponse, WatchlistItem,
  KGNode, KGGraph, KGMeta,
} from "./types";

type Tab = "dashboard" | "keywords" | "insights" | "signals" | "articles" | "sources" | "knowledge";

const API = "/api";

function sentimentColor(score: number): string {
  if (score > 0.3) return "var(--green)";
  if (score > 0.1) return "var(--green-dim)";
  if (score < -0.3) return "var(--red)";
  if (score < -0.1) return "var(--red-dim)";
  return "var(--text-muted)";
}

function trendIcon(trend: string): string {
  if (trend === "rising") return "▲";
  if (trend === "falling") return "▼";
  return "●";
}

function trendColor(trend: string): string {
  if (trend === "rising") return "var(--green)";
  if (trend === "falling") return "var(--red)";
  return "var(--text-muted)";
}

function credBadge(cred: string) {
  const colors: Record<string, string> = {
    high: "var(--green)", medium: "var(--yellow)", low: "var(--red-dim)",
  };
  return (
    <span className="badge" style={{ background: colors[cred] || "var(--bg-3)" }}>
      {cred}
    </span>
  );
}

function typeBadge(type: string) {
  const colors: Record<string, string> = {
    company: "#3b82f6", sector: "#8b5cf6", commodity: "#f59e0b",
    currency: "#10b981", index: "#6366f1", crypto: "#f97316",
    person: "#ec4899", country: "#14b8a6", unknown: "#6b7280",
  };
  return (
    <span className="badge" style={{ background: colors[type] || "#6b7280" }}>
      {type}
    </span>
  );
}

function SentimentBar({ score }: { score: number }) {
  const pct = ((score + 1) / 2) * 100;
  return (
    <div className="sentiment-bar">
      <div className="sentiment-fill" style={{
        width: `${pct}%`,
        background: sentimentColor(score),
      }} />
      <span className="sentiment-label">{score > 0 ? "+" : ""}{score.toFixed(3)}</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Dashboard Tab
// ---------------------------------------------------------------------------
function DashboardTab() {
  const [stats, setStats] = useState<ArticleStats | null>(null);
  const [queueSize, setQueueSize] = useState(0);
  const [signals, setSignals] = useState<Signal[]>([]);

  const refresh = useCallback(async () => {
    try {
      const [healthRes, sigRes] = await Promise.all([
        fetch(`${API}/health`),
        fetch(`${API}/signals?limit=20`),
      ]);
      const health = await healthRes.json();
      setStats(health.articles);
      setQueueSize(health.queue_size);
      const sigData = await sigRes.json();
      setSignals(sigData.signals || []);
    } catch (e) { console.error(e); }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const triggerIngest = async () => {
    await fetch(`${API}/ingest`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    refresh();
  };

  const triggerProcess = async () => {
    await fetch(`${API}/process`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    refresh();
  };

  return (
    <div className="tab-content">
      <div className="dashboard-grid">
        <div className="card stat-card">
          <h3>Pipeline</h3>
          {stats ? (
            <div className="stat-grid">
              <div><span className="stat-value">{stats.total}</span><span className="stat-label">Total</span></div>
              <div><span className="stat-value">{stats.pending}</span><span className="stat-label">Pending</span></div>
              <div><span className="stat-value">{stats.processing}</span><span className="stat-label">Processing</span></div>
              <div><span className="stat-value">{stats.processed}</span><span className="stat-label">Processed</span></div>
              <div><span className="stat-value">{stats.failed}</span><span className="stat-label">Failed</span></div>
              <div><span className="stat-value">{queueSize}</span><span className="stat-label">Queue</span></div>
            </div>
          ) : <p>Loading...</p>}
          <div className="button-row">
            <button onClick={triggerIngest}>Ingest Feeds</button>
            <button onClick={triggerProcess}>Process Queue</button>
            <button onClick={refresh}>Refresh</button>
          </div>
        </div>

        <div className="card">
          <h3>Latest Signals</h3>
          {signals.length === 0 ? (
            <p className="muted">No signals computed yet. Process articles first, then compute signals.</p>
          ) : (
            <div className="signal-list">
              {signals.slice(0, 12).map((s) => (
                <div key={s.id} className="signal-item">
                  <div className="signal-header">
                    <span style={{ color: trendColor(s.trend), fontWeight: 700 }}>
                      {trendIcon(s.trend)}
                    </span>
                    <span className="signal-name">{s.entity_name || s.keyword}</span>
                    {s.entity_type && typeBadge(s.entity_type)}
                    <span className="muted">{s.window_hours}h</span>
                  </div>
                  <SentimentBar score={s.weighted_score} />
                  <span className="muted small">
                    {s.article_count} articles · {s.source_count} sources · std {s.score_std.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Insights Tab
// ---------------------------------------------------------------------------
function InsightsTab() {
  const [insights, setInsights] = useState<InsightsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [hours, setHours] = useState(24);
  const [expandedEntity, setExpandedEntity] = useState<string | null>(null);
  const [expandedKeyword, setExpandedKeyword] = useState<string | null>(null);
  const [showSentences, setShowSentences] = useState(false);

  const generate = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/insights`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hours, limit: 300, include_steps: false }),
      });
      if (res.ok) {
        setInsights(await res.json());
      }
    } catch (e) { console.error(e); }
    setLoading(false);
  };

  return (
    <div className="tab-content">
      <div className="controls-row">
        <label>
          Window:
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            <option value={1}>1h</option>
            <option value={6}>6h</option>
            <option value={24}>24h</option>
            <option value={72}>72h</option>
            <option value={168}>7d</option>
          </select>
        </label>
        <button onClick={generate} disabled={loading}>
          {loading ? "Analyzing..." : "Generate Insights"}
        </button>
      </div>

      {insights && (
        <>
          <div className="insight-meta">
            {insights.article_count} articles from {insights.source_count} sources ·{" "}
            {insights.corpus_stats.vocab_size} vocabulary terms
          </div>

          <div className="insights-grid">
            {/* Entities with Sentiment */}
            <div className="card">
              <h3>Entity Sentiment ({insights.entities.length})</h3>
              <div className="entity-list">
                {insights.entities.map((ent) => (
                  <div key={ent.entity} className="entity-item">
                    <div
                      className="entity-header clickable"
                      onClick={() =>
                        setExpandedEntity(expandedEntity === ent.entity ? null : ent.entity)
                      }
                    >
                      <span className="entity-name">{ent.entity}</span>
                      {typeBadge(ent.type)}
                      <SentimentBar score={ent.avg_sentiment} />
                      <span className="muted small">{ent.mention_count} mentions</span>
                      <span className="expand-icon">{expandedEntity === ent.entity ? "▾" : "▸"}</span>
                    </div>
                    {expandedEntity === ent.entity && (
                      <div className="entity-phrases">
                        {ent.phrases.slice(0, 10).map((p, i) => (
                          <div key={i} className="phrase-item">
                            <span className="phrase-score" style={{ color: sentimentColor(p.compound) }}>
                              {p.compound > 0 ? "+" : ""}{p.compound.toFixed(3)}
                            </span>
                            <span className="phrase-text">{p.phrase}</span>
                            {p.market_relevance > 0.3 && (
                              <span className="badge badge-small" style={{ background: "var(--accent)" }}>
                                MKT
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>

            {/* Keywords */}
            <div className="card">
              <h3>Market Keywords ({insights.keywords.length})</h3>
              <div className="keyword-list">
                {insights.keywords.map((kw) => (
                  <div key={kw.word} className="keyword-item">
                    <div
                      className="keyword-header clickable"
                      onClick={() =>
                        setExpandedKeyword(expandedKeyword === kw.word ? null : kw.word)
                      }
                    >
                      <span className="keyword-word">{kw.word}</span>
                      <span className="muted small">
                        TF-IDF: {kw.tfidf_score.toFixed(2)}
                        {kw.market_relevance > 0 && (
                          <> · MKT: {kw.market_relevance.toFixed(1)}</>
                        )}
                        {" · "}{kw.df} docs ({kw.df_pct}%)
                      </span>
                      <span className="expand-icon">{expandedKeyword === kw.word ? "▾" : "▸"}</span>
                    </div>
                    {expandedKeyword === kw.word && (
                      <div className="keyword-detail">
                        <p className="muted small">
                          Raw TF-IDF: {kw.raw_tfidf.toFixed(4)} · IDF: {kw.idf.toFixed(4)}
                        </p>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Top Sentences */}
          <div className="card" style={{ marginTop: "1rem" }}>
            <h3
              className="clickable"
              onClick={() => setShowSentences(!showSentences)}
            >
              Top Market Sentences ({insights.top_sentences.length}) {showSentences ? "▾" : "▸"}
            </h3>
            {showSentences && (
              <div className="sentence-list">
                {insights.top_sentences.map((s, i) => (
                  <div key={i} className="sentence-item">
                    <span className="phrase-score" style={{ color: sentimentColor(s.compound) }}>
                      {s.compound > 0 ? "+" : ""}{s.compound.toFixed(3)}
                    </span>
                    <span className="phrase-text">{s.phrase}</span>
                    <div className="sentence-meta">
                      {s.entities?.map((e, j) => (
                        <span key={j} className="badge badge-small">{e}</span>
                      ))}
                      {s.market_relevance > 0.3 && (
                        <span className="badge badge-small" style={{ background: "var(--accent)" }}>
                          MKT {s.market_relevance.toFixed(1)}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Keywords Tab (Grounded Keyword Pipeline)
// ---------------------------------------------------------------------------
function KeywordsTab() {
  const [result, setResult] = useState<KeywordPipelineResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [hours, setHours] = useState(24);
  const [expandedKw, setExpandedKw] = useState<string | null>(null);
  const [watchlist, setWatchlist] = useState<WatchlistItem[]>([]);
  const [newWatchword, setNewWatchword] = useState("");

  const loadWatchlist = useCallback(async () => {
    try {
      const res = await fetch(`${API}/watchlist`);
      setWatchlist(await res.json());
    } catch (e) { console.error(e); }
  }, []);

  useEffect(() => { loadWatchlist(); }, [loadWatchlist]);

  const analyze = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/keywords/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hours, limit: 200 }),
      });
      if (res.ok) setResult(await res.json());
    } catch (e) { console.error(e); }
    setLoading(false);
  };

  const addWatch = async () => {
    if (!newWatchword.trim()) return;
    await fetch(`${API}/watchlist`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keyword: newWatchword.trim() }),
    });
    setNewWatchword("");
    loadWatchlist();
  };

  const removeWatch = async (kw: string) => {
    await fetch(`${API}/watchlist`, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keyword: kw }),
    });
    loadWatchlist();
  };

  return (
    <div className="tab-content">
      <div className="controls-row">
        <label>
          Window:
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            <option value={1}>1h</option>
            <option value={6}>6h</option>
            <option value={24}>24h</option>
            <option value={72}>72h</option>
          </select>
        </label>
        <button onClick={analyze} disabled={loading}>
          {loading ? "Analyzing..." : "Run Keyword Pipeline"}
        </button>
      </div>

      {/* Watchlist */}
      <div className="card" style={{ marginBottom: "1rem" }}>
        <h3>Watchlist</h3>
        <div className="controls-row">
          <input
            type="text"
            placeholder="Add keyword..."
            value={newWatchword}
            onChange={(e) => setNewWatchword(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && addWatch()}
          />
          <button onClick={addWatch}>Add</button>
        </div>
        {watchlist.length > 0 && (
          <div className="watchlist-tags">
            {watchlist.map((w) => (
              <span key={w.id} className="badge" style={{ cursor: "pointer", marginRight: 4, marginBottom: 4 }}
                onClick={() => removeWatch(w.keyword)}>
                {w.keyword} ×
              </span>
            ))}
          </div>
        )}
      </div>

      {result && (
        <>
          <div className="insight-meta">
            {result.article_count} articles · {result.grounded_signals.length} grounded signals ·{" "}
            {result.stored_signals_count} stored · {result.corpus_stats.vocab_size} vocab terms
          </div>

          <div className="card">
            <h3>Grounded Keyword Signals</h3>
            <div className="keyword-signal-list">
              {result.grounded_signals.map((sig) => (
                <div key={sig.keyword} className="entity-item">
                  <div
                    className="entity-header clickable"
                    onClick={() => setExpandedKw(expandedKw === sig.keyword ? null : sig.keyword)}
                  >
                    <span className="entity-name">
                      {sig.keyword}
                      {sig.is_emerging && (
                        <span className="badge badge-small" style={{ background: "var(--accent)", marginLeft: 4 }}>
                          EMERGING{sig.spike_ratio != null ? ` ${sig.spike_ratio}×` : ""}
                        </span>
                      )}
                      {sig.watchlist && (
                        <span className="badge badge-small" style={{ background: "#8b5cf6", marginLeft: 4 }}>
                          WATCH
                        </span>
                      )}
                    </span>
                    <SentimentBar score={sig.grounded_score} />
                    <span className="muted small">
                      conf: {(sig.confidence * 100).toFixed(0)}% ·
                      {sig.source_count} src · {sig.phrase_count} phrases
                      {sig.entity_anchors.length > 0 && (
                        <> · ⚓ {sig.entity_anchors.join(", ")}</>
                      )}
                    </span>
                    <span className="expand-icon">{expandedKw === sig.keyword ? "▾" : "▸"}</span>
                  </div>

                  {expandedKw === sig.keyword && (
                    <div className="entity-phrases">
                      <div className="muted small" style={{ marginBottom: 8 }}>
                        Grounding: entity={sig.grounding.entity_anchored ? "✓" : "✗"} ·
                        agreement={( sig.grounding.cross_source_agreement * 100).toFixed(0)}% ·
                        credibility-weighted={sig.grounding.credibility_weighted ? "✓" : "✗"}
                      </div>
                      {sig.top_phrases.map((p, i) => (
                        <div key={i} className="phrase-item">
                          <span className="phrase-score" style={{ color: sentimentColor(p.sentiment_score) }}>
                            {p.sentiment_score > 0 ? "+" : ""}{p.sentiment_score.toFixed(3)}
                          </span>
                          <span className="phrase-text">{p.phrase}</span>
                          <span className="muted small">{p.source}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Signals Tab
// ---------------------------------------------------------------------------
function SignalsTab() {
  const [signals, setSignals] = useState<Signal[]>([]);
  const [_loading, setLoading] = useState(false);
  const [window, setWindow] = useState<number | null>(null);
  const [computing, setComputing] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const url = window ? `${API}/signals?window=${window}&limit=100` : `${API}/signals?limit=100`;
      const res = await fetch(url);
      const data = await res.json();
      setSignals(data.signals || []);
    } catch (e) { console.error(e); }
    setLoading(false);
  }, [window]);

  useEffect(() => { load(); }, [load]);

  const computeNew = async () => {
    setComputing(true);
    try {
      await fetch(`${API}/signals/compute`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hours: 24, limit: 500 }),
      });
      await load();
    } catch (e) { console.error(e); }
    setComputing(false);
  };

  return (
    <div className="tab-content">
      <div className="controls-row">
        <label>
          Window:
          <select value={window ?? ""} onChange={(e) => setWindow(e.target.value ? Number(e.target.value) : null)}>
            <option value="">All</option>
            <option value={1}>1h</option>
            <option value={6}>6h</option>
            <option value={24}>24h</option>
            <option value={72}>72h</option>
          </select>
        </label>
        <button onClick={computeNew} disabled={computing}>
          {computing ? "Computing..." : "Compute Signals"}
        </button>
        <button onClick={load}>Refresh</button>
      </div>

      {signals.length === 0 ? (
        <p className="muted">No signals. Click "Compute Signals" after processing some articles.</p>
      ) : (
        <div className="signals-table">
          <table>
            <thead>
              <tr>
                <th>Trend</th>
                <th>Entity / Keyword</th>
                <th>Type</th>
                <th>Score</th>
                <th>Weighted</th>
                <th>Std</th>
                <th>Articles</th>
                <th>Sources</th>
                <th>Window</th>
              </tr>
            </thead>
            <tbody>
              {signals.map((s) => (
                <tr key={s.id}>
                  <td style={{ color: trendColor(s.trend), fontWeight: 700 }}>
                    {trendIcon(s.trend)} {s.trend}
                  </td>
                  <td>{s.entity_name || s.keyword}</td>
                  <td>{s.entity_type ? typeBadge(s.entity_type) : "—"}</td>
                  <td style={{ color: sentimentColor(s.avg_score) }}>
                    {s.avg_score > 0 ? "+" : ""}{s.avg_score.toFixed(3)}
                  </td>
                  <td style={{ color: sentimentColor(s.weighted_score) }}>
                    {s.weighted_score > 0 ? "+" : ""}{s.weighted_score.toFixed(3)}
                  </td>
                  <td>{s.score_std.toFixed(3)}</td>
                  <td>{s.article_count}</td>
                  <td>{s.source_count}</td>
                  <td>{s.window_hours}h</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Articles Tab
// ---------------------------------------------------------------------------
function ArticlesTab() {
  const [articles, setArticles] = useState<Article[]>([]);
  const [_loading, setLoading] = useState(true);
  const [hours, setHours] = useState(24);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/articles?limit=100&hours=${hours}`);
      const data = await res.json();
      setArticles(data.articles || []);
    } catch (e) { console.error(e); }
    setLoading(false);
  }, [hours]);

  useEffect(() => { load(); }, [load]);

  return (
    <div className="tab-content">
      <div className="controls-row">
        <label>
          Window:
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
            <option value={6}>6h</option>
            <option value={24}>24h</option>
            <option value={72}>3d</option>
            <option value={168}>7d</option>
          </select>
        </label>
        <button onClick={load}>Refresh</button>
        <span className="muted">{articles.length} articles</span>
      </div>

      <div className="article-list">
        {articles.map((a) => (
          <div key={a.id} className="article-item card">
            <div className="article-header">
              <a href={a.url} target="_blank" rel="noopener noreferrer" className="article-title">
                {a.title || a.url}
              </a>
              <div className="article-meta">
                <span className="source-name">{a.source_name}</span>
                {credBadge(a.credibility)}
                <span className="badge badge-small">{a.category}</span>
                {a.processed_at && (
                  <span className="muted small">
                    {new Date(a.processed_at).toLocaleString()}
                  </span>
                )}
              </div>
            </div>
            {a.body && (
              <p className="article-excerpt">{a.body.slice(0, 300)}...</p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Sources Tab
// ---------------------------------------------------------------------------
function SourcesTab() {
  const [sources, setSources] = useState<Source[]>([]);
  const [_loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/sources`);
      setSources(await res.json());
    } catch (e) { console.error(e); }
    setLoading(false);
  }, []);

  useEffect(() => { load(); }, [load]);

  return (
    <div className="tab-content">
      <div className="controls-row">
        <button onClick={load}>Refresh</button>
        <span className="muted">{sources.length} sources</span>
      </div>

      <div className="sources-table">
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Category</th>
              <th>Credibility</th>
              <th>Frequency</th>
              <th>Articles</th>
              <th>Processed</th>
              <th>Failed</th>
              <th>Health</th>
              <th>Last Checked</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((s) => (
              <tr key={s.id}>
                <td>{s.name}</td>
                <td><span className="badge badge-small">{s.category}</span></td>
                <td>{credBadge(s.credibility)}</td>
                <td>{s.scrape_freq_min}m</td>
                <td>{s.article_count ?? 0}</td>
                <td>{s.processed_count ?? 0}</td>
                <td>{s.failed_count ?? 0}</td>
                <td>
                  {s.consecutive_failures > 0 ? (
                    <span style={{ color: "var(--red)" }}>
                      {s.consecutive_failures} failures
                    </span>
                  ) : (
                    <span style={{ color: "var(--green)" }}>OK</span>
                  )}
                </td>
                <td className="muted small">
                  {s.last_checked
                    ? new Date(s.last_checked).toLocaleString()
                    : "Never"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Knowledge Graph Tab
// ---------------------------------------------------------------------------
function KnowledgeTab() {
  const [graph, setGraph] = useState<KGGraph | null>(null);
  const [meta, setMeta] = useState<KGMeta | null>(null);
  const [selectedNode, setSelectedNode] = useState<KGNode | null>(null);
  const [search, setSearch] = useState("");
  const [filterType, setFilterType] = useState<string>("");
  const [filterRelation, setFilterRelation] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [showAddNode, setShowAddNode] = useState(false);
  const [showAddEdge, setShowAddEdge] = useState(false);
  const [newNode, setNewNode] = useState({ name: "", entity_type: "company", description: "" });
  const [newEdge, setNewEdge] = useState({ source_id: 0, target_id: 0, relation: "related_to", sentiment: 0, weight: 1.0 });

  const loadGraph = useCallback(async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams();
      if (filterType) params.set("entity_type", filterType);
      if (filterRelation) params.set("relation", filterRelation);
      const [graphRes, metaRes] = await Promise.all([
        fetch(`${API}/kg/graph?${params}`),
        fetch(`${API}/kg/meta`),
      ]);
      setGraph(await graphRes.json());
      setMeta(await metaRes.json());
    } catch (e) { console.error(e); }
    setLoading(false);
  }, [filterType, filterRelation]);

  useEffect(() => { loadGraph(); }, [loadGraph]);

  const loadNodeDetail = async (nodeId: number) => {
    try {
      const res = await fetch(`${API}/kg/nodes/${nodeId}`);
      if (res.ok) setSelectedNode(await res.json());
    } catch (e) { console.error(e); }
  };

  const addNode = async () => {
    if (!newNode.name.trim()) return;
    await fetch(`${API}/kg/nodes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(newNode),
    });
    setNewNode({ name: "", entity_type: "company", description: "" });
    setShowAddNode(false);
    loadGraph();
  };

  const addEdge = async () => {
    if (!newEdge.source_id || !newEdge.target_id) return;
    await fetch(`${API}/kg/edges`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(newEdge),
    });
    setNewEdge({ source_id: 0, target_id: 0, relation: "related_to", sentiment: 0, weight: 1.0 });
    setShowAddEdge(false);
    loadGraph();
  };

  const deleteNode = async (nodeId: number) => {
    await fetch(`${API}/kg/nodes/${nodeId}`, { method: "DELETE" });
    setSelectedNode(null);
    loadGraph();
  };

  const deleteEdge = async (edgeId: number) => {
    await fetch(`${API}/kg/edges/${edgeId}`, { method: "DELETE" });
    if (selectedNode) loadNodeDetail(selectedNode.id);
    loadGraph();
  };

  const seedGraph = async () => {
    await fetch(`${API}/kg/seed`, { method: "POST" });
    loadGraph();
  };

  const filteredNodes = graph?.nodes.filter((n) => {
    if (!search) return true;
    const q = search.toLowerCase();
    return n.name.toLowerCase().includes(q) ||
      (n.canonical_name || "").toLowerCase().includes(q);
  }) ?? [];

  const relationColors: Record<string, string> = {
    product_of: "#3b82f6",
    competitor_of: "#ef4444",
    sector_member: "#8b5cf6",
    subsidiary_of: "#f59e0b",
    ticker_of: "#10b981",
    backed_by: "#6366f1",
    correlates_with: "#22c55e",
    inversely_correlated: "#f97316",
    benefits_from: "#14b8a6",
    related_to: "#6b7280",
  };

  const RELATION_GROUPS = {
    "Structural": ["product_of", "subsidiary_of", "sector_member", "ticker_of", "backed_by"],
    "Market": ["correlates_with", "inversely_correlated", "benefits_from", "competitor_of"],
    "Other": ["related_to"],
  };

  const relationBadge = (rel: string) => (
    <span className="badge badge-small" style={{
      background: relationColors[rel] || "#6b7280",
    }}>{rel}</span>
  );

  const sentimentIndicator = (val: number) => {
    if (val > 0.1) return <span className="kg-sent kg-sent-pos" title={`+${val.toFixed(2)}`}>▲ +{val.toFixed(1)}</span>;
    if (val < -0.1) return <span className="kg-sent kg-sent-neg" title={val.toFixed(2)}>▼ {val.toFixed(1)}</span>;
    return <span className="kg-sent kg-sent-neu" title={val.toFixed(2)}>● 0</span>;
  };

  return (
    <div className="tab-content">
      <div className="controls-row">
        <input
          type="text"
          placeholder="Search entities..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          style={{ minWidth: 180 }}
        />
        <label>
          Type:
          <select value={filterType} onChange={(e) => setFilterType(e.target.value)}>
            <option value="">All</option>
            {meta?.entity_types.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </label>
        <label>
          Relation:
          <select value={filterRelation} onChange={(e) => setFilterRelation(e.target.value)}>
            <option value="">All</option>
            {meta?.relations.map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
        </label>
        <button onClick={loadGraph} disabled={loading}>Refresh</button>
        <button onClick={seedGraph}>Re-seed</button>
        <button onClick={() => setShowAddNode(!showAddNode)}>
          {showAddNode ? "Cancel" : "+ Node"}
        </button>
        <button onClick={() => setShowAddEdge(!showAddEdge)}>
          {showAddEdge ? "Cancel" : "+ Edge"}
        </button>
      </div>

      {/* Add Node form */}
      {showAddNode && (
        <div className="card kg-form">
          <h4>Add Node</h4>
          <div className="controls-row">
            <input
              type="text" placeholder="Name"
              value={newNode.name}
              onChange={(e) => setNewNode({ ...newNode, name: e.target.value })}
            />
            <select
              value={newNode.entity_type}
              onChange={(e) => setNewNode({ ...newNode, entity_type: e.target.value })}
            >
              {["company", "sector", "commodity", "currency", "index", "person", "country", "crypto", "unknown"].map(
                (t) => <option key={t} value={t}>{t}</option>
              )}
            </select>
            <input
              type="text" placeholder="Description (optional)"
              value={newNode.description}
              onChange={(e) => setNewNode({ ...newNode, description: e.target.value })}
            />
            <button onClick={addNode}>Create</button>
          </div>
        </div>
      )}

      {/* Add Edge form */}
      {showAddEdge && graph && (
        <div className="card kg-form">
          <h4>Add Relationship</h4>
          <div className="kg-edge-form-grid">
            <div className="kg-edge-form-row">
              <select
                value={newEdge.source_id}
                onChange={(e) => setNewEdge({ ...newEdge, source_id: Number(e.target.value) })}
              >
                <option value={0}>Source entity...</option>
                {graph.nodes.map((n) => <option key={n.id} value={n.id}>{n.name} ({n.entity_type})</option>)}
              </select>
              <span className="kg-arrow">→</span>
              <select
                value={newEdge.target_id}
                onChange={(e) => setNewEdge({ ...newEdge, target_id: Number(e.target.value) })}
              >
                <option value={0}>Target entity...</option>
                {graph.nodes.map((n) => <option key={n.id} value={n.id}>{n.name} ({n.entity_type})</option>)}
              </select>
            </div>
            <div className="kg-edge-form-row">
              <select
                value={newEdge.relation}
                onChange={(e) => setNewEdge({ ...newEdge, relation: e.target.value })}
              >
                {Object.entries(RELATION_GROUPS).map(([group, rels]) => (
                  <optgroup key={group} label={group}>
                    {rels.map((r) => <option key={r} value={r}>{r}</option>)}
                  </optgroup>
                ))}
              </select>
              <div className="kg-sentiment-control">
                <label className="kg-slider-label">
                  Sentiment: {sentimentIndicator(newEdge.sentiment)}
                </label>
                <input
                  type="range" min={-1} max={1} step={0.1}
                  value={newEdge.sentiment}
                  onChange={(e) => setNewEdge({ ...newEdge, sentiment: Number(e.target.value) })}
                  className="kg-sentiment-slider"
                />
                <div className="kg-slider-labels">
                  <span>−1 hurts</span>
                  <span>0 neutral</span>
                  <span>+1 helps</span>
                </div>
              </div>
              <button onClick={addEdge}>Create</button>
            </div>
          </div>
        </div>
      )}

      {graph && (
        <div className="insight-meta">
          {graph.nodes.length} nodes · {graph.edges.length} edges
          {meta && <> · {meta.entity_types.length} types · {meta.relations.length} relation types</>}
        </div>
      )}

      <div className="kg-layout">
        {/* Node list */}
        <div className="card kg-node-panel">
          <h3>Entities ({filteredNodes.length})</h3>
          <div className="entity-list">
            {filteredNodes.map((n) => (
              <div key={n.id} className="entity-item">
                <div
                  className={`entity-header clickable ${selectedNode?.id === n.id ? "kg-selected" : ""}`}
                  onClick={() => loadNodeDetail(n.id)}
                >
                  <span className="entity-name">{n.name}</span>
                  {typeBadge(n.entity_type)}
                  <span className="muted small">{n.edge_count ?? 0} edges</span>
                  <span className="badge badge-small" style={{
                    background: n.source === "manual" ? "var(--accent)" : "var(--bg-3)",
                  }}>{n.source}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Detail panel */}
        <div className="card kg-detail-panel">
          {selectedNode ? (
            <>
              <div className="kg-detail-header">
                <h3>{selectedNode.name}</h3>
                {typeBadge(selectedNode.entity_type)}
                <button
                  className="kg-delete-btn"
                  onClick={() => deleteNode(selectedNode.id)}
                >Delete</button>
              </div>
              {selectedNode.description && (
                <p className="muted">{selectedNode.description}</p>
              )}
              {selectedNode.aliases && selectedNode.aliases.length > 0 && (
                <div className="kg-aliases">
                  <span className="muted small">Aliases: </span>
                  {selectedNode.aliases.map((a, i) => (
                    <span key={i} className="badge badge-small" style={{ marginRight: 4 }}>{a}</span>
                  ))}
                </div>
              )}

              {/* Outgoing edges */}
              {selectedNode.edges_out && selectedNode.edges_out.length > 0 && (
                <div className="kg-edges-section">
                  <h4>Outgoing ({selectedNode.edges_out.length})</h4>
                  {selectedNode.edges_out.map((e) => (
                    <div key={e.id} className="kg-edge-row">
                      {relationBadge(e.relation)}
                      {sentimentIndicator(e.sentiment)}
                      <span
                        className="kg-edge-target clickable"
                        onClick={() => loadNodeDetail(e.target_id)}
                      >
                        {e.target_name}
                      </span>
                      {e.target_type && typeBadge(e.target_type)}
                      <button
                        className="kg-edge-delete"
                        onClick={() => deleteEdge(e.id)}
                      >×</button>
                    </div>
                  ))}
                </div>
              )}

              {/* Incoming edges */}
              {selectedNode.edges_in && selectedNode.edges_in.length > 0 && (
                <div className="kg-edges-section">
                  <h4>Incoming ({selectedNode.edges_in.length})</h4>
                  {selectedNode.edges_in.map((e) => (
                    <div key={e.id} className="kg-edge-row">
                      <span
                        className="kg-edge-target clickable"
                        onClick={() => loadNodeDetail(e.source_id)}
                      >
                        {e.source_name}
                      </span>
                      {e.source_type && typeBadge(e.source_type)}
                      {relationBadge(e.relation)}
                      {sentimentIndicator(e.sentiment)}
                      <button
                        className="kg-edge-delete"
                        onClick={() => deleteEdge(e.id)}
                      >×</button>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : (
            <p className="muted">Select an entity to view its relationships.</p>
          )}
        </div>
      </div>

      {/* Cross-Impact Matrix */}
      {graph && graph.edges.length > 0 && (() => {
        // Build matrix from edges that have nonzero sentiment
        const sentEdges = graph.edges.filter((e) => Math.abs(e.sentiment) > 0.05);
        // Collect unique node IDs involved
        const nodeIds = new Set<number>();
        sentEdges.forEach((e) => { nodeIds.add(e.source_id); nodeIds.add(e.target_id); });
        const matrixNodes = graph.nodes
          .filter((n) => nodeIds.has(n.id))
          .sort((a, b) => a.name.localeCompare(b.name));
        // Build lookup: (source_id, target_id) -> sentiment
        const lookup = new Map<string, { sentiment: number; relation: string }>();
        sentEdges.forEach((e) => {
          lookup.set(`${e.source_id}:${e.target_id}`, { sentiment: e.sentiment, relation: e.relation });
        });

        if (matrixNodes.length < 2) return null;

        return (
          <div className="card" style={{ marginTop: "1rem" }}>
            <h3>Cross-Impact Matrix</h3>
            <p className="muted small">How entities influence each other. Green = positive correlation, Red = negative.</p>
            <div className="kg-matrix-wrap">
              <table className="kg-matrix">
                <thead>
                  <tr>
                    <th className="kg-matrix-corner">When ↓ rises…</th>
                    {matrixNodes.map((n) => (
                      <th key={n.id} className="kg-matrix-col-header">
                        <span className="kg-matrix-col-text">{n.name}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {matrixNodes.map((row) => (
                    <tr key={row.id}>
                      <td className="kg-matrix-row-header clickable" onClick={() => loadNodeDetail(row.id)}>
                        {row.name}
                        <span className="badge badge-small" style={{ marginLeft: 4, fontSize: "0.6rem" }}>{row.entity_type}</span>
                      </td>
                      {matrixNodes.map((col) => {
                        if (row.id === col.id) return <td key={col.id} className="kg-matrix-self">—</td>;
                        const cell = lookup.get(`${row.id}:${col.id}`);
                        if (!cell) return <td key={col.id} className="kg-matrix-empty"></td>;
                        const bg = cell.sentiment > 0
                          ? `rgba(34,197,94,${Math.abs(cell.sentiment) * 0.5})`
                          : `rgba(239,68,68,${Math.abs(cell.sentiment) * 0.5})`;
                        return (
                          <td key={col.id} className="kg-matrix-cell" style={{ background: bg }}
                            title={`${row.name} → ${col.name}: ${cell.relation} (${cell.sentiment > 0 ? "+" : ""}${cell.sentiment.toFixed(1)})`}
                          >
                            {cell.sentiment > 0 ? "+" : ""}{cell.sentiment.toFixed(1)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        );
      })()}

      {/* Edge table */}
      {graph && graph.edges.length > 0 && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h3>All Relationships ({graph.edges.length})</h3>
          <div className="signals-table">
            <table>
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Relation</th>
                  <th>Sentiment</th>
                  <th>Target</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {graph.edges.map((e) => (
                  <tr key={e.id}>
                    <td
                      className="clickable"
                      onClick={() => loadNodeDetail(e.source_id)}
                    >
                      {e.source_name}
                      {e.source_type && <> {typeBadge(e.source_type)}</>}
                    </td>
                    <td>{relationBadge(e.relation)}</td>
                    <td>{sentimentIndicator(e.sentiment)}</td>
                    <td
                      className="clickable"
                      onClick={() => loadNodeDetail(e.target_id)}
                    >
                      {e.target_name}
                      {e.target_type && <> {typeBadge(e.target_type)}</>}
                    </td>
                    <td>
                      <button
                        className="kg-edge-delete"
                        onClick={() => deleteEdge(e.id)}
                      >×</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------
export default function App() {
  const [tab, setTab] = useState<Tab>("dashboard");

  return (
    <div className="app">
      <header className="app-header">
        <h1 className="app-title">Elyot</h1>
        <span className="app-subtitle">Market Sentiment Engine</span>
        <nav className="tabs">
          {(["dashboard", "keywords", "insights", "signals", "articles", "sources", "knowledge"] as Tab[]).map((t) => (
            <button
              key={t}
              className={`tab-btn ${tab === t ? "active" : ""}`}
              onClick={() => setTab(t)}
            >
              {t.charAt(0).toUpperCase() + t.slice(1)}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {tab === "dashboard" && <DashboardTab />}
        {tab === "keywords" && <KeywordsTab />}
        {tab === "insights" && <InsightsTab />}
        {tab === "signals" && <SignalsTab />}
        {tab === "articles" && <ArticlesTab />}
        {tab === "sources" && <SourcesTab />}
        {tab === "knowledge" && <KnowledgeTab />}
      </main>
    </div>
  );
}
