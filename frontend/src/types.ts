export interface Source {
  id: number;
  name: string;
  feed_url: string;
  scrape_freq_min: number;
  rss_paywall: number;
  credibility: "high" | "medium" | "low";
  category: string;
  consecutive_failures: number;
  last_checked: string | null;
  article_count?: number;
  processed_count?: number;
  failed_count?: number;
}

export interface Article {
  id: number;
  source_id: number;
  url: string;
  title: string | null;
  body: string | null;
  status: string;
  source_name: string;
  credibility: string;
  category: string;
  published_at: string | null;
  processed_at: string | null;
  ingested_at: string;
}

export interface Keyword {
  word: string;
  tfidf_score: number;
  raw_tfidf: number;
  df: number;
  df_pct: number;
  idf: number;
  market_relevance: number;
}

export interface EntitySentiment {
  entity: string;
  type: string;
  avg_sentiment: number;
  mention_count: number;
  label: "positive" | "negative" | "neutral";
  phrases: ScoredPhrase[];
}

export interface ScoredPhrase {
  phrase: string;
  compound: number;
  label: "positive" | "negative" | "neutral" | "mixed";
  market_relevance: number;
  entities?: string[];
}

export interface InsightsResponse {
  keywords: Keyword[];
  entities: EntitySentiment[];
  top_sentences: ScoredPhrase[];
  corpus_stats: { n_docs: number; vocab_size: number };
  article_count: number;
  source_count: number;
  sources_analyzed: string[];
  steps?: Record<string, unknown>;
}

export interface Signal {
  id: number;
  entity_id: number | null;
  keyword: string | null;
  entity_name: string | null;
  entity_type: string | null;
  window_hours: number;
  article_count: number;
  source_count: number;
  avg_score: number;
  weighted_score: number;
  score_std: number;
  trend: "rising" | "falling" | "stable" | "new";
  top_phrases: { sentence: string; compound: number }[] | null;
  computed_at: string;
}

export interface ArticleStats {
  total: number;
  pending: number;
  processing: number;
  processed: number;
  failed: number;
}

export interface Entity {
  id: number;
  name: string;
  entity_type: string;
  canonical_name: string | null;
  article_count: number;
  avg_sentiment: number | null;
}

export interface GroundedKeywordSignal {
  keyword: string;
  grounded_score: number;
  raw_avg_score: number;
  confidence: number;
  source_count: number;
  phrase_count: number;
  entity_anchors: string[];
  is_emerging: boolean;
  spike_ratio: number | null;
  sentiment_label: "positive" | "negative" | "neutral";
  market_relevance: number;
  tfidf_score: number;
  watchlist: boolean;
  top_phrases: {
    phrase: string;
    source: string;
    url: string;
    sentiment_score: number;
    sentiment_label: string;
  }[];
  grounding: {
    entity_anchored: boolean;
    cross_source_agreement: number;
    credibility_weighted: boolean;
  };
}

// ---------------------------------------------------------------------------
// Knowledge Graph
// ---------------------------------------------------------------------------

export interface KGNode {
  id: number;
  name: string;
  entity_type: string;
  canonical_name: string | null;
  description: string | null;
  properties: Record<string, unknown> | null;
  source: string;
  edge_count?: number;
  created_at: string;
  updated_at: string;
  aliases?: string[];
  edges_out?: KGEdge[];
  edges_in?: KGEdge[];
}

export interface KGEdge {
  id: number;
  source_id: number;
  target_id: number;
  source_name?: string;
  source_type?: string;
  target_name?: string;
  target_type?: string;
  relation: string;
  sentiment: number;
  weight: number;
  properties: Record<string, unknown> | null;
  evidence: string[] | null;
  created_at: string;
}

export interface KGGraph {
  nodes: KGNode[];
  edges: KGEdge[];
}

export interface KGMeta {
  relations: string[];
  entity_types: string[];
}

export interface KeywordPipelineResponse {
  grounded_signals: GroundedKeywordSignal[];
  keywords: Keyword[];
  corpus_stats: { n_docs: number; vocab_size: number };
  stored_signals_count: number;
  article_count: number;
}

export interface WatchlistItem {
  id: number;
  keyword: string;
  priority: number;
  added_at: string;
}
