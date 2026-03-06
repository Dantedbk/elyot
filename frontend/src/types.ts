export interface Sources {
  high_credibility: string[]
  medium_credibility: string[]
  low_credibility: string[]
}

export interface Article {
  title: string
  url: string
  text: string
  source: string | null
  credibility: 'high' | 'medium' | 'low' | null
}

export interface ScrapeResponse {
  articles: Article[]
}

export interface PipelineConfig {
  scrape: {
    timeout_per_url: number
    concurrency_max: number
    whitelist_search_size: number
    whitelist_scrape_candidates: number
    retries: number
    domain_cooldown_s: number
  }
  rss: {
    scheduler_interval_minutes: number
    process_default_limit: number
    worker_scrape_timeout: number
    worker_browser_timeout_ms: number
  }
  llm: {
    enable_llm_representation: boolean
    gemini_model: string
    openai_model: string
    embedding_model: string
    embedding_service_used: boolean
  }
}

export interface Feed {
  id: number
  name: string
  feed_url: string
  scrape_frequency_minutes: number
  rss_paywall: number
  credibility: string | null
  last_checked: string | null
  created_at?: string
  article_count_7d?: number
}

export interface IngestedItem {
  id: number
  data_source_id: number
  item_id_from_source: string
  url_to_original: string
  display_title: string | null
  published_at: string | null
  status: string
  content_body_text: string | null
  processed_at: string | null
  ingested_at: string
  fail_reason: string | null
}

export interface QueueResponse {
  size: number
}

export interface IngestResponse {
  ingested: number
  enqueued: number
}

export interface ProcessResponse {
  enqueued: number
}

export interface Report {
  id: number
  title: string
  content: string
  total_articles: number
  total_sources: number
  used_articles: number
  used_sources: number
  tldr: string | null
  clustering_params?: unknown
  model_author: string | null
  created_at: string
  slug?: string
}

export interface EventsResponse {
  sources: { id: number; name: string }[]
  events: Array<{
    id: number
    sourceId: number
    url: string
    title: string | null
    publishDate: string | null
    contentFileKey: null
    embedding: number[] | null
    createdAt: string
  }>
  dateRange: { startDate: string; endDate: string }
}
