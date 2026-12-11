"""Prometheus metrics shared by all services.

Metric names are identical across services and distinguished by the
``service`` label, so one Grafana dashboard covers the whole system.
Each container runs a single process, so the default registry is safe;
replicas are scraped one by one through DNS service discovery.
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 30, 60)

HTTP_REQUESTS = Counter(
    "rag_http_requests_total",
    "HTTP requests handled, by service, endpoint and status code",
    ["service", "endpoint", "method", "status"],
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request processing time",
    ["service", "endpoint"],
    buckets=LATENCY_BUCKETS,
)
HTTP_INFLIGHT = Gauge(
    "rag_http_inflight_requests",
    "Requests currently being processed",
    ["service"],
)

# Per-stage latency of the online pipeline (measured where the work happens)
STAGE_LATENCY = Histogram(
    "rag_stage_duration_seconds",
    "Processing time per pipeline stage",
    ["stage"],  # embedding | retrieval | rerank | llm | end_to_end | qdrant_search
    buckets=LATENCY_BUCKETS,
)

# Query-level outcomes (gateway)
QUERIES = Counter("rag_queries_total", "Queries answered by the gateway", ["outcome"])  # answered | abstained | error | rejected
ABSTENTIONS = Counter("rag_abstentions_total", "Abstained answers", ["reason"])
CACHE_EVENTS = Counter("rag_cache_events_total", "Cache hits and misses", ["cache", "result"])

# Retrieval statistics
RETRIEVED_CHUNKS = Histogram(
    "rag_retrieved_chunks", "Chunks returned per retrieval", buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20, 30)
)
RETRIEVAL_TOP_SCORE = Histogram(
    "rag_retrieval_top_score",
    "Similarity score of the best retrieved chunk",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
)
QDRANT_ERRORS = Counter("rag_qdrant_errors_total", "Failed Qdrant calls", ["node", "operation"])

# LLM usage and cost
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens consumed", ["model", "type"])  # type: input | output
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated LLM API cost in USD", ["model"])
LLM_ERRORS = Counter("rag_llm_errors_total", "LLM API failures", ["model", "reason"])
LLM_RETRIES = Counter("rag_llm_retries_total", "LLM API retry attempts", ["model"])
LLM_RATE_LIMIT = Gauge(
    "rag_llm_rate_limit",
    "Rate limits reported by the LLM provider in its response headers",
    ["model", "kind"],  # limit_requests | remaining_requests | limit_tokens | remaining_tokens
)

# Embedding
EMBEDDED_TEXTS = Counter("rag_embedded_texts_total", "Texts embedded", ["kind"])  # query | passage

# Offline pipeline
INGEST_DOCS = Counter("rag_ingest_documents_total", "Documents processed by ingestion", ["status"])
INGEST_CHUNKS = Counter("rag_ingest_chunks_indexed_total", "Chunks indexed into Qdrant", ["collection"])
INGEST_PAGES = Counter("rag_ingest_pages_total", "Pages parsed", ["method"])  # text | ocr
INGEST_DURATION = Histogram(
    "rag_ingest_document_duration_seconds",
    "Time to ingest one document end to end",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600),
)
INGEST_QUEUE = Gauge("rag_ingest_queue_length", "Jobs waiting in the ingestion queue")
