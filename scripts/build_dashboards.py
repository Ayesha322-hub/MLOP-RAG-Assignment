"""Generates the provisioned Grafana dashboards (JSON) from a compact definition.

    python scripts/build_dashboards.py

Keeping the dashboards as code makes them reviewable and avoids hand-editing
thousands of lines of JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "infra" / "grafana" / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}

_id = 0


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def row(title: str, y: int) -> dict:
    return {"type": "row", "title": title, "id": _next_id(), "collapsed": False, "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []}


def ts(title, targets, x, y, w=8, h=8, unit="short", desc="", stack=False, ds=PROM):
    return {
        "type": "timeseries",
        "title": title,
        "description": desc,
        "id": _next_id(),
        "datasource": ds,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {"lineWidth": 2, "fillOpacity": 10, "stacking": {"mode": "normal" if stack else "none"}},
            },
            "overrides": [],
        },
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
        "targets": [{"refId": chr(65 + i), "expr": expr, "legendFormat": legend, "datasource": ds} for i, (expr, legend) in enumerate(targets)],
    }


def stat(title, expr, x, y, w=4, h=4, unit="short", decimals=2, desc="", thresholds=None):
    steps = thresholds or [{"color": "green", "value": None}]
    return {
        "type": "stat",
        "title": title,
        "description": desc,
        "id": _next_id(),
        "datasource": PROM,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals, "thresholds": {"mode": "absolute", "steps": steps}}, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "area"},
        "targets": [{"refId": "A", "expr": expr, "datasource": PROM}],
    }


def logs(title, expr, x, y, w=24, h=12):
    return {
        "type": "logs",
        "title": title,
        "id": _next_id(),
        "datasource": LOKI,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": True},
        "targets": [{"refId": "A", "expr": expr, "datasource": LOKI}],
    }


def dashboard(uid, title, panels, templating=None, refresh="10s") -> dict:
    return {
        "uid": uid,
        "title": title,
        "tags": ["ragops"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": refresh,
        "time": {"from": "now-30m", "to": "now"},
        "templating": {"list": templating or []},
        "panels": panels,
    }


QUERY_RATE = 'sum(rate(rag_http_requests_total{service="gateway",endpoint="/query"}[1m]))'
ERR_RATIO = (
    'sum(rate(rag_http_requests_total{service="gateway",endpoint="/query",status=~"5.."}[1m]))'
    ' / clamp_min(sum(rate(rag_http_requests_total{service="gateway",endpoint="/query"}[1m])), 1e-9)'
)
E2E = 'histogram_quantile({q}, sum by (le) (rate(rag_stage_duration_seconds_bucket{{stage="end_to_end"}}[1m])))'
CADV = '{container_label_com_docker_compose_project="ragops", container_label_com_docker_compose_service!=""}'


def overview() -> dict:
    p = []
    y = 0
    p.append(row("Traffic and errors", y)); y += 1
    p += [
        stat("Throughput (queries/s)", QUERY_RATE, 0, y, unit="reqps"),
        stat("Error rate", ERR_RATIO, 4, y, unit="percentunit", thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.01}, {"color": "red", "value": 0.05}]),
        stat("P95 latency", E2E.format(q=0.95), 8, y, unit="s", thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 5}, {"color": "red", "value": 8}]),
        stat("LLM cost (total, USD)", "sum(rag_llm_cost_usd_total)", 12, y, unit="currencyUSD", decimals=4),
        stat("Vectors in Qdrant", "max(collections_vector_total)", 16, y, decimals=0, desc="Highest vector count reported by a node (shards are spread over nodes)"),
        stat("Healthy replicas", 'count(up{job=~"gateway|retrieval|generation|embedding"} == 1)', 20, y, decimals=0),
    ]
    y += 4
    p += [
        ts("Request throughput", [(QUERY_RATE, "queries/s"), ('sum by (service) (rate(rag_http_requests_total[1m]))', "{{service}}")], 0, y, unit="reqps"),
        ts("Error rate", [(ERR_RATIO, "gateway 5xx ratio"), ('sum by (service) (rate(rag_http_requests_total{status=~"5.."}[1m]))', "{{service}} 5xx/s")], 8, y, unit="percentunit"),
        ts("Query outcomes", [("sum by (outcome) (rate(rag_queries_total[1m]))", "{{outcome}}")], 16, y, unit="reqps", stack=True),
    ]
    y += 8
    p.append(row("Latency", y)); y += 1
    p += [
        ts("End-to-end latency P50 / P95 / P99", [(E2E.format(q=0.5), "P50"), (E2E.format(q=0.95), "P95"), (E2E.format(q=0.99), "P99")], 0, y, unit="s"),
        ts("P95 latency per stage", [("histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_duration_seconds_bucket[1m])))", "{{stage}}")], 8, y, unit="s",
           desc="embedding, qdrant_search, rerank, llm and end_to_end"),
        ts("P95 latency per service (HTTP)", [('histogram_quantile(0.95, sum by (le, service) (rate(rag_http_request_duration_seconds_bucket{endpoint!="/metrics"}[1m])))', "{{service}}")], 16, y, unit="s"),
    ]
    y += 8
    p.append(row("LLM usage, cost and limits", y)); y += 1
    p += [
        ts("Tokens per minute", [("sum by (type) (rate(rag_llm_tokens_total[2m])) * 60", "{{type}}")], 0, y),
        ts("Estimated cost (USD per hour)", [("sum by (model) (rate(rag_llm_cost_usd_total[5m])) * 3600", "{{model}}")], 8, y, unit="currencyUSD"),
        ts("LLM errors and retries", [("sum by (reason) (rate(rag_llm_errors_total[2m]))", "error: {{reason}}"), ("sum(rate(rag_llm_retries_total[2m]))", "retries")], 16, y, unit="ops"),
    ]
    y += 8
    p += [
        ts("Provider rate limits (from response headers)", [("max by (kind) (rag_llm_rate_limit)", "{{kind}}")], 0, y, w=12,
           desc="x-ratelimit-* headers returned by the Groq API: documents the external limits"),
        ts("Abstentions by reason", [("sum by (reason) (rate(rag_abstentions_total[2m]))", "{{reason}}")], 12, y, w=12, unit="ops", stack=True),
    ]
    y += 8
    p.append(row("Retrieval, cache and Qdrant", y)); y += 1
    p += [
        ts("Top retrieval score (median, P10)", [("histogram_quantile(0.5, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))", "median"),
                                                 ("histogram_quantile(0.1, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))", "P10")], 0, y, w=6),
        ts("Chunks retrieved per query (avg)", [("sum(rate(rag_retrieved_chunks_sum[5m])) / clamp_min(sum(rate(rag_retrieved_chunks_count[5m])), 1e-9)", "avg")], 6, y, w=6),
        ts("Cache hit ratio", [('sum by (cache) (rate(rag_cache_events_total{result="hit"}[5m])) / clamp_min(sum by (cache) (rate(rag_cache_events_total{result=~"hit|miss"}[5m])), 1e-9)', "{{cache}}")], 12, y, w=6, unit="percentunit"),
        ts("Qdrant node failovers", [("sum by (node, operation) (rate(rag_qdrant_errors_total[2m]))", "{{node}} {{operation}}")], 18, y, w=6, unit="ops"),
    ]
    y += 8
    p += [
        ts("Qdrant vectors per node", [("collections_vector_total", "{{instance}}")], 0, y),
        ts("Qdrant query latency (avg, per node)", [('rest_responses_avg_duration_seconds{endpoint=~".*points/(query|search)"}', "{{instance}}")], 8, y, unit="s"),
        ts("Qdrant resident memory", [("memory_resident_bytes", "{{instance}}")], 16, y, unit="bytes"),
    ]
    y += 8
    p.append(row("Offline ingestion", y)); y += 1
    p += [
        ts("Ingestion throughput", [("sum(rate(rag_ingest_chunks_indexed_total[1m]))", "chunks/s"), ('sum(rate(rag_ingest_documents_total{status="done"}[5m]))', "documents/s")], 0, y),
        ts("Documents by status", [("sum by (status) (increase(rag_ingest_documents_total[10m]))", "{{status}}")], 8, y, stack=True),
        ts("Queue length and pages parsed", [("max(rag_ingest_queue_length)", "queue length"), ("sum by (method) (rate(rag_ingest_pages_total[5m])) * 60", "pages/min ({{method}})")], 16, y),
    ]
    y += 8
    p.append(row("Resources (cAdvisor)", y)); y += 1
    p += [
        ts("CPU per service (cores)", [(f"sum by (container_label_com_docker_compose_service) (rate(container_cpu_usage_seconds_total{CADV}[1m]))", "{{container_label_com_docker_compose_service}}")], 0, y, w=12),
        ts("Memory per service", [(f"sum by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{CADV})", "{{container_label_com_docker_compose_service}}")], 12, y, w=12, unit="bytes"),
    ]
    y += 8
    p += [
        ts("Replicas up per service", [('count by (job) (up{job=~"gateway|retrieval|generation|embedding|ingestion-worker|qdrant"} == 1)', "{{job}}")], 0, y, w=12),
        ts("In-flight requests per service", [("sum by (service) (rag_http_inflight_requests)", "{{service}}")], 12, y, w=12),
    ]
    return dashboard("ragops-overview", "RAGOps - Overview", p)


def logs_dashboard() -> dict:
    templating = [
        {"type": "textbox", "name": "request_id", "label": "Request ID", "query": "", "current": {"value": ""}},
        {"type": "textbox", "name": "search", "label": "Contains", "query": "", "current": {"value": ""}},
        {
            "type": "custom",
            "name": "service",
            "label": "Service",
            "query": "gateway,retrieval,generation,embedding,ingestion-api,ingestion-worker,lb",
            "multi": True,
            "includeAll": True,
            "current": {"text": "All", "value": "$__all"},
            "allValue": ".+",
        },
    ]
    p = [
        ts("Errors per service (from logs)", [('sum by (service) (count_over_time({service=~"$service"} | json | level="error" [1m]))', "{{service}}")], 0, 0, w=12, ds=LOKI),
        ts("Log lines per service", [('sum by (service) (count_over_time({service=~"$service"} [1m]))', "{{service}}")], 12, 0, w=12, ds=LOKI),
        logs("Follow one request across services (set Request ID)", '{service=~".+"} | json | request_id="$request_id"', 0, 8, h=10),
        logs("All service logs", '{service=~"$service"} |= "$search"', 0, 18, h=14),
        logs("Errors and LLM/ingestion failures", '{service=~"$service"} | json | level=~"error|warning"', 0, 32, h=10),
    ]
    return dashboard("ragops-logs", "RAGOps - Logs (Loki)", p, templating=templating, refresh="30s")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, board in (("rag-overview.json", overview()), ("rag-logs.json", logs_dashboard())):
        (OUT / name).write_text(json.dumps(board, indent=2), encoding="utf-8")
        print("wrote", OUT / name, len(board["panels"]), "panels")
