# RAGOps: Scalable RAG for Insurance Policy Q&A

A production-oriented Retrieval-Augmented Generation system that answers questions about
**coverage, exclusions, eligibility and claim procedures** in the UBL Insurers policy wordings
(Motor, Home, Personal Accident, Domestic Air Travel, International Air Travel).

The focus is the operations side: independently deployable offline and online pipelines,
horizontally scaled services behind a load balancer, a sharded and replicated Qdrant cluster,
metrics, centralized logs and alerts, automated Ragas evaluation, load tests and fault injection.

![Architecture](docs/architecture.png)

| Component | Technology |
|---|---|
| Vector database | Qdrant 1.13, 3-node cluster, 3 shards x replication factor 2 |
| Embedding model | `BAAI/bge-small-en-v1.5` (open source, 384-d) via fastembed / ONNX Runtime, CPU |
| LLM | Groq API (OpenAI-compatible), model configurable (`GROQ_MODEL`) |
| APIs | FastAPI (gateway, retrieval, generation, embedding, ingestion) |
| Load balancing | nginx (least_conn, DNS-based replica discovery, passive health checks) |
| Queue / cache | Redis (ingestion queue, job state, document registry, embedding + answer cache) |
| OCR | Tesseract 5 + Poppler (Home, Motor and Personal Accident wordings are scans) |
| Containers | Docker / Docker Compose (`docker compose up --build -d`) |
| Monitoring | Prometheus + Alertmanager + Grafana, cAdvisor, redis-exporter |
| Logging | Structured JSON logs -> Grafana Alloy -> Loki |
| Load testing | Locust |
| Evaluation | Ragas 0.2 (Groq judge), abstention scoring, experiment matrix |

---

## 1. Repository layout

```
docker-compose.yml               core system (includes the monitoring file)
docker-compose.monitoring.yml    Prometheus, Alertmanager, Grafana, Loki, Alloy, cAdvisor (deployable alone)
libs/ragcommon/                  shared: config, JSON logging, metrics, request IDs, retrying HTTP client
services/
  gateway/       POST /query, POST /retrieve: orchestration, abstention, backpressure, answer cache
  retrieval/     query embedding (cached) -> Qdrant top-k (node failover) -> optional rerank
  generation/    grounded prompt -> Groq (bounded retries) -> answer + citations, tokens, cost; mock mode
  embedding/     bge-small-en-v1.5 embeddings for passages and queries
  ingestion/     ingestion API + queue workers: OCR, cleaning, chunking, indexing, dedup, versioning
infra/           nginx, Prometheus (+alerts), Alertmanager, Loki, Alloy, Grafana provisioning + dashboards
eval/            evaluation set, run_eval.py (Ragas), experiments.py, calibrate_threshold.py, quality gate
loadtest/        locustfile.py, run_load_tests.py (1/2/4 replicas x 1-100 users), plot_results.py
scripts/         ingest_all.py, fault_tests.py, build_dashboards.py
report/          build_report.mjs -> Technical_Report.docx (filled from the measured results)
tests/           unit tests (no Docker needed)
docs/            architecture diagram (+ put Grafana screenshots in docs/screenshots/)
```

## 2. Installation and deployment

**Prerequisites:** Docker Desktop (Windows/macOS, WSL2 backend on Windows) or Docker Engine + Compose v2.20+,
about 8 GB RAM for Docker, Python 3.10+ for the evaluation/load-test tools, Node 18+ for the report,
a Groq API key (https://console.groq.com/keys).

```powershell
# 1. configuration (Windows: copy, Linux/macOS: cp)
copy .env.example .env
#    then edit .env and set GROQ_API_KEY (and GROQ_MODEL if needed)

# 2. dataset snapshot: the 5 UBL policy PDFs are already in data/raw (see data/raw/README.md)

# 3. deploy everything
docker compose up --build -d
docker compose ps            # wait until services show (healthy); the first build downloads models

# 4. index the dataset (OCR of the 20 scanned pages takes a few minutes the first time)
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r eval/requirements.txt -r loadtest/requirements.txt
python scripts/ingest_all.py

# 5. ask a question
curl -X POST http://localhost:8080/query -H "Content-Type: application/json" -d "{\"question\": \"Does motor insurance cover damage caused by flooding?\"}"
```

| URL | What |
|---|---|
| http://localhost:8080/docs | Query API (Swagger UI) |
| http://localhost:8090/docs | Ingestion API (Swagger UI) |
| http://localhost:3000 | Grafana: dashboards **RAGOps - Overview** and **RAGOps - Logs** (admin / `GRAFANA_ADMIN_PASSWORD`; anonymous read-only access is enabled) |
| http://localhost:9090 | Prometheus (targets, alert rules) |
| http://localhost:9093 | Alertmanager |
| http://localhost:6333/dashboard | Qdrant dashboard (cluster, collections) |

**Live Grafana URL:** expose Grafana with a tunnel, for example
`cloudflared tunnel --url http://localhost:3000` (no account needed; prints a public https URL), and put the
URL in `report/team.json`. Anonymous users get the Viewer role only.

### Scaling

```powershell
docker compose up -d --no-deps --scale embedding=4 embedding        # one service
docker compose up -d --no-deps --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4 gateway retrieval generation embedding
docker compose up -d --no-deps --scale ingestion-worker=4 ingestion-worker
```
nginx picks up new replicas within 5 s (DNS re-resolution), Prometheus within 10 s. Default replica
counts and per-replica CPU limits are set in `.env`.

### Monitoring stack on its own

```powershell
docker compose -f docker-compose.monitoring.yml up -d
```

## 3. API documentation

### Query API (port 8080, through the load balancer)

`POST /query`

```json
{
  "question": "Does home insurance cover theft? What conditions apply?",
  "top_k": 5,                  // optional experiment override
  "collection": "policies_c512_o10",   // optional experiment override
  "rerank": false,             // optional experiment override
  "use_cache": true,
  "include_contexts": false    // true returns the retrieved chunk texts (used by evaluation)
}
```

Response `200`:

```json
{
  "request_id": "5f0c...",
  "answer": "Theft is covered only if ... [1][2]",
  "abstained": false,
  "abstain_reason": null,
  "citations": [
    {"n": 1, "doc_name": "Home Insurance Policy Wording", "doc_id": "...", "page_start": 4, "page_end": 4,
     "section": "SECTION II - BURGLARY", "chunk_id": "...", "score": 0.81}
  ],
  "model": "llama-3.3-70b-versatile",
  "timings_ms": {"embedding_ms": 12.1, "search_ms": 6.4, "retrieval_ms": 25.0, "llm_ms": 912.3, "generation_ms": 920.1, "total_ms": 948.7},
  "usage": {"input_tokens": 1830, "output_tokens": 96, "cost_usd": 0.00115, "top_score": 0.81},
  "cached": false
}
```

* **Abstention:** `abstained: true` with `abstain_reason` = `low_similarity` / `no_results` (decided before
  the LLM, no cost) or `llm_insufficient_context` (the LLM found the context insufficient).
* **Errors:** `503 {"error": "overloaded"}` with `Retry-After` when a replica is at `MAX_INFLIGHT`;
  `503 {"error": "retrieval_unavailable" | "generation_unavailable", "message": ...}` when a dependency is down
  after bounded retries (the response still lists the retrieved sources).

`POST /retrieve`: same fields as `/query` without generation; returns the ranked chunks with scores and
timings (no LLM cost; used for debugging and threshold calibration).

`GET /health` (liveness), `GET /ready` (dependencies), `GET /metrics` (Prometheus) exist on every service.

### Ingestion API (port 8090)

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | multipart upload (`file`, optional `chunk_size`, `overlap_pct`, `collection`, `force`). Returns `202 {"status":"queued","job_id":...}` or `{"status":"duplicate"}` |
| POST | `/ingest/raw` | queue every document in `data/raw` for one configuration: `{"chunk_size":512,"overlap_pct":10,"collection":null,"force":false}` |
| GET | `/jobs/{job_id}` | job state: `queued`, `running`, `done` (pages, OCR pages, chunks, timings, replaced version), `skipped_duplicate`, `failed` (+ reason) |
| GET | `/documents?collection=` | indexed documents (title -> content hash) |
| GET | `/collections/{name}` | points, shards, replication factor, status |
| GET | `/queue` | queue length |

Collections are named after the chunking configuration: `policies_c{chunk_size}_o{overlap}`; the default
(`QDRANT_COLLECTION`) is `policies_c512_o10`.

## 4. How it works (short)

**Offline pipeline.** Upload/batch -> Redis queue -> N workers. Each worker hashes the file (duplicate check
against the registry and Qdrant), parses every page with pypdf and falls back to Tesseract OCR for pages without
text (the Home, Motor and Personal Accident wordings are scans; Home page 1 is red print on tinted paper, so OCR
retries on each colour channel when grayscale gives no text), caches the OCR text by hash, cleans it (headers/footers, page numbers,
hyphenation, OCR noise, `|` read as `I`), detects sections, cuts token windows (tiktoken) with overlap snapped
to word boundaries, embeds them through the embedding service and upserts them with deterministic IDs and
metadata (document, policy type, pages, section). A new version of a document is fully indexed before the old one
is deleted. Invalid files fail the job (logged, counted, moved to `data/failed`) without stopping the worker.

**Online pipeline.** nginx -> gateway -> retrieval (embedding cache -> embedding service; Qdrant with failover
across nodes; optional rerank) -> abstention check -> generation (numbered passages with document/page/section,
"answer only from context, cite [n], otherwise INSUFFICIENT_CONTEXT", temperature 0) -> answer with the cited
sources. All calls have timeouts and bounded retries; the request ID from nginx follows the query through
every service log.

## 5. Monitoring, logging and alerts

* **Grafana - RAGOps - Overview:** throughput, error rate, query outcomes, P50/P95/P99 latency, per-stage and
  per-service latency, tokens per minute, cost per hour, LLM errors/retries, provider rate limits (Groq headers),
  abstentions, retrieval scores, cache hit ratio, Qdrant vectors/latency/memory and node failovers,
  ingestion throughput/status/queue/OCR pages, CPU and memory per service, replicas up, in-flight requests.
  The dashboards are generated by `python scripts/build_dashboards.py`.
* **Grafana - RAGOps - Logs:** errors per service, all logs with filters, and "follow one request" by request ID.
  Example LogQL: `{service="gateway"} | json | level="error"`, `{service=~".+"} | json | request_id="<id>"`.
* **Alerts** (`infra/prometheus/alerts.yml`): HighQueryLatencyP95 (> 8 s), HighQueryErrorRate (> 5%),
  ServiceUnavailable (all replicas down), ReplicaDown, LLMApiFailures, IngestionFailures, QdrantNodeErrors.
  They appear in Prometheus, Alertmanager and Grafana; add a receiver in `infra/alertmanager/alertmanager.yml`
  for notifications.
* Logs never contain credentials: keys that look like secrets are redacted by the logger.

## 6. Evaluation

```powershell
python eval/calibrate_threshold.py                  # measure retrieval scores -> set ABSTAIN_MIN_SCORE in .env
docker compose up -d gateway                        # apply the new threshold
python eval/run_eval.py --name baseline             # 50 questions -> eval/results/baseline/
python eval/experiments.py                          # chunk size / overlap / top-k / rerank matrix
python eval/experiments.py --report-only            # rebuild experiments.csv/.md and the plots
```

* `run_eval.py` queries the live API (cache off), scores abstention for unanswerable/irrelevant questions,
  then runs Ragas (faithfulness, answer relevancy, context precision, context recall, answer correctness) on the
  answerable ones with a Groq judge (`JUDGE_MODEL`). Use `--limit N` for quick runs and `--delay` to stay within
  rate limits.
* `experiments.py` changes one factor at a time from the baseline (512 tokens, 10% overlap, k=5, no rerank):
  `c256`, `c1024`, `o0`, `o20`, `k3`, `k10`, `rerank`. Each chunking configuration gets its own collection
  (indexed automatically; OCR text is reused from cache).
* Free-tier note: the judge makes several LLM calls per question and metric. If you hit Groq limits, run fewer
  questions per experiment (`--limit 25`) or spread the configurations over several sessions; the summaries are
  stored per configuration.

### Dataset and evaluation questions

`eval/dataset/eval_questions.json` holds the questions with categories, reference answers and source references
(document, page, section). The full list with reference answers is in
[docs/EVALUATION_QUESTIONS.md](docs/EVALUATION_QUESTIONS.md) (regenerate it and the table below with
`python eval/reference_worksheet.py export`). The 10 sample questions from the assignment are Q01-Q04, Q16,
Q26, Q27, Q36, Q41 and Q46.

The reference answers and page/section references were written from the five PDFs in `data/raw`
(page = PDF page number). If you change a question, `python eval/reference_worksheet.py worksheet` lists the passages
the running system retrieves for each answerable question (in `eval/dataset/reference_worksheet.md`) to help
locate the answer, and `python eval/reference_worksheet.py check` reports questions still missing a reference.

## 7. Load testing

```powershell
python loadtest/run_load_tests.py --mode mock                       # infrastructure: simulated LLM, 1/2/4 replicas x 1/10/25/50/100 users
python loadtest/plot_results.py --mode mock
python loadtest/run_load_tests.py --mode real --users 1 10 --duration 60   # real Groq end to end (rate-limited)
python loadtest/plot_results.py --mode real
```
Results: `loadtest/results/<mode>/summary.csv` (throughput, average/P50/P95/P99 latency, error rate,
CPU and memory per service from `docker stats`) and graphs. Mock and real results are reported separately.
For an interactive run: `locust -f loadtest/locustfile.py --host http://localhost:8080` and open http://localhost:8089.

## 8. Reliability tests

```powershell
python scripts/fault_tests.py              # all scenarios -> scripts/results/fault_tests.json / .md
python scripts/fault_tests.py --only llm_down duplicate
```
Scenarios: embedding replica down, Qdrant node down, LLM API unavailable, invalid document, duplicate
document, 300 simultaneous requests, no relevant context, queries during re-indexing.

## 9. Technical report

```powershell
cd report
npm install
node build_report.mjs      # -> report/Technical_Report.docx
```
Fill in `report/team.json` (names, URLs, machine) and put Grafana screenshots (PNG) in `docs/screenshots/`.
The script reads every result file above; sections without measurements are marked "Not measured yet".
Rerun it after each measurement round.

## 10. Development

```powershell
pip install -r requirements-dev.txt
pytest -q tests                    # unit tests: chunking, cleaning, policy mapping, prompts, abstention, failures, log redaction
```
CI (`.github/workflows/ci.yml`): unit tests, compose/Prometheus validation, dashboards-as-code check, image
build, and a manual **quality gate** job that deploys the stack, indexes the data, evaluates 20 questions and
fails if scores fall below `eval/quality_gate.json` (needs the `GROQ_API_KEY` repository secret and the PDFs).

## 11. Configuration reference

All settings are environment variables (see `.env.example`). The most important:

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | - | Groq key, only given to the generation service |
| `GROQ_MODEL` / `JUDGE_MODEL` | `llama-3.3-70b-versatile` | generation model / Ragas judge |
| `LLM_PROVIDER` | `groq` | `mock` = simulated LLM for infrastructure tests |
| `TOP_K` | 5 | chunks per query |
| `ABSTAIN_MIN_SCORE` | 0.55 | abstain below this top similarity (calibrate it) |
| `RERANK_ENABLED` | false | cross-encoder reranking by default |
| `MAX_INFLIGHT` | 64 | concurrent queries per gateway replica before 503 |
| `*_REPLICAS`, `INGEST_WORKERS` | 2 | replicas per service |
| `QDRANT_SHARDS` / `QDRANT_REPLICATION_FACTOR` | 3 / 2 | for new collections |
| `LLM_PRICE_INPUT_PER_M` / `..._OUTPUT_PER_M` | 0.59 / 0.79 | USD per 1M tokens, for the cost metric |

## 12. Troubleshooting

* **First build is slow:** the images download the embedding and reranker models and Tesseract once.
* **`ingestion` jobs take minutes:** OCR of scanned pages (about 2-5 s per page per worker). Scale workers or wait; later configurations reuse the cached text.
* **Every answer abstains:** `ABSTAIN_MIN_SCORE` is too high for your data; run `python eval/calibrate_threshold.py`.
* **503 generation_unavailable:** check `GROQ_API_KEY`, the model name, and the Groq limits panel in Grafana (429s are retried, then reported).
* **cAdvisor panels empty on Windows:** cAdvisor needs the WSL2 backend; the load-test script records CPU/memory from `docker stats` independently.
* **Reset everything:** `docker compose down -v` (deletes indexed data and metrics).
