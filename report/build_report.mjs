// Builds report/Technical_Report.docx from the project's measured results.
//
//   cd report && npm install && node build_report.mjs
//
// Reads (all optional; missing ones are marked "not measured yet"):
//   report/team.json                         names, URLs, machine description
//   eval/dataset/eval_questions.json         evaluation set
//   eval/results/baseline/summary.json       baseline evaluation (or exp_base)
//   eval/results/experiments.csv + *.png     experiment matrix
//   eval/results/threshold_calibration.json  abstention threshold calibration
//   loadtest/results/{mock,real}/summary.csv + *.png
//   scripts/results/fault_tests.json         reliability tests
//   docs/screenshots/*.png                   Grafana / Loki screenshots you add
// Rerun after every measurement round: numbers, graphs and observations update.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AlignmentType, BorderStyle, Document, Footer, HeadingLevel, ImageRun, LevelFormat, Packer,
  PageBreak, PageNumber, Paragraph, ShadingType, Table, TableCell, TableRow, TableOfContents,
  TextRun, WidthType,
} from "docx";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const p = (...parts) => path.join(ROOT, ...parts);
const exists = (f) => fs.existsSync(f);
const readJson = (f, fallback = null) => (exists(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : fallback);

function readCsv(file) {
  if (!exists(file)) return null;
  const lines = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const split = (line) => {
    const out = []; let cur = ""; let quoted = false;
    for (const ch of line) {
      if (ch === '"') quoted = !quoted;
      else if (ch === "," && !quoted) { out.push(cur); cur = ""; }
      else cur += ch;
    }
    out.push(cur);
    return out;
  };
  const header = split(lines[0]);
  return lines.slice(1).map((l) => Object.fromEntries(split(l).map((v, i) => [header[i], v])));
}

// ------------------------------------------------------------------ styling
const NAVY = "1F3A5F", ACCENT = "4F83C2", MUTED = "667085", LIGHT = "EAF2FB", SOFT = "F6F8FB", BORDER = "D0D5DD";
const FONT = "Calibri";
const CONTENT_WIDTH = 9026; // A4 with 1" margins (DXA)

const t = (text, opts = {}) => new TextRun({ text: String(text), font: FONT, ...opts });
const para = (children, opts = {}) =>
  new Paragraph({ children: Array.isArray(children) ? children : [t(children)], spacing: { after: 120, line: 276 }, ...opts });
const rich = (s) => {
  // **bold** and `code` inline markup
  const parts = s.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean);
  return parts.map((part) =>
    part.startsWith("**") ? t(part.slice(2, -2), { bold: true })
      : part.startsWith("`") ? t(part.slice(1, -1), { font: "Consolas", size: 20, color: NAVY })
      : t(part));
};
const P = (s, opts = {}) => para(rich(s), opts);
const richSized = (s, size) =>
  s.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean).map((part) =>
    part.startsWith("**") ? t(part.slice(2, -2), { bold: true, size })
      : part.startsWith("`") ? t(part.slice(1, -1), { font: "Consolas", size: size - 2, color: NAVY })
      : t(part, { size }));
const H1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(s)] });
const H2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [t(s)] });
const H3 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [t(s)] });
const bullet = (s, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: rich(s), spacing: { after: 60 } });
const numbered = (s) => new Paragraph({ numbering: { reference: "steps", level: 0 }, children: rich(s), spacing: { after: 60 } });
const code = (s) =>
  new Paragraph({
    children: [t(s, { font: "Consolas", size: 18 })],
    shading: { type: ShadingType.CLEAR, color: "auto", fill: SOFT },
    spacing: { after: 40 },
    indent: { left: 200 },
  });
const pending = (what, how) =>
  new Paragraph({
    children: [t("Not measured yet. ", { bold: true, color: "B54708" }), ...rich(`${what} Run ${how}, then rebuild this report with \`node report/build_report.mjs\`.`)],
    shading: { type: ShadingType.CLEAR, color: "auto", fill: "FFF6E5" },
    border: { left: { style: BorderStyle.SINGLE, size: 12, color: "F79009", space: 6 } },
    spacing: { before: 60, after: 160 },
  });
const caption = (s) => para([t(s, { italics: true, size: 18, color: MUTED })], { alignment: AlignmentType.CENTER, spacing: { after: 200 } });

function image(file, widthPx = 600) {
  if (!exists(file)) return null;
  const data = fs.readFileSync(file);
  // PNG size from the IHDR chunk
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);
  const height = Math.round((widthPx * h) / w);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new ImageRun({ type: "png", data, transformation: { width: widthPx, height }, altText: { title: path.basename(file), description: path.basename(file), name: path.basename(file) } })],
    spacing: { after: 60 },
  });
}

function table(headers, rows, widths, size = 20) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = CONTENT_WIDTH / total;
  const w = widths.map((x) => Math.floor(x * scale));
  w[w.length - 1] += CONTENT_WIDTH - w.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: BORDER };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, i, header) =>
    new TableCell({
      width: { size: w[i], type: WidthType.DXA },
      borders,
      shading: header ? { type: ShadingType.CLEAR, color: "auto", fill: NAVY } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: header ? [t(text, { bold: true, color: "FFFFFF", size: Math.min(size, 18) })] : richSized(String(text), size), spacing: { after: 0 } })],
    });
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: w,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v ?? "-", i, false)) })),
    ],
  });
}
const gap = () => para([t("")], { spacing: { after: 80 } });

const fmt = (v, digits = 3) => {
  if (v === null || v === undefined || v === "" || v === "None") return "-";
  const n = Number(v);
  return Number.isFinite(n) ? (Number.isInteger(n) ? String(n) : n.toFixed(digits)) : String(v);
};
const pct = (v) => (v === null || v === undefined || v === "" ? "-" : `${(Number(v) * 100).toFixed(1)}%`);

// ------------------------------------------------------------------ data
const team = readJson(p("report", "team.json"), {});
const dataset = readJson(p("eval", "dataset", "eval_questions.json"), { questions: [] });
const questions = dataset.questions || [];
const baseline = readJson(p("eval", "results", "baseline", "summary.json")) || readJson(p("eval", "results", "exp_base", "summary.json"));
const experiments = readCsv(p("eval", "results", "experiments.csv"));
const calibration = readJson(p("eval", "results", "threshold_calibration.json"));
const load = { mock: readCsv(p("loadtest", "results", "mock", "summary.csv")), real: readCsv(p("loadtest", "results", "real", "summary.csv")) };
const faults = readJson(p("scripts", "results", "fault_tests.json"));
const screenshotDir = p("docs", "screenshots");
const screenshots = exists(screenshotDir) ? fs.readdirSync(screenshotDir).filter((f) => f.toLowerCase().endsWith(".png")).sort() : [];

// ------------------------------------------------------------------ observations from data
function experimentObservations(rows) {
  const out = [];
  const num = (r, k) => (r[k] === "" || r[k] === "None" ? null : Number(r[k]));
  const best = (k, low = false) => rows.filter((r) => num(r, k) !== null).sort((a, b) => (low ? num(a, k) - num(b, k) : num(b, k) - num(a, k)))[0];
  const by = Object.fromEntries(rows.map((r) => [r.config, r]));
  const bc = best("answer_correctness"), bf = best("faithfulness"), fast = best("avg_latency_s", true);
  if (bc) out.push(`Highest answer correctness: **${bc.config}** (${fmt(bc.answer_correctness)}).`);
  if (bf) out.push(`Highest faithfulness: **${bf.config}** (${fmt(bf.faithfulness)}).`);
  if (fast) out.push(`Lowest average latency: **${fast.config}** (${fmt(fast.avg_latency_s, 2)} s).`);
  const cmp = (a, b, k, label) => {
    if (by[a] && by[b] && num(by[a], k) !== null && num(by[b], k) !== null) {
      const d = num(by[b], k) - num(by[a], k);
      const unit = k === "avg_latency_s" ? " s" : "";
      const name = { avg_latency_s: "average latency", input_tokens: "input tokens" }[k] || k.replace(/_/g, " ");
      const f = (v) => (k === "input_tokens" ? String(Math.round(v)) : fmt(v, k === "avg_latency_s" ? 2 : 3));
      out.push(`${label}: ${name} ${f(num(by[a], k))}${unit} -> ${f(num(by[b], k))}${unit} (${d >= 0 ? "+" : ""}${f(d)}${unit}).`);
    }
  };
  cmp("c256", "c1024", "context_recall", "Chunk size 256 -> 1024 tokens");
  cmp("c256", "c1024", "input_tokens", "Chunk size 256 -> 1024 tokens");
  cmp("o0", "o20", "context_recall", "Overlap 0% -> 20%");
  cmp("k3", "k10", "context_recall", "Top-k 3 -> 10");
  cmp("k3", "k10", "faithfulness", "Top-k 3 -> 10");
  cmp("k3", "k10", "avg_latency_s", "Top-k 3 -> 10");
  cmp("base", "rerank", "context_precision", "Reranking off -> on");
  cmp("base", "rerank", "avg_latency_s", "Reranking off -> on");
  return out;
}

function loadObservations(rows, mode) {
  const out = [];
  if (!rows || !rows.length) return out;
  const reps = [...new Set(rows.map((r) => Number(r.replicas)))].sort((a, b) => a - b);
  const maxUsers = Math.max(...rows.map((r) => Number(r.users)));
  const at = (rep, users) => rows.find((r) => Number(r.replicas) === rep && Number(r.users) === users);
  const lo = at(reps[0], maxUsers), hi = at(reps[reps.length - 1], maxUsers);
  if (lo && hi) {
    const speed = Number(hi.rps) / Math.max(Number(lo.rps), 1e-9);
    out.push(`At ${maxUsers} users, throughput went from **${fmt(lo.rps, 1)} req/s** with ${reps[0]} replica(s) to **${fmt(hi.rps, 1)} req/s** with ${reps[reps.length - 1]} replicas (${speed.toFixed(2)}x; ideal ${(reps[reps.length - 1] / reps[0]).toFixed(0)}x).`);
    out.push(`P95 latency at ${maxUsers} users: ${fmt(lo.p95_ms, 0)} ms -> ${fmt(hi.p95_ms, 0)} ms; error rate ${pct(lo.error_rate)} -> ${pct(hi.error_rate)}.`);
    const services = ["gateway", "retrieval", "generation", "embedding", "qdrant-1", "lb"];
    const cpu = services.map((s) => [s, Number(hi[`cpu_${s}`] || 0)]).sort((a, b) => b[1] - a[1]);
    if (cpu[0][1] > 0) out.push(`Highest CPU at peak with ${reps[reps.length - 1]} replicas: **${cpu[0][0]}** (${cpu[0][1].toFixed(0)}% of one core, summed over replicas), the most likely bottleneck for further scaling.`);
  }
  if (mode === "real") out.push("Real end-to-end throughput is capped by the external LLM API rate limit (see the provider limits panel in Grafana and section 8.3), not by the services.");
  return out;
}

// ------------------------------------------------------------------ document
const children = [];
const push = (...items) => items.flat().filter(Boolean).forEach((i) => children.push(i));

// title page
push(
  para([t("")], { spacing: { before: 2400 } }),
  para([t(team.title || "Building a Scalable RAG System with RAGOps", { bold: true, size: 48, color: NAVY })], { alignment: AlignmentType.CENTER }),
  para([t(team.subtitle || "", { size: 28, color: ACCENT })], { alignment: AlignmentType.CENTER, spacing: { after: 600 } }),
  para([t(team.course || "Machine Learning Operations (MLOps)", { size: 24 })], { alignment: AlignmentType.CENTER }),
  para([t("Technical Report", { size: 24, color: MUTED })], { alignment: AlignmentType.CENTER, spacing: { after: 600 } }),
  ...(team.members || []).map((m) => para([t(m, { size: 22 })], { alignment: AlignmentType.CENTER, spacing: { after: 40 } })),
  para([t(`Instructor: ${team.instructor || "-"}`, { size: 22, color: MUTED })], { alignment: AlignmentType.CENTER, spacing: { before: 300 } }),
  para([t(team.date || new Date().toISOString().slice(0, 10), { size: 22, color: MUTED })], { alignment: AlignmentType.CENTER }),
  new Paragraph({ children: [new PageBreak()] }),
  para([t("Contents", { bold: true, size: 32, color: NAVY })]),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  para([t("(Right-click the table of contents and choose Update Field after opening in Word.)", { italics: true, size: 18, color: MUTED })]),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1 summary
push(H1("1. Executive summary"));
push(P("This project implements a production-oriented Retrieval-Augmented Generation (RAG) system that answers questions about insurance policy coverage, exclusions, eligibility and claim procedures using the UBL Insurers policy wordings (Motor, Home, Personal Accident, Domestic Air Travel and International Air Travel). The focus is the operational side: two independently deployable pipelines, horizontally scaled stateless services behind a load balancer, a sharded and replicated Qdrant cluster, full metrics, centralized logs and alerts, automated quality evaluation, load testing and fault injection."));
push(bullet("**Offline pipeline:** an ingestion API and N queue workers parse the PDFs (with OCR for scanned pages), clean and chunk the text, embed it with an open-source model and index it into Qdrant with document, page and section metadata. Duplicates are detected, new versions replace old ones without downtime, and invalid files are isolated."));
push(bullet("**Online pipeline:** an nginx load balancer in front of gateway, retrieval, generation and embedding replicas. Answers cite their source pages; the system abstains when the retrieved context is insufficient."));
push(bullet("**Operations:** Prometheus, Grafana, Loki (via Alloy) and Alertmanager with seven alert rules; Locust load tests at 1/2/4 replicas; Ragas evaluation over 50 questions; scripted reliability tests; CI with a quality gate."));
if (baseline) {
  const r = baseline.ragas, a = baseline.abstention, l = baseline.latency_s;
  push(P(`**Measured baseline** (${baseline.questions} questions, ${baseline.timestamp}): faithfulness ${fmt(r.faithfulness)}, answer relevancy ${fmt(r.answer_relevancy)}, context precision ${fmt(r.context_precision)}, context recall ${fmt(r.context_recall)}, answer correctness ${fmt(r.answer_correctness)}; correct abstention ${pct(a.correct_abstention_rate)}, false abstention ${pct(a.false_abstention_rate)}; average latency ${fmt(l.avg, 2)} s (P95 ${fmt(l.p95, 2)} s).`));
} else {
  push(pending("Baseline quality and latency figures.", "`python eval/run_eval.py --name baseline`"));
}
push(P(`Repository: ${team.repository_url || "-"}  |  Grafana (live): ${team.grafana_live_url || "-"}  |  Measurement machine: ${team.machine || "-"}`));

// 2 architecture
push(H1("2. System architecture"));
push(image(p("docs", "architecture.png"), 620), caption("Figure 1. Components, data flows and scaling units. Dashed boxes are independently deployable groups."));
push(P("All services are Python/FastAPI containers built from their own Dockerfiles and share one small library (`libs/ragcommon`) for configuration, JSON logging, Prometheus metrics, request IDs and resilient HTTP calls. Stateless services hold no data, so any number of replicas can run behind the load balancer; state lives only in Qdrant (vectors) and Redis (queue, registry, caches)."));
push(table(
  ["Service", "Role", "Scaling strategy (deployed)"],
  [
    ["lb (nginx)", "Public entry point :8080 and internal load balancing :8001-8003", "Single instance; least_conn, DNS re-resolution every 5 s, passive health checks, retry on another replica"],
    ["gateway", "POST /query orchestration, abstention, backpressure, answer cache, POST /retrieve", "Replicas (GATEWAY_REPLICAS, default 2)"],
    ["retrieval", "Query embedding (cached), Qdrant top-k, optional cross-encoder rerank, node failover", "Replicas (default 2)"],
    ["generation", "Prompt with numbered context, Groq LLM call, citations, tokens, cost, retries", "Replicas (default 2)"],
    ["embedding", "BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU); used by both pipelines", "Replicas (default 2), CPU-limited per replica"],
    ["ingestion-api", "Upload, duplicate check, job queueing, job status", "Single instance (lightweight)"],
    ["ingestion-worker", "OCR, cleaning, chunking, embedding, indexing, version swap", "Multiple workers (INGEST_WORKERS, default 2)"],
    ["qdrant-1..3", "Vector database cluster", "3 nodes, 3 shards, replication factor 2, persistent volumes"],
    ["redis", "Ingestion queue, job state, document registry, caches", "Single node, AOF persistence, cache keys evictable only"],
    ["monitoring", "Prometheus, Alertmanager, Grafana, Loki, Alloy, cAdvisor, redis-exporter", "Separate compose file, deployable on its own"],
  ],
  [16, 44, 40],
), gap());
push(H2("2.1 Key design decisions"));
[
  "**Same embedding model for both pipelines by construction:** the ingestion workers and the retrieval service both call the embedding service, so indexing and querying can never drift apart. `query_embed`/`passage_embed` apply the model's own query/passage conventions.",
  "**OCR in the ingestion pipeline:** three of the five policy wordings (Home 14 pages, Motor 3, Personal Accident 3) are scanned images with no text layer, while Domestic and International Air Travel have one. Each page is read with pypdf first and falls back to Tesseract OCR (300 dpi) when it yields no text; when grayscale OCR finds nothing (Home page 1 is red print on tinted paper), each colour channel is tried and the best result kept. OCR output is cached by file hash, so experiments that re-chunk the corpus do not repeat OCR.",
  "**Deterministic point IDs** (`uuid5(collection, doc_hash, chunk_index)`) make re-indexing idempotent: the same document can never create duplicate vectors.",
  "**Two levels of abstention:** the gateway refuses before calling the LLM when the best similarity score is below a calibrated threshold (no cost, no hallucination risk); otherwise the LLM is instructed to answer `INSUFFICIENT_CONTEXT` when the passages do not support an answer.",
  "**Controlled backpressure instead of unbounded queues:** each gateway replica accepts at most MAX_INFLIGHT concurrent queries and returns 503 with Retry-After beyond that, which keeps latency bounded under overload.",
  "**Load balancing without reloads:** nginx resolves the Docker service names every 5 s (`resolve`), so `docker compose --scale` adds or removes replicas live; Prometheus discovers replicas the same way (DNS service discovery).",
].forEach((s) => push(bullet(s)));

// 3 offline
push(H1("3. Offline pipeline: ingestion"));
push(numbered("**Upload or batch:** `POST /documents` (single file) or `POST /ingest/raw` (the dataset snapshot in `data/raw`) stores the file and enqueues a job in Redis; the API returns immediately (202)."));
push(numbered("**Duplicate check:** SHA-256 of the file content. A file whose hash is already registered for the collection is rejected at upload (`duplicate`) or skipped by the worker (`skipped_duplicate`, double-checked against Qdrant)."));
push(numbered("**Parsing:** pypdf per page; Tesseract OCR for pages without a text layer (`--psm 4`). Pages parsed per method are exported as a metric."));
push(numbered("**Cleaning:** Unicode normalisation, de-hyphenation across line breaks, removal of running headers/footers (lines on at least half of the pages) and page numbers, OCR noise filtering, correction of `|` read for `I`, and section detection (SECTION/PART/EXCEPTIONS/CONDITIONS/CLAIMS headings and short upper-case lines)."));
push(numbered("**Chunking:** fixed windows of N tiktoken (cl100k_base) tokens with configurable overlap; window edges snap to word boundaries. Each chunk keeps doc_id, document title, policy type, page_start/page_end, section and chunk index. The text embedded is prefixed with the document title and section."));
push(numbered("**Embedding and indexing:** batches of 32 passages to the embedding service, upsert in batches of 128 with `wait=true` into a collection created with 3 shards, replication factor 2 and keyword payload indexes."));
push(numbered("**Version swap:** when a document with the same title but different content arrives, the new version is fully indexed before the old version's points are deleted, so the document never disappears from search."));
push(numbered("**Failure isolation:** an unreadable, encrypted or empty file marks the job `failed` with the reason, is moved to `data/failed`, is logged and counted; the worker continues with the next job. Jobs taken by a worker that restarts are re-queued."));
push(P("Ingestion and querying share only the embedding service and Qdrant, which handles concurrent reads and writes, so the online pipeline stays available while documents are indexed (verified in section 9)."));

// 4 online
push(H1("4. Online pipeline: query processing"));
push(P("`POST /query` on the gateway runs: retrieval (query embedding from cache or the embedding service, Qdrant top-k with failover across nodes, optional rerank) -> abstention check -> generation (numbered passages with document, page and section headers, temperature 0, citations as [n]) -> response with the answer, only the cited sources, per-stage timings, token usage and estimated cost. A request ID is created at the load balancer and forwarded to every service, so one query can be followed in Loki."));
push(table(
  ["Concern", "Implementation"],
  [
    ["Timeouts", "Every internal call has an explicit timeout (embedding 10 s, retrieval 15 s, generation 90 s, LLM 30 s per attempt)"],
    ["Bounded retries", "Transient failures (connect errors, timeouts, 502/503/504) retried up to 3 times with exponential backoff and jitter; LLM retries honour Retry-After (capped at 8 s); 4xx fail fast"],
    ["Graceful failure", "Unavailable retrieval or LLM -> 503 JSON with a clear message and the retrieved sources; never a stack trace or invented answer"],
    ["Abstention", "Top similarity < ABSTAIN_MIN_SCORE -> abstain without LLM call; LLM can still answer INSUFFICIENT_CONTEXT"],
    ["Caching (bonus)", "Redis caches query embeddings (24 h) and full answers (1 h); disabled for evaluation and load tests"],
    ["Security", "The Groq key is only given to the generation service, read from .env (git-ignored) or a *_FILE secret; log fields that look like credentials are redacted"],
  ],
  [22, 78],
), gap());
if (calibration && calibration.suggested) {
  const [thr, bal, fa, caught] = calibration.suggested;
  push(P(`**Abstention threshold (measured):** calibration over the evaluation questions suggested ABSTAIN_MIN_SCORE = ${fmt(thr)} (answerable questions wrongly blocked: ${pct(fa)}, unanswerable/irrelevant questions stopped before the LLM: ${pct(caught)}, balanced accuracy ${fmt(bal, 2)}).`));
} else {
  push(pending("Abstention threshold calibration.", "`python eval/calibrate_threshold.py`"));
}

// 5 deployment
push(H1("5. Containerization and scalability"));
push(P("The whole system starts with `docker compose up --build -d`. Stateless services declare `deploy.replicas` (overridable from .env) and CPU/memory limits so that scaling effects are measurable; any of them can be scaled independently, for example `docker compose up -d --no-deps --scale embedding=4 embedding`."));
push(table(
  ["Requirement", "How it is demonstrated"],
  [
    ["Horizontal scaling + load balancing", "--scale per service; nginx least_conn across replicas (access log shows the upstream address per request); load tests at 1/2/4 replicas (section 8)"],
    ["Persistent, distributed Qdrant", "3-node cluster (bootstrap via p2p port 6335), named volumes per node, collections with 3 shards and replication factor 2"],
    ["Service communication", "REST between services; Redis list as the ingestion message queue"],
    ["Offline/online separation", "Separate services and scaling units; ingestion during load verified in section 9"],
    ["Health checks", "/health (liveness) and /ready (dependencies) on every service; Docker HEALTHCHECKs; depends_on service_healthy"],
    ["Timeouts, retries, graceful failure", "See section 4; fault tests in section 9"],
    ["Secrets", "GROQ_API_KEY in .env (in .gitignore) or Docker secret file; never logged"],
  ],
  [30, 70],
), gap());

// 6 monitoring
push(H1("6. Monitoring, logging and alerts"));
push(P("Every service exposes `/metrics`. Prometheus discovers each replica through Docker DNS, scrapes every 5 s and evaluates the alert rules. Grafana is provisioned with two dashboards (RAGOps - Overview and RAGOps - Logs) and the Prometheus, Loki and Alertmanager data sources. Alloy reads the JSON logs of all project containers from the Docker API and ships them to Loki."));
push(table(
  ["Required metric", "Source (Prometheus)"],
  [
    ["Request throughput", "rate(rag_http_requests_total{service=\"gateway\",endpoint=\"/query\"})"],
    ["End-to-end latency, P50/P95/P99", "histogram_quantile over rag_stage_duration_seconds{stage=\"end_to_end\"}"],
    ["Embedding / retrieval / LLM latency", "rag_stage_duration_seconds{stage=embedding|qdrant_search|rerank|llm}"],
    ["Error rate", "5xx share of rag_http_requests_total; rag_llm_errors_total by reason"],
    ["CPU and memory per service", "cAdvisor container_cpu_usage_seconds_total / container_memory_working_set_bytes by compose service"],
    ["Token consumption", "rag_llm_tokens_total{type=input|output}"],
    ["Ingestion throughput", "rate(rag_ingest_chunks_indexed_total), rag_ingest_documents_total, pages by method, queue length"],
    ["Qdrant statistics", "collections_vector_total, rest_responses_*_duration_seconds, memory_resident_bytes (per node)"],
    ["LLM API cost", "rag_llm_cost_usd_total (tokens x configured price per million)"],
    ["Provider rate limits", "rag_llm_rate_limit from Groq's x-ratelimit-* response headers"],
  ],
  [32, 68],
), gap());
push(H2("6.1 Structured logs"));
push(P("Each log line is one JSON object: ts, level, service, instance (container), request_id, msg and event fields such as duration_ms, status, retrieved doc_ids and chunk_ids, top_score, tokens, cost, abstention reason, retry attempts and LLM failure reasons. Keys that look like credentials are redacted before writing. In Grafana, the Logs dashboard filters by service and text and follows a single request ID across services."));
push(H2("6.2 Alerts"));
push(table(
  ["Alert", "Condition", "Severity"],
  [
    ["HighQueryLatencyP95", "P95 end-to-end latency > 8 s for 2 min", "warning"],
    ["HighQueryErrorRate", "Gateway 5xx ratio > 5% for 2 min", "critical"],
    ["ServiceUnavailable", "All replicas of a service down for 1 min", "critical"],
    ["ReplicaDown", "Any single replica or Qdrant node down for 1 min", "warning"],
    ["LLMApiFailures", "LLM errors > 0.05/s for 2 min", "warning"],
    ["IngestionFailures", "Any failed document in the last 15 min", "warning"],
    ["QdrantNodeErrors", "Services failing over between Qdrant nodes", "warning"],
  ],
  [26, 56, 18],
), gap());
if (screenshots.length) {
  push(H2("6.3 Dashboards and logs (screenshots)"));
  screenshots.forEach((f, i) => push(image(path.join(screenshotDir, f), 600), caption(`Figure ${i + 2}. ${f.replace(/\.png$/i, "").replace(/[-_]/g, " ")}`)));
} else {
  push(pending("Grafana and Loki screenshots.", "the stack, open Grafana (http://localhost:3000), save screenshots as PNG into `docs/screenshots/`"));
}

// 7 evaluation
push(H1("7. RAG evaluation"));
push(H2("7.1 Evaluation dataset"));
if (questions.length) {
  const counts = {};
  questions.forEach((q) => (counts[q.category] = (counts[q.category] || 0) + 1));
  const order = ["simple_factual", "complex_conditional", "cross_document", "exclusions_limitations", "unanswerable", "irrelevant"];
  const minimum = { simple_factual: 15, complex_conditional: 10, cross_document: 10, exclusions_limitations: 5, unanswerable: 5, irrelevant: 5 };
  push(P(`${questions.length} questions with reference answers and source references (document, page, section) taken from the policy wordings and checked against the source pages. The full list is in Appendix A and in \`eval/dataset/eval_questions.json\`.`));
  push(table(["Category", "Questions", "Minimum required"], [...order.map((c) => [c.replace(/_/g, " "), counts[c] || 0, minimum[c]]), ["Total", questions.length, 50]], [50, 25, 25]), gap());
} else {
  push(pending("Evaluation dataset.", "(add `eval/dataset/eval_questions.json`)"));
}
push(H2("7.2 Method"));
push(P("`eval/run_eval.py` sends every question through the public API with the cache disabled and stores answers, retrieved contexts, citations, timings and token usage. Ragas 0.2 then scores the answerable questions (faithfulness, answer relevancy, LLM context precision with reference, context recall, answer correctness) with a Groq LLM as judge and the system's own embedding model. Abstention is scored separately: unanswerable and irrelevant questions must abstain (correct abstention rate) and answerable ones should not (false abstention rate). Latency is measured on the client and per stage from the gateway's timings."));
push(H2("7.3 Baseline results"));
if (baseline) {
  const r = baseline.ragas, a = baseline.abstention, l = baseline.latency_s, tk = baseline.tokens;
  push(table(["Metric", "Value"], [
    ["Faithfulness", fmt(r.faithfulness)], ["Answer relevancy", fmt(r.answer_relevancy)], ["Context precision", fmt(r.context_precision)],
    ["Context recall", fmt(r.context_recall)], ["Answer correctness", fmt(r.answer_correctness)],
    ["Correct abstention (unanswerable + irrelevant)", pct(a.correct_abstention_rate)], ["  unanswerable", pct(a.correct_abstention_unanswerable)], ["  irrelevant", pct(a.correct_abstention_irrelevant)],
    ["False abstention (answerable)", pct(a.false_abstention_rate)],
    ["Average / P50 / P95 latency", `${fmt(l.avg, 2)} s / ${fmt(l.p50, 2)} s / ${fmt(l.p95, 2)} s`],
    ["Average retrieval / LLM time", `${fmt(l.avg_retrieval_ms, 0)} ms / ${fmt(l.avg_llm_ms, 0)} ms`],
    ["Tokens (input / output), cost", `${tk.input} / ${tk.output}, $${fmt(tk.cost_usd, 4)}`],
    ["Questions / errors", `${baseline.questions} / ${baseline.errors}`],
  ], [60, 40]), gap());
} else {
  push(pending("Baseline Ragas scores, abstention and latency.", "`python eval/run_eval.py --name baseline`"));
}
push(H2("7.4 Experiments: chunk size, overlap, top-k, reranking"));
push(P("One factor is changed at a time from the baseline (512 tokens, 10% overlap, top-k 5, no reranking): chunk size 256/512/1024, overlap 0/10/20%, top-k 3/5/10 and cross-encoder reranking (Xenova/ms-marco-MiniLM-L-6-v2) on/off. `eval/experiments.py` indexes each chunking configuration into its own collection and evaluates it with the same questions and judge."));
if (experiments && experiments.length) {
  push(table(
    ["Config", "Settings", "Faith.", "Relev.", "Prec.", "Recall", "Correct.", "Abstain", "Latency", "Cost $"],
    experiments.map((r) => [
      r.config,
      `${r.chunk_size} tok, ${r.overlap_pct}%, k=${r.top_k}${String(r.rerank).toLowerCase() === "true" ? ", rerank" : ""}`,
      fmt(r.faithfulness, 2), fmt(r.answer_relevancy, 2), fmt(r.context_precision, 2), fmt(r.context_recall, 2), fmt(r.answer_correctness, 2),
      pct(r.correct_abstention), `${fmt(r.avg_latency_s, 2)} s`, fmt(r.cost_usd, 4),
    ]),
    [9, 20, 9, 9, 9, 8, 9, 9, 9, 9],
    17,
  ), gap());
  const q = image(p("eval", "results", "experiments_quality.png"), 600);
  if (q) push(q, caption("Ragas scores per configuration (measured)."));
  const tr = image(p("eval", "results", "experiments_tradeoff.png"), 460);
  if (tr) push(tr, caption("Answer correctness versus average latency."));
  push(H3("Observations from the measurements"));
  experimentObservations(experiments).forEach((s) => push(bullet(s)));
} else {
  push(pending("Experiment matrix.", "`python eval/experiments.py`"));
}
push(H3("Expected trade-offs (to discuss against the numbers above)"));
[
  "**Chunk size:** small chunks give precise matches but split clauses and their conditions across chunks (lower recall, more chunks per answer); large chunks keep a clause with its conditions but dilute the embedding and send more tokens to the LLM (cost, latency, rate-limit pressure).",
  "**Overlap:** more overlap protects sentences that cross a boundary at the price of more vectors and some redundant context.",
  "**Top-k:** larger k raises recall for cross-document and conditional questions but adds irrelevant passages, which can lower precision and faithfulness and increases input tokens linearly.",
  "**Reranking:** improves ordering (precision) for a CPU cost on the retrieval replicas; worth it when top-k is small.",
].forEach((s) => push(bullet(s)));

// 8 load
push(H1("8. Load testing and scalability"));
push(P("Locust simulates 1, 10, 25, 50 and 100 concurrent users (closed loop, 0.2-0.8 s think time, cache disabled) for each replica count (1, 2, 4) of the stateless online services. `docker stats` is sampled during every run for CPU and memory per service. `loadtest/run_load_tests.py` drives the runs and `loadtest/plot_results.py` draws the graphs."));
const loadSection = (mode, title, note) => {
  push(H2(title));
  push(P(note));
  const rows = load[mode];
  if (!rows || !rows.length) {
    push(pending(`${title} results.`, `\`python loadtest/run_load_tests.py --mode ${mode}${mode === "real" ? " --users 1 10" : ""}\` and \`python loadtest/plot_results.py --mode ${mode}\``));
    return;
  }
  push(table(
    ["Replicas", "Users", "Req/s", "Avg ms", "P95 ms", "Errors", "CPU gw %", "CPU retr %", "CPU emb %", "CPU gen %", "Mem emb MB"],
    rows.map((r) => [r.replicas, r.users, fmt(r.rps, 1), fmt(r.avg_ms, 0), fmt(r.p95_ms, 0), pct(r.error_rate), fmt(r.cpu_gateway, 0), fmt(r.cpu_retrieval, 0), fmt(r.cpu_embedding, 0), fmt(r.cpu_generation, 0), fmt(r.mem_embedding, 0)]),
    [8, 7, 8, 8, 8, 8, 9, 9, 9, 9, 9],
    17,
  ), gap());
  for (const [file, cap] of [["throughput.png", "Throughput"], ["latency_p95.png", "P95 latency"], ["error_rate.png", "Error rate"], ["cpu_per_service.png", "CPU per service at peak load"]]) {
    const img = image(p("loadtest", "results", mode, file), 470);
    if (img) push(img, caption(`${cap} (${mode === "mock" ? "simulated LLM" : "real LLM"}).`));
  }
  push(H3("Observations from the measurements"));
  loadObservations(rows, mode).forEach((s) => push(bullet(s)));
};
loadSection("mock", "8.1 Infrastructure scalability (simulated LLM)", "The generation service runs in mock mode (about 800 ms simulated latency, no external calls) so the measurements reflect the system's own capacity: load balancing, embedding, Qdrant and orchestration. These results are reported separately from real RAG performance, as the brief requires.");
loadSection("real", "8.2 End-to-end performance (real Groq LLM)", "Real runs use the configured Groq model. Only low user levels are meaningful, because the free-tier rate limits are reached quickly.");
push(H2("8.3 External LLM rate limits"));
push(P("Groq enforces per-model limits on requests and tokens per minute and per day, and they change over time and by account tier. The generation service records the limits returned in Groq's `x-ratelimit-*` response headers (Grafana panel \"Provider rate limits\") and retries 429 responses with bounded backoff. Record the values your account reported here: [model], [requests per minute], [tokens per minute], [requests per day]."));

// 9 reliability
push(H1("9. Reliability and fault tolerance"));
push(P("`scripts/fault_tests.py` injects each failure with the Docker CLI against the running stack and checks the expected behaviour with real requests."));
if (faults && faults.length) {
  push(table(
    ["Scenario", "Expected behaviour", "Observed", "Result"],
    faults.map((f) => {
      const observed = Object.entries(f).filter(([k]) => !["scenario", "expected", "passed", "id"].includes(k)).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join("; ");
      return [f.scenario || f.id, f.expected || "", observed.slice(0, 400), f.passed ? "PASS" : "FAIL"];
    }),
    [20, 26, 44, 10],
    17,
  ), gap());
} else {
  push(pending("Fault-injection results.", "`python scripts/fault_tests.py`"));
}
push(table(
  ["Failure", "Mechanism in the system"],
  [
    ["Embedding replica fails", "nginx skips the failed replica (max_fails) and retries the request on another one (proxy_next_upstream); DNS drops stopped containers within 5 s"],
    ["Qdrant node fails", "Shards are replicated twice; retrieval and ingestion fail over to the next node and put the failed node in a cooldown"],
    ["LLM API unavailable", "3 attempts with backoff, then 503 generation_unavailable with the retrieved sources; alert LLMApiFailures"],
    ["Invalid document", "Job marked failed with the reason, file moved to data/failed, metric + alert; worker keeps running"],
    ["Duplicate document", "Content hash registry per collection + Qdrant check; deterministic point IDs"],
    ["High concurrent load", "least_conn balancing and per-replica in-flight limit with fast 503 + Retry-After"],
    ["No relevant context", "Similarity threshold before the LLM and INSUFFICIENT_CONTEXT instruction"],
  ],
  [26, 74],
), gap());

// 10 discussion
push(H1("10. Bottlenecks, limitations and improvements"));
push(H2("10.1 Bottlenecks"));
[
  "**External LLM API:** with a free-tier key, requests and tokens per minute cap end-to-end throughput far below what the services can handle; larger chunks and top-k consume the token budget faster.",
  "**CPU-bound embedding:** query embedding and especially reranking run on CPU; under load the embedding/retrieval replicas reach their CPU limits first (see the CPU figures in section 8).",
  "**OCR during ingestion:** Tesseract is the slowest step (seconds per page). Workers parallelise per document and the text cache avoids repeating OCR.",
].forEach((s) => push(bullet(s)));
push(H2("10.2 Limitations"));
[
  "OCR quality depends on scan quality; misread clause numbers or tables can reduce retrieval quality. Section detection is heuristic.",
  "The single nginx load balancer and single Redis node are single points of failure on one Docker host; in production these would be a managed load balancer and Redis with replicas (or Kubernetes Services).",
  "Docker Compose runs all Qdrant nodes on one machine, so the cluster demonstrates sharding, replication and failover but not real hardware fault domains.",
  "Ragas scores depend on the judge model; with a small free-tier judge, absolute values are noisy. Comparisons between configurations use the same judge and questions.",
  "The similarity threshold is tuned on the evaluation set itself; a held-out set would give an unbiased estimate.",
].forEach((s) => push(bullet(s)));
push(H2("10.3 Improvements"));
[
  "Hybrid dense + sparse (BM25) retrieval for exact clause numbers and policy terms; table-aware OCR (e.g. layout models) for schedules of benefits.",
  "Semantic caching of answers for paraphrased questions; streaming responses to reduce perceived latency.",
  "Kubernetes with HorizontalPodAutoscaler on CPU and in-flight requests; Redis Sentinel; Qdrant nodes on separate machines.",
  "Distributed tracing with OpenTelemetry and Tempo, linked from the request IDs already in the logs.",
  "Scheduled CI evaluation with the quality gate already provided (`eval/check_regression.py`) on every model, prompt or chunking change.",
].forEach((s) => push(bullet(s)));

// 11 bonus
push(H1("11. Bonus features"));
push(table(
  ["Bonus feature", "Status"],
  [
    ["Redis caching", "Implemented: query-embedding cache and answer cache"],
    ["Reranking", "Implemented: optional cross-encoder rerank (experiment 'rerank')"],
    ["Asynchronous ingestion", "Implemented with a Redis list queue and worker pool (not RabbitMQ/Kafka)"],
    ["CI/CD with automated RAG evaluation and regression detection", "Implemented: GitHub Actions (tests, config validation, image build, manual quality-gate job)"],
    ["Document versioning and incremental indexing", "Implemented: content-hash registry, version swap, idempotent upserts"],
    ["Hybrid dense + sparse search", "Not implemented (listed as improvement)"],
    ["Kubernetes + HPA, OpenTelemetry + Tempo", "Not implemented (optional)"],
  ],
  [50, 50],
), gap());

// 12 reproduce
push(H1("12. Reproducing the results"));
[
  "copy .env.example .env      # set GROQ_API_KEY",
  "docker compose up --build -d",
  "python scripts/ingest_all.py",
  "python eval/calibrate_threshold.py        # set ABSTAIN_MIN_SCORE, then: docker compose up -d gateway",
  "python eval/run_eval.py --name baseline",
  "python eval/experiments.py",
  "python loadtest/run_load_tests.py --mode mock && python loadtest/plot_results.py --mode mock",
  "python loadtest/run_load_tests.py --mode real --users 1 10 && python loadtest/plot_results.py --mode real",
  "python scripts/fault_tests.py",
  "cd report && npm install && node build_report.mjs",
].forEach((s) => push(code(s)));

// appendix
if (questions.length) {
  push(new Paragraph({ children: [new PageBreak()] }), H1("Appendix A. Evaluation questions and reference answers"));
  push(table(
    ["ID", "Category", "Question", "Reference answer", "Source"],
    questions.map((q) => [
      q.id,
      q.category.replace(/_/g, " "),
      q.question,
      q.reference_answer || "(to fill from the PDF)",
      (q.sources || []).map((s) => `${s.document}${s.page ? `, p.${s.page}` : ""}${s.section ? `, ${s.section}` : ""}`).join("; ") || "-",
    ]),
    [8, 13, 26, 35, 18],
    17,
  ));
}

// ------------------------------------------------------------------ assemble
const doc = new Document({
  creator: "RAGOps project",
  title: team.title || "RAGOps technical report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: NAVY }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: NAVY }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, color: ACCENT }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }, { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
      { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
    ],
  },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [t("RAGOps technical report  |  page ", { size: 16, color: MUTED }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED, font: FONT })] })] }) },
    children,
  }],
});

const out = path.join(HERE, "Technical_Report.docx");
fs.writeFileSync(out, await Packer.toBuffer(doc));
const missing = [!baseline && "baseline", !(experiments && experiments.length) && "experiments", !load.mock && "load (mock)", !load.real && "load (real)", !faults && "fault tests", !screenshots.length && "screenshots"].filter(Boolean);
console.log(`wrote ${out}`);
console.log(missing.length ? `still not measured: ${missing.join(", ")}` : "all result sections filled");
