"""Generation service: grounded answer from retrieved context via an LLM API.

* Provider "groq" calls Groq's OpenAI-compatible Chat Completions API.
* Provider "mock" simulates an LLM (configurable latency and failure rate) so
  the infrastructure can be load-tested without spending tokens or hitting
  rate limits. Mock results are reported separately from real RAG results.

Reliability: explicit timeout, bounded retries with exponential backoff that
honours Retry-After (capped), and a clean 503 when the API stays unavailable,
which the gateway turns into a graceful error answer.
Observability: tokens, estimated cost, retries, failures and the provider's
own rate-limit headers are exported as Prometheus metrics.
"""
from __future__ import annotations

import asyncio
import random
import re
import time

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

from ragcommon.config import env_float, env_int, env_str
from ragcommon.metrics import (
    LLM_COST,
    LLM_ERRORS,
    LLM_RATE_LIMIT,
    LLM_RETRIES,
    LLM_TOKENS,
    STAGE_LATENCY,
)
from ragcommon.web import create_app

PROVIDER = env_str("LLM_PROVIDER", "groq")  # groq | mock
MODEL = env_str("GROQ_MODEL", "llama-3.3-70b-versatile")
API_KEY = env_str("GROQ_API_KEY", "")
BASE_URL = env_str("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
TIMEOUT_S = env_float("LLM_TIMEOUT_S", 30)
MAX_ATTEMPTS = env_int("LLM_MAX_ATTEMPTS", 3)
MAX_BACKOFF_S = env_float("LLM_MAX_BACKOFF_S", 8)
MAX_OUTPUT_TOKENS = env_int("LLM_MAX_OUTPUT_TOKENS", 512)
TEMPERATURE = env_float("LLM_TEMPERATURE", 0.0)
PRICE_IN = env_float("LLM_PRICE_INPUT_PER_M", 0.59)  # USD per 1M input tokens (check current pricing)
PRICE_OUT = env_float("LLM_PRICE_OUTPUT_PER_M", 0.79)
MOCK_LATENCY_MS = env_float("MOCK_LATENCY_MS", 800)
MOCK_JITTER_MS = env_float("MOCK_JITTER_MS", 200)
MOCK_FAILURE_RATE = env_float("MOCK_FAILURE_RATE", 0.0)

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"
ABSTAIN_MESSAGE = (
    "I could not find enough information in the indexed insurance policy documents to answer this "
    "question, so I will not guess. Please check the full policy wording or contact UBL Insurers."
)
SYSTEM_PROMPT = f"""You are an assistant that answers questions about insurance policies using ONLY the
numbered context passages provided. Rules:
1. Use only facts stated in the context. Never use outside knowledge or guess.
2. Cite every claim with the passage number in square brackets, e.g. [1] or [2][3].
3. If the context does not contain enough information to answer, reply with exactly {ABSTAIN_TOKEN}
   and nothing else. Do this also for questions unrelated to the insurance policies.
4. Quote conditions, limits and exclusions precisely. Keep the answer concise (at most ~180 words)."""

http_client = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT_S, connect=5.0))


async def ready_check() -> dict:
    if PROVIDER == "groq" and not API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    return {"provider": PROVIDER, "model": MODEL if PROVIDER != "mock" else "mock"}


app = create_app("generation", ready_check=ready_check)


class Context(BaseModel):
    n: int
    text: str
    doc_name: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None


class GenerateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    contexts: list[Context]


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    cited: list[int]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    llm_ms: float
    attempts: int


def build_user_prompt(question: str, contexts: list[Context]) -> str:
    parts = []
    for ctx in contexts:
        pages = f"p.{ctx.page_start}" if ctx.page_start == ctx.page_end else f"pp.{ctx.page_start}-{ctx.page_end}"
        header = f"[{ctx.n}] ({ctx.doc_name or 'unknown document'}, {pages}"
        header += f", section: {ctx.section})" if ctx.section else ")"
        parts.append(f"{header}\n{ctx.text.strip()}")
    context_block = "\n\n".join(parts) if parts else "(no context retrieved)"
    return f"Context passages:\n\n{context_block}\n\nQuestion: {question}\n\nAnswer:"


def parse_citations(answer: str, available: int) -> list[int]:
    found = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in found if 1 <= n <= available)


def _record_rate_limits(headers: httpx.Headers) -> None:
    for header, kind in (
        ("x-ratelimit-limit-requests", "limit_requests"),
        ("x-ratelimit-remaining-requests", "remaining_requests"),
        ("x-ratelimit-limit-tokens", "limit_tokens"),
        ("x-ratelimit-remaining-tokens", "remaining_tokens"),
    ):
        value = headers.get(header)
        if value and value.replace(".", "", 1).isdigit():
            LLM_RATE_LIMIT.labels(MODEL, kind).set(float(value))


async def call_groq(messages: list[dict]) -> tuple[str, int, int, int]:
    """Returns (text, input_tokens, output_tokens, attempts)."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    headers = {"Authorization": f"Bearer {API_KEY}"}
    last_reason = "unknown"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = await http_client.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers)
            _record_rate_limits(response.headers)
            if response.status_code == 200:
                data = response.json()
                usage = data.get("usage") or {}
                return (
                    data["choices"][0]["message"]["content"] or "",
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                    attempt,
                )
            last_reason = f"http_{response.status_code}"
            if response.status_code not in (408, 409, 429, 500, 502, 503, 504):
                # auth/validation errors will not fix themselves: fail fast
                LLM_ERRORS.labels(MODEL, last_reason).inc()
                raise HTTPException(502, f"LLM API rejected the request ({response.status_code})")
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else None
        except httpx.TimeoutException:
            last_reason, delay = "timeout", None
        except httpx.TransportError:
            last_reason, delay = "connection", None
        LLM_ERRORS.labels(MODEL, last_reason).inc()
        if attempt == MAX_ATTEMPTS:
            break
        LLM_RETRIES.labels(MODEL).inc()
        backoff = min(MAX_BACKOFF_S, delay if delay is not None else (0.5 * 2 ** (attempt - 1)) + random.random() * 0.3)
        app.state.log.warning(
            "LLM call failed, retrying",
            extra={"reason": last_reason, "attempt": attempt, "backoff_s": round(backoff, 2)},
        )
        await asyncio.sleep(backoff)
    app.state.log.error("LLM API unavailable", extra={"reason": last_reason, "attempts": MAX_ATTEMPTS})
    raise HTTPException(503, f"LLM API unavailable after {MAX_ATTEMPTS} attempts ({last_reason})")


async def call_mock(contexts: list[Context]) -> tuple[str, int, int, int]:
    await asyncio.sleep(max(0.0, random.gauss(MOCK_LATENCY_MS, MOCK_JITTER_MS)) / 1000)
    if random.random() < MOCK_FAILURE_RATE:
        LLM_ERRORS.labels("mock", "simulated").inc()
        raise HTTPException(503, "simulated LLM failure")
    if not contexts:
        return ABSTAIN_TOKEN, 120, 3, 1
    first = re.split(r"(?<=[.!?])\s", contexts[0].text.strip(), maxsplit=1)[0]
    text = f"According to the policy wording, {first[:300]} [1]"
    input_tokens = 120 + sum(len(c.text) for c in contexts) // 4
    return text, input_tokens, len(text) // 4, 1


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(request.question, request.contexts)},
    ]
    model_label = MODEL if PROVIDER == "groq" else "mock"
    start = time.perf_counter()
    if PROVIDER == "mock":
        text, tokens_in, tokens_out, attempts = await call_mock(request.contexts)
    else:
        if not API_KEY:
            raise HTTPException(503, "GROQ_API_KEY is not configured")
        text, tokens_in, tokens_out, attempts = await call_groq(messages)
    elapsed = time.perf_counter() - start
    STAGE_LATENCY.labels("llm").observe(elapsed)

    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000 if PROVIDER == "groq" else 0.0
    LLM_TOKENS.labels(model_label, "input").inc(tokens_in)
    LLM_TOKENS.labels(model_label, "output").inc(tokens_out)
    LLM_COST.labels(model_label).inc(cost)

    abstained = ABSTAIN_TOKEN in text
    answer = ABSTAIN_MESSAGE if abstained else text.strip()
    cited = [] if abstained else parse_citations(answer, len(request.contexts))
    app.state.log.info(
        "generated",
        extra={
            "model": model_label,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "cost_usd": round(cost, 6),
            "llm_ms": round(elapsed * 1000, 2),
            "attempts": attempts,
            "abstained": abstained,
            "cited": cited,
        },
    )
    return GenerateResponse(
        answer=answer,
        abstained=abstained,
        cited=cited,
        model=model_label,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost_usd=round(cost, 8),
        llm_ms=round(elapsed * 1000, 2),
        attempts=attempts,
    )
