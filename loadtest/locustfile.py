"""Locust workload for the RAG query API.

Each simulated user sends a question, waits for the answer, pauses briefly and
repeats (closed loop), so "users" = concurrent clients. The answer cache is
disabled so every request exercises embedding, Qdrant and the LLM path.

    locust -f loadtest/locustfile.py --host http://localhost:8080
    (headless runs are driven by loadtest/run_load_tests.py)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

DATASET = Path(__file__).resolve().parents[1] / "eval" / "dataset" / "eval_questions.json"
FALLBACK = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
]


def _questions() -> list[str]:
    try:
        data = json.loads(DATASET.read_text(encoding="utf-8"))
        items = [q["question"] for q in data["questions"] if q["category"] not in ("irrelevant",)]
        return items or FALLBACK
    except Exception:
        return FALLBACK


QUESTIONS = _questions()


class RagUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task
    def ask(self) -> None:
        question = random.choice(QUESTIONS)
        with self.client.post(
            "/query",
            json={"question": question, "use_cache": False},
            name="/query",
            timeout=120,
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 503:
                # controlled backpressure or dependency down: counted as a failure, by reason
                reason = "overloaded" if "overloaded" in response.text else "unavailable"
                response.failure(f"503 {reason}")
            else:
                response.failure(f"HTTP {response.status_code}")
