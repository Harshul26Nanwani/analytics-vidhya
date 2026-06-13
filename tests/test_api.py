"""
API Test Suite — Python Q&A Assistant
======================================
Run with:  pytest tests/test_api.py -v

Covers:
  - Health endpoint
  - 10 diverse Python question queries
  - Edge cases: empty input, very short input, non-Python question
  - Response schema validation
"""

from __future__ import annotations

import os
import sys
import time
import pytest
from unittest.mock import MagicMock, patch

# ── Ensure the project root is on sys.path ────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Mock the heavy dependencies before importing app ─────────────────────────
# This lets the tests run without a GPU / API key in CI

MOCK_ANSWER = (
    "Based on the Stack Overflow context: you can achieve this in Python "
    "using the standard library. Here is a code example:\n\n"
    "```python\nimport csv\nwith open('file.csv') as f:\n    reader = csv.reader(f)\n"
    "    for row in reader:\n        print(row)\n```"
)


def _make_mock_pipeline():
    mock = MagicMock()
    mock.is_ready.return_value = True
    mock.index_size.return_value = 42_000
    mock.query.return_value = {
        "question": "placeholder",
        "answer": MOCK_ANSWER,
        "sources": [
            {
                "title": "How to read CSV in Python",
                "score": 0.87,
                "excerpt": "Use csv.reader or pandas read_csv…",
                "answer_excerpt": "import pandas as pd; df = pd.read_csv('file.csv')",
                "tags": ["python", "csv", "pandas"],
            }
        ],
        "model_used": "claude-sonnet-4-6",
    }
    return mock


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Return a TestClient with the RAG pipeline mocked."""
    mock_pipeline = _make_mock_pipeline()

    # Patch initialise to a no-op so lifespan doesn't try to load models
    with patch("app.main.RAGPipeline") as MockClass:
        MockClass.return_value = mock_pipeline
        from fastapi.testclient import TestClient
        from app.main import app
        with TestClient(app) as c:
            yield c, mock_pipeline


# ── Health endpoint ───────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        c, _ = client
        resp = c.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client):
        c, _ = client
        data = c.get("/health").json()
        assert "status" in data
        assert "pipeline_ready" in data
        assert "model" in data
        assert "index_size" in data

    def test_health_pipeline_ready(self, client):
        c, _ = client
        data = c.get("/health").json()
        assert data["pipeline_ready"] is True
        assert data["status"] == "healthy"


# ── /ask endpoint — happy-path queries ────────────────────────────────────────

PYTHON_QUERIES = [
    ("Q1 — CSV reading",       "How do I read a CSV file in Python using pandas?"),
    ("Q2 — List comprehension","What is a list comprehension and when should I use it?"),
    ("Q3 — Decorators",        "Can you explain Python decorators with an example?"),
    ("Q4 — Exception handling","What is the best way to handle exceptions in Python?"),
    ("Q5 — *args/**kwargs",    "What is the difference between *args and **kwargs?"),
    ("Q6 — Lambda functions",  "How do lambda functions work in Python?"),
    ("Q7 — Virtual envs",      "How do I create a virtual environment in Python?"),
    ("Q8 — String formatting", "What is the difference between f-strings and .format()?"),
    ("Q9 — Generators",        "How do generators and the yield keyword work in Python?"),
    ("Q10 — Async/await",      "How does async/await work in Python with asyncio?"),
]


@pytest.mark.parametrize("label,question", PYTHON_QUERIES)
class TestAskEndpointHappyPath:
    def test_returns_200(self, client, label, question):
        c, mock = client
        mock.query.return_value = {**mock.query.return_value, "question": question}
        resp = c.post("/ask", json={"question": question})
        assert resp.status_code == 200, f"{label}: unexpected status {resp.status_code}"

    def test_response_schema(self, client, label, question):
        c, mock = client
        mock.query.return_value = {**mock.query.return_value, "question": question}
        data = c.post("/ask", json={"question": question}).json()
        assert "question" in data,  f"{label}: missing 'question'"
        assert "answer" in data,    f"{label}: missing 'answer'"
        assert "sources" in data,   f"{label}: missing 'sources'"
        assert "model_used" in data, f"{label}: missing 'model_used'"

    def test_answer_non_empty(self, client, label, question):
        c, mock = client
        mock.query.return_value = {**mock.query.return_value, "question": question}
        data = c.post("/ask", json={"question": question}).json()
        assert len(data["answer"]) > 10, f"{label}: answer too short"

    def test_sources_list(self, client, label, question):
        c, mock = client
        mock.query.return_value = {**mock.query.return_value, "question": question}
        data = c.post("/ask", json={"question": question}).json()
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) >= 1


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_question_returns_422(self, client):
        c, _ = client
        resp = c.post("/ask", json={"question": ""})
        assert resp.status_code == 422

    def test_whitespace_only_returns_422_or_400(self, client):
        c, _ = client
        resp = c.post("/ask", json={"question": "   "})
        # stripped → empty → 422 from FastAPI validation or 422 from route
        assert resp.status_code in (400, 422)

    def test_very_long_question_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"question": "x" * 1001})
        assert resp.status_code == 422

    def test_top_k_respected(self, client):
        """top_k parameter is forwarded to the pipeline."""
        c, mock = client
        c.post("/ask", json={"question": "What is a tuple?", "top_k": 3})
        call_kwargs = mock.query.call_args
        assert call_kwargs[1].get("top_k") == 3 or call_kwargs[0][1] == 3

    def test_missing_question_field(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "oops wrong field"})
        assert resp.status_code == 422

    def test_non_python_question_still_answers(self, client):
        """The API should not crash on off-topic questions."""
        c, mock = client
        resp = c.post("/ask", json={"question": "What is the capital of France?"})
        assert resp.status_code == 200


# ── Response-time smoke test ──────────────────────────────────────────────────

class TestPerformance:
    def test_ask_responds_within_timeout(self, client):
        """Mocked pipeline should respond in < 1 s."""
        c, _ = client
        start = time.perf_counter()
        c.post("/ask", json={"question": "How do I sort a list in Python?"})
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"Response took {elapsed:.2f}s"
