# 🐍 Python Q&A Assistant

An AI-powered question-answering system that answers Python programming queries
using a **Retrieval-Augmented Generation (RAG)** pipeline grounded in real
Stack Overflow data.

> **Live Demo:** `https://<your-space>.hf.space` _(fill in after deployment)_

---

## Architecture

```
User question
     │
     ▼
┌─────────────┐     dense vector      ┌──────────────────┐
│  FastAPI     │ ──── retrieval ────▶  │  FAISS Index     │
│  /ask        │                       │  (SO embeddings) │
└─────────────┘ ◀── top-k chunks ──── └──────────────────┘
     │
     ▼
┌─────────────────────────────────────────┐
│  Claude (claude-sonnet-4-6)             │
│  system: "answer only from context"     │
│  user:   question + retrieved passages  │
└─────────────────────────────────────────┘
     │
     ▼
  Grounded answer + source citations
```

### Key Components

| Layer | Technology |
|---|---|
| LLM | Anthropic Claude (`claude-sonnet-4-6`) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Vector store | FAISS `IndexFlatIP` (cosine similarity) |
| API framework | FastAPI + Uvicorn |
| Data | Stack Overflow Python Questions (Kaggle) |

---

## Quick Start

### 1 — Clone & install

```bash
git clone https://github.com/<you>/python-qa-assistant.git
cd python-qa-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2 — Configure

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3 — Prepare dataset

Download from Kaggle and place CSVs:

```bash
# Option A — Kaggle CLI (requires ~/.kaggle/kaggle.json)
python scripts/prepare_data.py

# Option B — Manual
# Download from https://www.kaggle.com/datasets/stackoverflow/pythonquestions
# Place Questions.csv and Answers.csv in data/stackoverflow/
```

### 4 — Build FAISS index (one-time, ~10 min for 50 k rows)

```bash
python scripts/build_index.py
```

### 5 — Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Visit the interactive docs: http://localhost:8000/docs

---

## API Reference

### `GET /health`

```json
{
  "status": "healthy",
  "pipeline_ready": true,
  "model": "claude-sonnet-4-6",
  "index_size": 142381
}
```

### `POST /ask`

**Request**

```json
{
  "question": "How do I read a CSV file in Python?",
  "top_k": 5
}
```

**Response**

```json
{
  "question": "How do I read a CSV file in Python?",
  "answer": "You can read a CSV file using pandas: `df = pd.read_csv('file.csv')` ...",
  "sources": [
    {
      "title": "Reading CSV files with pandas",
      "score": 0.891,
      "excerpt": "I want to read a CSV and process rows...",
      "answer_excerpt": "import pandas as pd\ndf = pd.read_csv(...)",
      "tags": ["python", "pandas", "csv"]
    }
  ],
  "retrieval_method": "dense-vector-rag",
  "model_used": "claude-sonnet-4-6"
}
```

---

## Testing

```bash
pytest tests/test_api.py -v
```

The test suite covers:
- `GET /health` — schema & readiness
- 10 diverse Python queries
- Edge cases: empty input, oversized input, off-topic question, wrong field names
- Response-time smoke test

---

## Deployment

### Hugging Face Spaces (recommended free tier)

1. Create a new Space (SDK: Docker or Gradio is fine; we use Docker).
2. Push this repo.
3. Add `ANTHROPIC_API_KEY` in **Settings → Secrets**.
4. The `Dockerfile` handles the rest.

### Render / Railway

```bash
# Set env var ANTHROPIC_API_KEY in the dashboard
# Start command:
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

---

## Scaling to 100+ Concurrent Users

| Concern | Solution |
|---|---|
| **Latency** | Cache embeddings; use async Anthropic client; stream responses |
| **Concurrency** | Multiple Uvicorn workers (`--workers 4`) behind a load balancer |
| **Vector search** | Switch FAISS → Pinecone / Qdrant (managed, horizontally scalable) |
| **LLM cost** | Semantic cache (Redis) — return cached answers for near-duplicate questions |
| **Cold start** | Pre-warm index at build time; store in object storage (S3/GCS) |
| **Observability** | Structured logging, Prometheus metrics, Langfuse for LLM tracing |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(required)_ | Anthropic API key |
| `LLM_MODEL` | `claude-sonnet-4-6` | Claude model string |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `DATA_PATH` | `./data/stackoverflow` | Directory with CSV files |
| `VECTOR_STORE_PATH` | `./data/vectorstore` | FAISS index directory |
| `MAX_ROWS` | `50000` | Max question rows to index |
| `CHUNK_SIZE` | `512` | Words per text chunk |

---

## Project Structure

```
python-qa-assistant/
├── app/
│   ├── main.py            # FastAPI app & routes
│   ├── models.py          # Pydantic schemas
│   ├── rag_pipeline.py    # Ingestion, embedding, retrieval, generation
│   └── config.py          # Settings (pydantic-settings)
├── tests/
│   └── test_api.py        # pytest suite (mocked pipeline)
├── scripts/
│   ├── prepare_data.py    # Download dataset from Kaggle
│   └── build_index.py     # Pre-build FAISS index
├── notebooks/
│   └── test_results.ipynb # 10 documented test queries
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## License

MIT
