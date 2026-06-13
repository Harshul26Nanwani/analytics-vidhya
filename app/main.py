"""
Python Q&A Assistant — FastAPI Application
RAG-based system for answering Python programming questions
using the Stack Overflow Python Questions dataset.
"""

import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.models import QuestionRequest, AnswerResponse, HealthResponse
from app.rag_pipeline import RAGPipeline
from app.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Global pipeline instance
rag_pipeline: RAGPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG pipeline on startup."""
    global rag_pipeline
    logger.info("🚀 Starting Python Q&A Assistant...")
    try:
        rag_pipeline = RAGPipeline()
        rag_pipeline.initialize()
        logger.info("✅ RAG pipeline ready")
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG pipeline: {e}")
        raise
    yield
    logger.info("🛑 Shutting down...")


app = FastAPI(
    title="Python Q&A Assistant",
    description=(
        "An AI-powered system that answers Python programming questions "
        "using a RAG pipeline grounded in Stack Overflow data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{(time.perf_counter() - start):.4f}s"
    return response


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health_check():
    """Liveness / readiness probe."""
    pipeline_ready = rag_pipeline is not None and rag_pipeline.is_ready()
    return HealthResponse(
        status="healthy" if pipeline_ready else "degraded",
        pipeline_ready=pipeline_ready,
        model=settings.LLM_MODEL,
        index_size=rag_pipeline.index_size() if pipeline_ready else 0,
    )


@app.post("/ask", response_model=AnswerResponse, tags=["QA"])
async def ask_question(payload: QuestionRequest):
    """
    Ask a Python programming question.

    Returns a grounded answer with source passages retrieved from
    the Stack Overflow Python dataset.
    """
    if rag_pipeline is None or not rag_pipeline.is_ready():
        raise HTTPException(status_code=503, detail="RAG pipeline not ready. Try again shortly.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    logger.info(f"📥 Question: {question[:120]}")

    try:
        result = rag_pipeline.query(question, top_k=payload.top_k)
    except Exception as exc:
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=str(exc))

    logger.info(f"📤 Answer ({len(result['answer'])} chars), sources={len(result['sources'])}")
    return AnswerResponse(**result)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
