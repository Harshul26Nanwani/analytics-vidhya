"""Pydantic request/response models."""

from typing import List, Optional
from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        example="How do I read a CSV file using pandas?",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of context chunks to retrieve")


class SourceDocument(BaseModel):
    title: str
    score: float = Field(description="Semantic similarity score (0–1)")
    excerpt: str = Field(description="Relevant snippet from the source")
    answer_excerpt: Optional[str] = Field(None, description="Top accepted answer snippet")
    tags: Optional[List[str]] = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceDocument]
    retrieval_method: str = "dense-vector-rag"
    model_used: str


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    model: str
    index_size: int
