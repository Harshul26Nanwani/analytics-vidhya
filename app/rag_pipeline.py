"""
RAG Pipeline
============
1. Data ingestion   — loads Stack Overflow CSV files, cleans HTML, chunks text
2. Indexing         — embeds chunks with sentence-transformers, stores in FAISS
3. Retrieval        — dense vector search to find relevant Q&A pairs
4. Generation       — Anthropic Claude synthesises a grounded answer

The pipeline is lazy: if a pre-built FAISS index is present on disk it is loaded
directly; otherwise the data is ingested, embedded, and saved.
"""

from __future__ import annotations

import logging
import os
import json
import pickle
import re
import html
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _clean_html(raw: str) -> str:
    """Strip HTML tags and decode entities."""
    if not isinstance(raw, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> List[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks or [text]


# ── Pipeline ──────────────────────────────────────────────────────────────────

class RAGPipeline:
    """Retrieval-Augmented Generation pipeline for Python Q&A."""

    def __init__(self):
        from app.config import settings
        self.settings = settings
        self._ready = False
        self._index = None          # FAISS index
        self._metadata: List[Dict] = []  # parallel list to index rows
        self._embedder = None
        self._anthropic = None
        self._index_path = Path(settings.VECTOR_STORE_PATH)

    # ── Public ────────────────────────────────────────────────────────────────

    def initialize(self):
        """Load or build the vector index, then wire up clients."""
        self._load_embedder()
        self._load_llm()

        index_file = self._index_path / "index.faiss"
        meta_file = self._index_path / "metadata.pkl"

        if index_file.exists() and meta_file.exists():
            logger.info("📂 Loading existing FAISS index from disk…")
            self._load_index(index_file, meta_file)
        else:
            logger.info("🔨 Building FAISS index from dataset…")
            self._build_index()

        self._ready = True
        logger.info(f"✅ Index ready: {len(self._metadata)} chunks")

    def is_ready(self) -> bool:
        return self._ready

    def index_size(self) -> int:
        return len(self._metadata)

    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Retrieve relevant chunks and generate an answer."""
        chunks, scores = self._retrieve(question, top_k=top_k)
        context = self._build_context(chunks)
        answer = self._generate(question, context)

        sources = []
        for chunk, score in zip(chunks, scores):
            sources.append({
                "title": chunk.get("title", "Stack Overflow Q&A"),
                "score": round(float(score), 4),
                "excerpt": chunk.get("body_clean", "")[:400],
                "answer_excerpt": chunk.get("answer_clean", "")[:400] if chunk.get("answer_clean") else None,
                "tags": chunk.get("tags", []),
            })

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model_used": self.settings.LLM_MODEL,
        }

    # ── Private: embedding & LLM setup ────────────────────────────────────────

    def _load_embedder(self):
        logger.info(f"Loading embedder: {self.settings.EMBEDDING_MODEL}")
        from sentence_transformers import SentenceTransformer
        self._embedder = SentenceTransformer(self.settings.EMBEDDING_MODEL)

    def _load_llm(self):
        import anthropic
        api_key = self.settings.ANTHROPIC_API_KEY
        if not api_key:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. "
                "Add it to your .env file or as an environment variable."
            )
        self._anthropic = anthropic.Anthropic(api_key=api_key)

    # ── Private: indexing ──────────────────────────────────────────────────────

    def _build_index(self):
        """Ingest CSV data → chunk → embed → FAISS."""
        import faiss

        records = self._load_dataset()
        logger.info(f"  ↳ {len(records)} Q&A records loaded")

        texts, meta = [], []
        for rec in records:
            # Combine question body + accepted answer for richer context
            q_text = rec.get("title", "") + " " + rec.get("body_clean", "")
            a_text = rec.get("answer_clean", "")
            combined = (q_text + " " + a_text).strip()

            for chunk in _chunk_text(combined, self.settings.CHUNK_SIZE, self.settings.CHUNK_OVERLAP):
                texts.append(chunk)
                meta.append({
                    "title": rec.get("title", ""),
                    "body_clean": rec.get("body_clean", "")[:600],
                    "answer_clean": rec.get("answer_clean", "")[:600],
                    "tags": rec.get("tags", []),
                    "chunk_text": chunk,
                })

        logger.info(f"  ↳ Encoding {len(texts)} chunks…")
        batch = 512
        embeddings = []
        for i in range(0, len(texts), batch):
            embeddings.append(
                self._embedder.encode(texts[i : i + batch], show_progress_bar=False)
            )
            if i % 10000 == 0 and i > 0:
                logger.info(f"    encoded {i}/{len(texts)}")
        emb_matrix = np.vstack(embeddings).astype("float32")

        # Normalise for cosine similarity via inner product
        faiss.normalize_L2(emb_matrix)

        dim = emb_matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_matrix)

        # Persist
        self._index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._index_path / "index.faiss"))
        with open(self._index_path / "metadata.pkl", "wb") as f:
            pickle.dump(meta, f)

        self._index = index
        self._metadata = meta
        logger.info(f"  ↳ Saved index with {index.ntotal} vectors")

    def _load_index(self, index_file: Path, meta_file: Path):
        import faiss
        self._index = faiss.read_index(str(index_file))
        with open(meta_file, "rb") as f:
            self._metadata = pickle.load(f)

    def _load_dataset(self) -> List[Dict]:
        """Load Stack Overflow CSV files and return cleaned records."""
        data_dir = Path(self.settings.DATA_PATH)
        questions_path = data_dir / "Questions.csv"
        answers_path = data_dir / "Answers.csv"

        if not questions_path.exists():
            logger.warning("Dataset not found — using synthetic seed data for demo.")
            return self._seed_data()

        logger.info(f"  ↳ Reading {questions_path}")
        q_df = pd.read_csv(
            questions_path,
            encoding="latin-1",
            nrows=self.settings.MAX_ROWS,
            usecols=["Id", "Title", "Body", "Tags", "Score"],
        )
        q_df.columns = q_df.columns.str.strip()
        q_df = q_df[q_df["Score"] >= 1].reset_index(drop=True)

        a_df = None
        if answers_path.exists():
            logger.info(f"  ↳ Reading {answers_path}")
            a_df = pd.read_csv(
                answers_path,
                encoding="latin-1",
                nrows=self.settings.MAX_ROWS * 3,
                usecols=["ParentId", "Body", "Score"],
            )
            a_df.columns = a_df.columns.str.strip()
            # Keep highest-scored answer per question
            a_df = (
                a_df.sort_values("Score", ascending=False)
                .groupby("ParentId")
                .first()
                .reset_index()
                .rename(columns={"ParentId": "Id", "Body": "AnswerBody"})
            )

        # Merge questions + answers
        if a_df is not None:
            merged = q_df.merge(a_df[["Id", "AnswerBody"]], on="Id", how="left")
        else:
            merged = q_df.copy()
            merged["AnswerBody"] = ""

        records = []
        for _, row in merged.iterrows():
            tags_raw = str(row.get("Tags", ""))
            tags = re.findall(r"<([^>]+)>", tags_raw)
            records.append({
                "title": str(row.get("Title", "")),
                "body_clean": _clean_html(str(row.get("Body", ""))),
                "answer_clean": _clean_html(str(row.get("AnswerBody", ""))),
                "tags": tags,
            })

        return records

    def _seed_data(self) -> List[Dict]:
        """Minimal built-in seed data so the app works without the Kaggle dataset."""
        return [
            {
                "title": "How to read a CSV file in Python?",
                "body_clean": "I want to read a CSV file and process its rows. What is the best approach?",
                "answer_clean": "Use pandas: import pandas as pd; df = pd.read_csv('file.csv'). "
                                "For the standard library use csv.reader from the csv module.",
                "tags": ["python", "pandas", "csv"],
            },
            {
                "title": "List comprehension vs for loop performance",
                "body_clean": "Is a list comprehension faster than a traditional for loop in Python?",
                "answer_clean": "List comprehensions are generally faster because they are optimised at the bytecode level. "
                                "Use timeit to benchmark: [x*2 for x in range(1000)] vs a loop.",
                "tags": ["python", "performance", "list-comprehension"],
            },
            {
                "title": "How to handle exceptions in Python",
                "body_clean": "What is the proper way to catch and handle exceptions?",
                "answer_clean": "Use try/except blocks. Catch specific exceptions: "
                                "try: ... except ValueError as e: print(e). "
                                "Use finally for cleanup and raise to re-raise.",
                "tags": ["python", "exception-handling"],
            },
            {
                "title": "What is a Python decorator?",
                "body_clean": "Can you explain decorators in Python with an example?",
                "answer_clean": "A decorator is a function that wraps another function. "
                                "@my_decorator above a def applies it. "
                                "Use functools.wraps to preserve metadata.",
                "tags": ["python", "decorator"],
            },
            {
                "title": "Difference between == and is in Python",
                "body_clean": "When should I use == vs is for comparison?",
                "answer_clean": "== checks value equality; is checks object identity (same memory address). "
                                "Use is only for None checks: if x is None.",
                "tags": ["python", "comparison"],
            },
        ]

    # ── Private: retrieval & generation ───────────────────────────────────────

    def _retrieve(self, question: str, top_k: int) -> tuple:
        import faiss
        q_vec = self._embedder.encode([question]).astype("float32")
        faiss.normalize_L2(q_vec)
        scores, indices = self._index.search(q_vec, top_k)
        chunks = [self._metadata[i] for i in indices[0] if i >= 0]
        return chunks, scores[0]

    def _build_context(self, chunks: List[Dict]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            body = c.get("body_clean", "")
            ans = c.get("answer_clean", "")
            title = c.get("title", "")
            parts.append(
                f"[Source {i}] Title: {title}\n"
                f"Question body: {body[:300]}\n"
                f"Top answer: {ans[:400]}"
            )
        return "\n\n---\n\n".join(parts)

    def _generate(self, question: str, context: str) -> str:
        system_prompt = (
            "You are a helpful Python programming assistant. "
            "You answer questions about Python based strictly on the provided Stack Overflow context. "
            "Be concise, accurate, and include code examples where helpful. "
            "If the context does not fully answer the question, say so and provide general guidance."
        )
        user_message = (
            f"Stack Overflow context:\n\n{context}\n\n"
            f"---\n\nQuestion: {question}\n\n"
            "Please provide a clear, grounded answer."
        )
        message = self._anthropic.messages.create(
            model=self.settings.LLM_MODEL,
            max_tokens=self.settings.LLM_MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text
