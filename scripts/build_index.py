#!/usr/bin/env python3
"""
Pre-build the FAISS vector index so the first API startup is fast.

Usage:
    python scripts/build_index.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from app.rag_pipeline import RAGPipeline
from app.config import settings

if __name__ == "__main__":
    print("Building FAISS index…")
    print(f"  Data path : {settings.DATA_PATH}")
    print(f"  Index path: {settings.VECTOR_STORE_PATH}")
    print(f"  Max rows  : {settings.MAX_ROWS}")
    print(f"  Embedder  : {settings.EMBEDDING_MODEL}")

    pipeline = RAGPipeline()
    pipeline._load_embedder()

    from pathlib import Path
    index_file = Path(settings.VECTOR_STORE_PATH) / "index.faiss"
    if index_file.exists():
        print("\n⚠️  Index already exists. Delete data/vectorstore/ to rebuild.")
        sys.exit(0)

    pipeline._build_index()
    print(f"\n✅ Index built: {pipeline.index_size()} chunks")
