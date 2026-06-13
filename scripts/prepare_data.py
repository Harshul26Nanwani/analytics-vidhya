#!/usr/bin/env python3
"""
Download and prepare the Stack Overflow Python Questions dataset from Kaggle.

Usage:
    python scripts/prepare_data.py

Requirements:
    pip install kaggle
    Set KAGGLE_USERNAME and KAGGLE_KEY env vars (or use ~/.kaggle/kaggle.json)
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

DATA_DIR = Path("data/stackoverflow")
DATASET = "stackoverflow/pythonquestions"


def download_from_kaggle():
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("Installing kaggle…")
        os.system(f"{sys.executable} -m pip install kaggle -q")

    print(f"Downloading {DATASET}…")
    os.makedirs("data/raw", exist_ok=True)
    os.system(f"kaggle datasets download -d {DATASET} -p data/raw --unzip")


def prepare():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw = Path("data/raw")
    for fname in ["Questions.csv", "Answers.csv", "Tags.csv"]:
        src = raw / fname
        if src.exists():
            shutil.copy(src, DATA_DIR / fname)
            print(f"  ✅ Copied {fname}")
        else:
            print(f"  ⚠️  {fname} not found — skipping")

    print(f"\nDataset ready at {DATA_DIR}")


if __name__ == "__main__":
    if "--skip-download" not in sys.argv:
        download_from_kaggle()
    prepare()
