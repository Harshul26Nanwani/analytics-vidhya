"""
Hugging Face Spaces entry point.
Spaces expects a file named app.py at root.
"""

import uvicorn
from app.main import app  # re-export so HF picks it up

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=7860, reload=False)
