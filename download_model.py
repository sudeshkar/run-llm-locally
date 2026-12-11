"""Download a model from Hugging Face to your machine.

Usage:
    python download_model.py
    python download_model.py Qwen/Qwen2.5-1.5B-Instruct
"""
import sys

from huggingface_hub import snapshot_download

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"

path = snapshot_download(repo_id=MODEL_NAME)
print(f"Downloaded {MODEL_NAME} to: {path}")
