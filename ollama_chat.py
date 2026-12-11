"""Call a model running in Ollama from Python. No extra packages needed.

First run:  ollama pull qwen2.5:0.5b
Then:       python ollama_chat.py "Why is the sky blue?"
"""
import json
import sys
import urllib.request

MODEL_NAME = "qwen2.5:0.5b"
prompt = sys.argv[1] if len(sys.argv) > 1 else "What is a local LLM? Answer in simple English."

body = json.dumps(
    {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
).encode()

request = urllib.request.Request(
    "http://localhost:11434/api/chat",
    data=body,
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(request) as response:
    print(json.load(response)["message"]["content"])
