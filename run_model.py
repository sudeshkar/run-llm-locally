"""Chat with a local Hugging Face model. Uses the GPU if you have one, else the CPU.

Usage:
    python run_model.py
    python run_model.py "Explain what an API is in two lines"
"""
import sys

from transformers import pipeline

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

prompt = sys.argv[1] if len(sys.argv) > 1 else "What is a local LLM? Answer in simple English."

# Change the task (for example "image-text-to-text") when you change the type of model.
pipe = pipeline("text-generation", model=MODEL_NAME, device_map="auto")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt},
]

# max_new_tokens limits how long the answer can be.
output = pipe(messages, max_new_tokens=200)
print(output[0]["generated_text"][-1]["content"])
