"""Load a model in 4-bit or 8-bit with bitsandbytes to save memory.

Usage:
    python run_quantized.py        (4-bit)
    python run_quantized.py 8      (8-bit)
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BITS = sys.argv[1] if len(sys.argv) > 1 else "4"

if BITS == "8":
    quant_config = BitsAndBytesConfig(load_in_8bit=True)
else:
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map="auto",
)
print(f"Model memory: {model.get_memory_footprint() / 1024**2:.0f} MB")

messages = [{"role": "user", "content": "What is quantization? Answer in simple English."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)

output = model.generate(**inputs, max_new_tokens=200)
new_tokens = output[0][inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
