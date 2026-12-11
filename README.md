# Run an LLM locally

Simple scripts to run a large language model on your own laptop or PC, using Hugging Face or Ollama.

Full guide: https://blog.sudeshkar.tech/blog/how-to-run-llm-locally

## Ollama (easiest)

Install it on Windows (PowerShell):

```powershell
irm https://ollama.com/install.ps1 | iex
```

Then:

```bash
ollama run qwen2.5:0.5b
python ollama_chat.py "Why is the sky blue?"
```

## Hugging Face with Python

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

NVIDIA GPU on Windows: install the CUDA build of PyTorch first. Get the exact command for your machine from https://pytorch.org/get-started/locally/

```bash
pip install -r requirements.txt
python download_model.py
python run_model.py
python run_quantized.py        # 4-bit
python run_quantized.py 8      # 8-bit
```

| File | What it does |
| --- | --- |
| `download_model.py` | Downloads a model with `snapshot_download` |
| `run_model.py` | Chats with the model using `pipeline` |
| `run_quantized.py` | Loads the model in 4-bit or 8-bit |
| `ollama_chat.py` | Calls the local Ollama API |

The default model is `Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB).
