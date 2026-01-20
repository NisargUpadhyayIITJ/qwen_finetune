# Qwen3 Router Fine-tuning

Fine-tune Qwen3-4B-Instruct for tool-calling routing decisions in a beauty shopping assistant.

## Overview

This project fine-tunes the Qwen3-4B-Instruct model using LoRA to act as a router, deciding:
- `use_history` - Answer from conversation context
- `call_tool` - Query a knowledge base or refetch product details
- `history_and_tool` - Combine history with new tool calls
- `chitchat` - Handle small talk

## Setup

```bash
# Create virtual environment
python -m venv tune_venv
source tune_venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Fine-tune the Model

```bash
python finetune_qwen3.py
```

Outputs:
- `outputs/lora_adapter/` - LoRA adapter weights
- `outputs/merged_16bit/` - Merged full model

### 2. Serve with vLLM

```bash
# Serve merged model
python serve_vllm.py --port 8000

# Or serve with LoRA adapter
python serve_vllm.py --use-lora --port 8000
```

### 3. Test the Model

```bash
# Interactive inference
python inference.py

# Batch evaluation
python evaluate_model.py --max-samples 100

# API client
python client_example.py --query "show me vitamin c serum"
```

## Scripts

| Script | Description |
|--------|-------------|
| `finetune_qwen3.py` | Fine-tune Qwen3 with LoRA on the router dataset |
| `serve_vllm.py` | Serve the model via vLLM's OpenAI-compatible API |
| `inference.py` | Interactive testing with dataset samples |
| `evaluate_model.py` | Evaluate model accuracy on held-out test set |
| `client_example.py` | Example client for the vLLM API |

## Configuration

Edit `finetune_qwen3.py` to adjust:
- `LORA_R` - LoRA rank (default: 64)
- `BATCH_SIZE` - Training batch size (default: 32)
- `NUM_EPOCHS` - Training epochs (default: 5)
- `LEARNING_RATE` - Learning rate (default: 2e-4)

## Requirements

- NVIDIA GPU with ≥24GB VRAM (H100 recommended)
- Python 3.10+
- CUDA 12.x

## License

MIT
