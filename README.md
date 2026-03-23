# Qwen3 Fine-tuning

Fine-tune Qwen models for specialized LLM tasks using Unsloth and LoRA.

## Modules

| Module | Purpose | Port |
|--------|---------|------|
| `router/` | Tool calling decisions | 8000 |
| `canvas/` | UI component selection | 8001 |

## Setup

```bash
# Create virtual environment
python -m venv tune_venv
source tune_venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Router Module (Tool Calling)

```bash
# Train
python -m router.train

# Train with explicit dataset files
python -m router.train \
  --train-dataset scripts/dataset/output/train.jsonl \
  --test-dataset scripts/dataset/output/test.jsonl

# Serve
python -m router.serve

# Evaluate
python -m router.evaluate --max-samples 100

# Interactive test
python -m router.inference

# API client
python -m router.client --query "show me vitamin c serum"
```

### Canvas Module (UI Components)

```bash
# Train
python -m canvas.train

# Serve
python -m canvas.serve

# Evaluate
python -m canvas.evaluate --max-samples 100

# Interactive test
python -m canvas.inference

# API client
python -m canvas.client --query "show me moisturizers"
```

## Project Structure

```
qwen_finetune/
├── router/                  # Router (tool calling) module
│   ├── config.py
│   ├── train.py
│   ├── serve.py
│   ├── inference.py
│   ├── evaluate.py
│   └── client.py
├── canvas/                  # Canvas (UI component) module
│   ├── config.py
│   ├── train.py
│   ├── serve.py
│   ├── inference.py
│   ├── evaluate.py
│   └── client.py
├── scripts/dataset/         # Dataset generation
└── outputs/                 # Model checkpoints
    ├── router/
    └── canvas/
```

## Configuration

Both modules share similar configuration in their `config.py`:

| Parameter | Default |
|-----------|---------|
| LoRA Rank | 64 |
| Batch Size | 32 |
| Epochs | 5 |
| Learning Rate | 2e-4 |

Router defaults:
- Base model: `Qwen/Qwen3.5-9B`
- Training dataset: `scripts/dataset/output/train.jsonl`
- Test dataset: `scripts/dataset/output/test.jsonl`
- OpenAI-compatible inference: `reasoning_effort="low"` and thinking disabled via `chat_template_kwargs.enable_thinking=false`

## Requirements

- NVIDIA GPU with ≥24GB VRAM (H100 recommended)
- Python 3.10+
- CUDA 12.x
