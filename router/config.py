"""Configuration for Router LLM fine-tuning."""

import json
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
TRAIN_DATASET_PATH = BASE_DIR / "scripts" / "dataset" / "output" / "router_sft" / "train.jsonl"
TEST_DATASET_PATH = BASE_DIR / "scripts" / "dataset" / "output" / "router_sft" / "test.jsonl"
# Backward-compatible alias for callers that still expect a single dataset path.
DATASET_PATH = TRAIN_DATASET_PATH
OUTPUT_DIR = BASE_DIR / "outputs" / "router"

# Legacy paths (for backward compatibility)
LEGACY_OUTPUT_DIR = BASE_DIR / "outputs"

# =============================================================================
# Model Configuration
# =============================================================================

MODEL_NAME = "Qwen/Qwen3.5-9B"
MAX_SEQ_LENGTH = 8192
LOAD_IN_4BIT = False
LOAD_IN_8BIT = False

# =============================================================================
# LoRA Configuration
# =============================================================================

LORA_R = 8
LORA_ALPHA = 64
LORA_DROPOUT = 0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "out_proj",
]

# =============================================================================
# Training Configuration
# =============================================================================

BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 50
REPORT_TO = "none"
EVAL_STRATEGY = "no"
SAVE_STRATEGY = "no"
SAVE_MERGED_16BIT = True
OPTIMIZER = "adamw_torch_fused"
USE_GRADIENT_CHECKPOINTING = False
GROUP_BY_LENGTH = True
DATALOADER_NUM_WORKERS = 8

# Dataset split
TEST_SPLIT_RATIO = 0.1
SPLIT_SEED = 42

# =============================================================================
# Inference Configuration
# =============================================================================

MAX_NEW_TOKENS = 8192
EVAL_MAX_NEW_TOKENS = 512
EVAL_BATCH_SIZE = 8
TEMPERATURE = 0.0
DO_SAMPLE = False
THINKING_ENABLED = False
REASONING_EFFORT = "low"
OPENAI_EXTRA_BODY = {
    "reasoning_effort": REASONING_EFFORT,
    "chat_template_kwargs": {"enable_thinking": THINKING_ENABLED},
}

# =============================================================================
# Serving Configuration
# =============================================================================

DEFAULT_MODEL_NAME = "router-qwen3.5-9b"
DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"
GPU_MEMORY_UTILIZATION = 0.4

# =============================================================================
# System Prompt
# =============================================================================

FALLBACK_ROUTER_SYSTEM_PROMPT = (
    "You are the routing model for a Sony electronics store shopping assistant. "
    "Return strict JSON for decision, tool, parameters, reason, screen_change, "
    "frontend_hint, and optional experience fields."
)


def load_router_system_prompt() -> str:
    """Load the canonical router system prompt from the dataset when available."""
    for path in (TRAIN_DATASET_PATH, TEST_DATASET_PATH):
        try:
            with path.open() as f:
                first_row = json.loads(next(f))
            messages = first_row.get("messages", [])
            if messages and messages[0].get("role") == "system":
                return messages[0].get("content", FALLBACK_ROUTER_SYSTEM_PROMPT)
        except Exception:
            continue
    return FALLBACK_ROUTER_SYSTEM_PROMPT


ROUTER_SYSTEM_PROMPT = load_router_system_prompt()
DEFAULT_TEST_QUERY = "show me Sony TV options for PS5 gaming"
