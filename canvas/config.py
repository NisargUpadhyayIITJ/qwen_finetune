"""Configuration for Canvas agent fine-tuning."""

from __future__ import annotations

import os
from pathlib import Path


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# Paths
# =============================================================================

MODULE_DIR = Path(__file__).resolve().parent
BASE_DIR = MODULE_DIR.parent
SOURCE_REPO_ROOT = Path(
    os.getenv("CANVAS_SOURCE_REPO", "/mnt/volume-2-franklin/supervaisor_rag_pilot")
).resolve()

DATA_DIR = BASE_DIR / "data" / "canvas"
TRAIN_DATASET_PATH = DATA_DIR / "canvas_train.jsonl"
TEST_DATASET_PATH = DATA_DIR / "canvas_test.jsonl"
ALL_DATASET_PATH = DATA_DIR / "canvas_all.jsonl"
DATASET_SUMMARY_PATH = DATA_DIR / "canvas_dataset_summary.json"

SEED_LOGS_PATH = SOURCE_REPO_ROOT / "logs.jsonl"
CATALOG_PATH = SOURCE_REPO_ROOT / "product-data.json"
OUTPUT_DIR = BASE_DIR / "outputs" / "canvas"

# Backwards-compatible alias for scripts that expect one dataset path.
DATASET_PATH = TRAIN_DATASET_PATH

# =============================================================================
# Dataset generation
# =============================================================================

TRAIN_TARGET_SIZE = int(os.getenv("CANVAS_TRAIN_TARGET_SIZE", "20000"))
TEST_TARGET_SIZE = int(os.getenv("CANVAS_TEST_TARGET_SIZE", "2000"))
DATASET_SEED = int(os.getenv("CANVAS_DATASET_SEED", "42"))

# =============================================================================
# Model Configuration
# =============================================================================

MODEL_NAME = os.getenv("CANVAS_MODEL_NAME", "Qwen/Qwen3.5-9B")
CHAT_TEMPLATE = os.getenv("CANVAS_CHAT_TEMPLATE", "qwen3-instruct")
MAX_SEQ_LENGTH = int(os.getenv("CANVAS_MAX_SEQ_LENGTH", "3072"))
TRAIN_MAX_SEQ_LENGTH = int(os.getenv("CANVAS_TRAIN_MAX_SEQ_LENGTH", str(MAX_SEQ_LENGTH)))
LOAD_IN_4BIT = _env_flag("CANVAS_LOAD_IN_4BIT", True)
LOAD_IN_8BIT = _env_flag("CANVAS_LOAD_IN_8BIT", False)

# =============================================================================
# LoRA Configuration
# =============================================================================

LORA_R = int(os.getenv("CANVAS_LORA_R", "32"))
LORA_ALPHA = int(os.getenv("CANVAS_LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.getenv("CANVAS_LORA_DROPOUT", "0.05"))
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# =============================================================================
# Training Configuration
# =============================================================================

BATCH_SIZE = int(os.getenv("CANVAS_BATCH_SIZE", "2"))
EVAL_BATCH_SIZE = int(os.getenv("CANVAS_EVAL_BATCH_SIZE", "1"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("CANVAS_GRADIENT_ACCUMULATION", "8"))
LEARNING_RATE = float(os.getenv("CANVAS_LEARNING_RATE", "1e-4"))
NUM_EPOCHS = int(os.getenv("CANVAS_NUM_EPOCHS", "1"))
WARMUP_RATIO = float(os.getenv("CANVAS_WARMUP_RATIO", "0.03"))
WEIGHT_DECAY = float(os.getenv("CANVAS_WEIGHT_DECAY", "0.01"))
LOGGING_STEPS = int(os.getenv("CANVAS_LOGGING_STEPS", "20"))
SAVE_STRATEGY = os.getenv("CANVAS_SAVE_STRATEGY", "epoch")
EVAL_STRATEGY = os.getenv("CANVAS_EVAL_STRATEGY", "no")
SAVE_TOTAL_LIMIT = int(os.getenv("CANVAS_SAVE_TOTAL_LIMIT", "3"))
REPORT_TO = [item for item in os.getenv("CANVAS_REPORT_TO", "none").split(",") if item and item.lower() != "none"]
RANDOM_SEED = int(os.getenv("CANVAS_RANDOM_SEED", "42"))
TRAIN_EVAL_LIMIT = int(os.getenv("CANVAS_TRAIN_EVAL_LIMIT", "128"))
DATALOADER_NUM_WORKERS = int(os.getenv("CANVAS_DATALOADER_NUM_WORKERS", "2"))
DATALOADER_PIN_MEMORY = _env_flag("CANVAS_DATALOADER_PIN_MEMORY", True)
DATALOADER_PERSISTENT_WORKERS = _env_flag("CANVAS_DATALOADER_PERSISTENT_WORKERS", True)
GRADIENT_CHECKPOINTING_MODE = os.getenv("CANVAS_GRADIENT_CHECKPOINTING", "unsloth").strip().lower()
AUTO_FIND_BATCH_SIZE = _env_flag("CANVAS_AUTO_FIND_BATCH_SIZE", True)
COMPLETION_ONLY_LOSS = _env_flag("CANVAS_COMPLETION_ONLY_LOSS", True)
ACTIVATION_OFFLOADING = _env_flag("CANVAS_ACTIVATION_OFFLOADING", False)

# Retained for older helpers.
TEST_SPLIT_RATIO = 0.1
SPLIT_SEED = RANDOM_SEED

# =============================================================================
# Inference Configuration
# =============================================================================

MAX_NEW_TOKENS = int(os.getenv("CANVAS_MAX_NEW_TOKENS", "512"))

# =============================================================================
# Serving Configuration
# =============================================================================

DEFAULT_MODEL_NAME = os.getenv("CANVAS_SERVED_MODEL_NAME", "canvas-qwen3.5-9b")
DEFAULT_PORT = int(os.getenv("CANVAS_DEFAULT_PORT", "8001"))
DEFAULT_HOST = os.getenv("CANVAS_DEFAULT_HOST", "0.0.0.0")
GPU_MEMORY_UTILIZATION = float(os.getenv("CANVAS_GPU_MEMORY_UTILIZATION", "0.85"))

# =============================================================================
# System Prompt
# =============================================================================

CANVAS_SYSTEM_PROMPT = """You are the frontend planning model for SAM.
Choose exactly one component and return terse JSON only.

Output schema:
{
  "component": "Display" | "Product" | "Comparison" | "Feature",
  "props": {...},
  "navigation": {...},
  "form_preferences": null | {"tool":"save_tv_form_preferences","saved":{...},"deferred":true|false,"reason":"..."},
  "experience": null | {"experience_id":"..."},
  "reason": "short explanation"
}
"""
