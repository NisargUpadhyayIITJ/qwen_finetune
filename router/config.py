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
#
# FIX 1: LORA_ALPHA was 64 with LORA_R=8, giving an effective scale of 8×.
#         This caused extremely large adapter updates that overwhelmed the base
#         model weights and degraded performance below baseline.
#         Rule: always set alpha == r so effective scale = alpha/r = 1.0.
#
# FIX 2: LORA_R increased from 8 → 16. The routing task requires the model to
#         learn ~8 decision branches × multiple tool/hint/experience combos from
#         a 1200-token system prompt. r=8 was too low for this output complexity.
# =============================================================================

LORA_R = 16          # was 8 — increased for routing task complexity
LORA_ALPHA = 16      # was 64 — must equal LORA_R so scale = alpha/r = 1.0
LORA_DROPOUT = 0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "out_proj",
]

# =============================================================================
# Training Configuration
#
# FIX 3: LEARNING_RATE dropped from 2e-4 → 2e-5.
#         Combined with the old alpha/r=8 scale, the effective update magnitude
#         was 2e-4 × 8 = 1.6e-3 — far too large for a 9B model. At alpha=r=1.0,
#         2e-5 is a safe LoRA LR for this model size.
#
# FIX 4: lr_scheduler_type changed from "linear" → "cosine".
#         Cosine decay maintains a stable LR longer before dropping, giving the
#         model more opportunity to learn the routing signal.
#
# FIX 5: warmup_ratio increased from 0.03 → 0.05 to protect early steps.
#
# FIX 6: NUM_EPOCHS increased from 1 → 3.
#         The system prompt is dense (routing rules + 8 experience triggers +
#         5 frontend_hints). One epoch at a lower LR is insufficient. Early
#         stopping (load_best_model_at_end) ensures we always save the best ckpt.
#
# FIX 7: EVAL_STRATEGY changed from "no" → "steps" so we can detect divergence
#         and use load_best_model_at_end=True to save the best checkpoint.
# =============================================================================

BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-5            # was 2e-4 — 10× reduction for 9B LoRA stability
NUM_EPOCHS = 3                  # was 1 — need more passes given lower LR
WARMUP_RATIO = 0.05             # was 0.03 — slightly more warmup at lower LR
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 50
EVAL_STEPS = 100                # evaluate every 100 steps to catch divergence early
REPORT_TO = "none"
EVAL_STRATEGY = "steps"         # was "no" — enables early stopping & best-ckpt saving
SAVE_STRATEGY = "steps"         # was "no" — save at eval points so best can be loaded
SAVE_STEPS = 100                # align with EVAL_STEPS
METRIC_FOR_BEST_MODEL = "eval_loss"
LOAD_BEST_MODEL_AT_END = True   # automatically use the best checkpoint after training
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