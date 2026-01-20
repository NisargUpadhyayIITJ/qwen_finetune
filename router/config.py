"""Configuration for Router LLM fine-tuning."""

from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATASET_PATH = BASE_DIR / "scripts" / "dataset" / "output" / "router_training_data.jsonl"
OUTPUT_DIR = BASE_DIR / "outputs" / "router"

# Legacy paths (for backward compatibility)
LEGACY_OUTPUT_DIR = BASE_DIR / "outputs"

# =============================================================================
# Model Configuration
# =============================================================================

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
MAX_SEQ_LENGTH = 4096
LOAD_IN_4BIT = False  # Using 16-bit for H100
LOAD_IN_8BIT = False

# =============================================================================
# LoRA Configuration
# =============================================================================

LORA_R = 64
LORA_ALPHA = 64
LORA_DROPOUT = 0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# =============================================================================
# Training Configuration
# =============================================================================

BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-4
NUM_EPOCHS = 5
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01

# Dataset split
TEST_SPLIT_RATIO = 0.1
SPLIT_SEED = 42

# =============================================================================
# Inference Configuration
# =============================================================================

MAX_NEW_TOKENS = 512

# =============================================================================
# Serving Configuration
# =============================================================================

DEFAULT_MODEL_NAME = "router-qwen3-4b"
DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"
GPU_MEMORY_UTILIZATION = 0.2

# =============================================================================
# System Prompt
# =============================================================================

ROUTER_SYSTEM_PROMPT = """You are the routing model for a beauty shopping assistant. Decide if the assistant can answer using RECENT CONVERSATION context i.e. history alone, needs a RAG tool call to search a product, referencing a product in context, needs BOTH history + tool (e.g., compare old vs new), or is just chit-chat/smalltalk.

Return STRICT JSON: {"decision":"use_history|call_tool|history_and_tool|chitchat","tool":"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever","parameters":{},"history_skus":[],"reason":"short"}."""
