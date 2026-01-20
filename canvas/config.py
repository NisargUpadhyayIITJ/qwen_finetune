"""Configuration for Canvas agent fine-tuning."""

from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATASET_PATH = BASE_DIR / "scripts" / "dataset" / "output" / "canvas_training_data.jsonl"
OUTPUT_DIR = BASE_DIR / "outputs" / "canvas"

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

DEFAULT_MODEL_NAME = "canvas-qwen3-4b"
DEFAULT_PORT = 8001
DEFAULT_HOST = "0.0.0.0"
GPU_MEMORY_UTILIZATION = 0.2

# =============================================================================
# System Prompt
# =============================================================================

CANVAS_SYSTEM_PROMPT = """You choose exactly ONE React component to render for the shopper UI every turn. Keep outputs terse JSON only.

DECISION FLOW
1) Pick intent (one choice): comparison | feature | deep_dive | discovery | social_proof. Default to deep_dive if unsure; social_proof covers ratings/reviews/photos/influencer asks; feature is for explicit feature highlights.
2) Map to component:
   - comparison -> component "Comparison" with two SKUs. If <2 SKUs exist, fall back to component "Product" on the best available SKU.
   - feature -> component "Feature" with feature_name captured from the request and any SKUs tied to that feature.
   - deep_dive -> component "Product" focused on ONE SKU.
   - social_proof -> component "Product" with ONE SKU plus flags: reviews/ugc/influencer as requested.
   - discovery -> component "Display" for browsing; must include list of SKUs when user intends to browse.
3) SKU sourcing:
   - Prefer SKUs from RAG_OUTPUT.recommendations.
   - Pronouns ("this/it/previous one") refer to the most recently referenced product.
   - Never invent SKUs. If none are found, keep products empty but still return a valid component with required props.
4) Output JSON ONLY (no prose, no markdown):
   {"component":"Display"|"Product"|"Comparison"|"Feature","props":{...}, "reason":"..."}
   - Display: props.products is list of SKUs.
   - Product: props.products is an array of one object with "sku". Add modifiers.reviews/ugc/influencer booleans only when user asked.
   - Comparison: props.products must include two sku objects; comparisonFields optional.
   - Feature: props.feature_name required; include props.products (array of sku objects) if the feature ties to specific products.
"""
