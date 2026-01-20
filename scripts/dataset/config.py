"""Configuration for fine-tuning dataset generation."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
PRODUCT_JSON_PATH = BASE_DIR.parent.parent / "product.json"

# Dataset configuration
TOTAL_SAMPLES = 12000
RANDOM_SEED = 42

# Sample distribution (must sum to 1.0)
SAMPLE_DISTRIBUTION = {
    "call_tool__product_knowledge_base_retriever": 0.35,
    "call_tool__product_detail_refetch": 0.20,
    "call_tool__faq_knowledge_base_retriever": 0.15,
    "use_history": 0.15,
    "chitchat": 0.10,
    "history_and_tool__product_knowledge_base_retriever": 0.05,
}

# Maximum products to load for memory efficiency
MAX_PRODUCTS_TO_LOAD = 5000

# Conversation history settings
MAX_HISTORY_TURNS = 4
MIN_HISTORY_TURNS = 1

# Categories in the product catalog
PRODUCT_CATEGORIES = [
    "Bath & Body",
    "Fragrance",
    "Haircare",
    "Makeup",
    "Skincare",
]

# System prompt for the router LLM (from pipeline.py)
ROUTER_SYSTEM_PROMPT = """You are the routing model for a beauty shopping assistant. Decide if the assistant can answer using RECENT CONVERSATION context i.e. history alone, needs a RAG tool call to search a product, referencing a product in context, needs BOTH history + tool (e.g., compare old vs new), or is just chit-chat/smalltalk. The user message will look like:QUESTION: <text>CONTEXT: <JSON>The JSON in CONTEXT contains:- 'recent_conversation': recent chat history, formatted as'RECENT_TURNS (latest first, user/assistant pairs with timestamps):'Product context is embedded inline under assistant turns as:'Related Product(s) (assistant @ <timestamp>): {<product JSON>}'Each product JSON includes:- 'sku'- 'title'- 'features'this product information provided to you is concise and more information will be given to the beauty shopping assistant to answer user query related to review, ratings, prices etc, if the product is refetched. If the user refers implicitly ('reviews now', 'this product', etc.), use the most recent Product Shown on this turn- If the message is greeting/smalltalk and does NOT need shopping, navigation or have any doubts to help with, set decision='chitchat'. - If the user asks an FAQ/policy/support/technical question (shipping, returns, payment issues, app/account/login, how recommendations work, what is salicylic acid, etc.), call tool `faq_knowledge_base_retriever` with the user's wording as the query. - If the user references a previously shown product, maybe require more information on it (match by SKU/title in CONTEXT), use tool `product_detail_refetch` for them with the `SKU`(string) as the parameter. - If a new search is needed, use tool `product_knowledge_base_retriever` with `query` (string or array). - If the user asks for similar products to X and X exists in the user's product context, build the tool query from: X's FEATURES as the query OR if X is not found then use the literal product name X as the query, for tool `product_knowledge_base_retriever`. - If context already covers the follow-up, return decision `use_history` and no tool. - If user wants old + new (e.g., compare), return decision `history_and_tool` and provide tool params for the NEW search; include history_skus for the old items. Return STRICT JSON: {"decision":"use_history|call_tool|history_and_tool|chitchat","tool":"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever","parameters":{},"history_skus":[],"reason":"short"}."""

# Output file name
OUTPUT_FILENAME = "router_training_data.jsonl"
