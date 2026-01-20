"""
Canvas LLM Fine-tuning Dataset Generator.

Generates training samples for the Canvas LLM that decides which React component
to render for the shopper UI.

Components: Display, Product, Comparison, Feature
Intents: discovery, deep_dive, social_proof, comparison, feature

Usage:
    python canvas_dataset_generator.py [--samples N] [--output PATH]
"""

import argparse
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from canvas_query_templates import (
    get_templates,
    get_fill_values,
    fill_template,
    get_random_template,
    ELECTRONICS_FILL_VALUES,
    BEAUTY_FILL_VALUES,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42
TOTAL_SAMPLES = 25000
ELECTRONICS_RATIO = 0.25  # 25% electronics, 75% beauty

# Sample distribution by intent
INTENT_DISTRIBUTION = {
    "discovery": 0.25,
    "deep_dive": 0.30,
    "social_proof": 0.15,
    "comparison": 0.15,
    "feature": 0.15,
}

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
ELECTRONICS_JSON = PROJECT_ROOT / "product-data.json"
BEAUTY_JSON = PROJECT_ROOT / "product.json"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_FILENAME = "canvas_training_data.jsonl"

# Canvas system prompt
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


# =============================================================================
# PRODUCT LOADER
# =============================================================================

class ProductLoader:
    """Load and manage products from JSON catalogs."""

    def __init__(self, electronics_path: Path, beauty_path: Path, max_products: int = 5000):
        self.electronics: List[Dict[str, Any]] = []
        self.beauty: List[Dict[str, Any]] = []
        self.electronics_by_category: Dict[str, List[Dict[str, Any]]] = {}
        self.beauty_by_category: Dict[str, List[Dict[str, Any]]] = {}
        self._load_products(electronics_path, beauty_path, max_products)

    def _load_products(self, electronics_path: Path, beauty_path: Path, max_products: int) -> None:
        """Load products from JSON files."""
        print("Loading products...")
        start = time.time()

        # Load electronics
        with open(electronics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.electronics = data.get("products", [])
        for product in self.electronics:
            category = product.get("category", "Other")
            if category not in self.electronics_by_category:
                self.electronics_by_category[category] = []
            self.electronics_by_category[category].append(product)

        # Load beauty
        with open(beauty_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        all_beauty = data.get("products", [])
        random.shuffle(all_beauty)
        self.beauty = all_beauty[:max_products]
        for product in self.beauty:
            category = product.get("category", "Other")
            if category not in self.beauty_by_category:
                self.beauty_by_category[category] = []
            self.beauty_by_category[category].append(product)

        elapsed = time.time() - start
        print(f"Loaded {len(self.electronics)} electronics, {len(self.beauty)} beauty products in {elapsed:.2f}s")

    def get_random_product(self, domain: str, category: Optional[str] = None) -> Dict[str, Any]:
        """Get a random product from a domain."""
        if domain == "electronics":
            pool = self.electronics_by_category.get(category, self.electronics) if category else self.electronics
        else:
            pool = self.beauty_by_category.get(category, self.beauty) if category else self.beauty
        return random.choice(pool) if pool else {}

    def get_random_products(self, domain: str, n: int = 3, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get n random products from a domain."""
        if domain == "electronics":
            pool = self.electronics_by_category.get(category, self.electronics) if category else self.electronics
        else:
            pool = self.beauty_by_category.get(category, self.beauty) if category else self.beauty
        return random.sample(pool, min(n, len(pool))) if pool else []


# =============================================================================
# CONTEXT GENERATOR
# =============================================================================

class ContextGenerator:
    """Generate realistic conversation contexts for training samples."""

    def __init__(self, product_loader: ProductLoader):
        self.product_loader = product_loader

    def _slim_product(self, product: Dict[str, Any]) -> Dict[str, Any]:
        """Create a slim product representation for context."""
        return {
            "sku": product.get("sku", ""),
            "title": product.get("title") or product.get("name", ""),
            "brand": product.get("brand", ""),
            "category": product.get("category", ""),
            "price": product.get("price"),
            "rating": product.get("rating"),
        }

    def _generate_timestamp(self, offset_minutes: int = 0) -> str:
        """Generate a realistic timestamp."""
        base = datetime.now() - timedelta(minutes=offset_minutes)
        return base.strftime("%Y-%m-%d %H:%M:%S")

    def generate_empty_context(self) -> Dict[str, Any]:
        """Generate an empty context (new conversation)."""
        return {"recent_conversation": ""}

    def generate_product_context(
        self,
        domain: str,
        num_products: int = 1,
        num_turns: int = 1,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Generate a context with product history."""
        products = self.product_loader.get_random_products(domain, num_products)
        slim_products = [self._slim_product(p) for p in products]

        lines = ["RECENT_TURNS (latest first, user/assistant pairs with timestamps):"]
        
        for i in range(num_turns):
            offset = i * 2
            user_ts = self._generate_timestamp(offset + 1)
            asst_ts = self._generate_timestamp(offset)
            
            if i == 0 and slim_products:
                user_query = random.choice([
                    f"show me {products[0].get('category', 'products').lower()}",
                    "what do you recommend",
                    "show me options",
                ])
                assistant_response = random.choice([
                    "Here are some options I found for you...",
                    "I found these products...",
                    "Take a look at these...",
                ])
            else:
                user_query = random.choice(["tell me more", "what else", "other options"])
                assistant_response = "Here's more information..."

            lines.append(f"{i+1}. [{user_ts}] user: {user_query}")
            lines.append(f"   [{asst_ts}] assistant: {assistant_response}")
            
            if i < len(slim_products):
                product_json = json.dumps(slim_products[i], ensure_ascii=False)
                lines.append(f"   Related Product(s): {product_json}")

        conversation_text = "\n".join(lines)
        return {"recent_conversation": conversation_text}, slim_products

    def generate_rag_output(self, products: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a RAG output context."""
        recommendations = []
        for p in products:
            recommendations.append({
                "sku": p.get("sku", ""),
                "title": p.get("title") or p.get("name", ""),
                "brand": p.get("brand", ""),
                "category": p.get("category", ""),
                "price": p.get("price"),
                "rating": p.get("rating"),
            })
        return {"recommendations": recommendations}


# =============================================================================
# SAMPLE GENERATOR
# =============================================================================

class SampleGenerator:
    """Generate individual training samples."""

    def __init__(self, product_loader: ProductLoader):
        self.product_loader = product_loader
        self.context_gen = ContextGenerator(product_loader)

    def generate_discovery_sample(self, domain: str) -> Dict[str, Any]:
        """Generate a sample for discovery intent -> Display component."""
        # Get products for context
        products = self.product_loader.get_random_products(domain, random.randint(3, 6))
        
        # Build context
        if random.random() > 0.3:
            context, _ = self.context_gen.generate_product_context(domain, 1, 1)
        else:
            context = self.context_gen.generate_empty_context()
        
        rag_output = self.context_gen.generate_rag_output(products)
        
        # Generate query
        template = get_random_template(domain, "discovery")
        fill_values = get_fill_values(domain)
        query = fill_template(template, fill_values, products[0] if products else None)
        
        # Build expected output
        skus = [p.get("sku", "") for p in products if p.get("sku")]
        expected_output = {
            "component": "Display",
            "props": {"products": skus},
            "reason": random.choice([
                "User browsing products",
                "Discovery request",
                "Showing multiple options",
                "Category exploration",
            ])
        }
        
        return self._build_sample(query, context, rag_output, expected_output)

    def generate_deep_dive_sample(self, domain: str) -> Dict[str, Any]:
        """Generate a sample for deep_dive intent -> Product component."""
        products = self.product_loader.get_random_products(domain, random.randint(1, 3))
        context, slim_products = self.context_gen.generate_product_context(domain, len(products), 1)
        rag_output = self.context_gen.generate_rag_output(products)
        
        template = get_random_template(domain, "deep_dive")
        fill_values = get_fill_values(domain)
        query = fill_template(template, fill_values, products[0] if products else None)
        
        target_sku = products[0].get("sku", "") if products else ""
        expected_output = {
            "component": "Product",
            "props": {"products": [{"sku": target_sku}]},
            "reason": random.choice([
                "User wants product details",
                "Deep dive on specific product",
                "Detailed information request",
                "Focus on single product",
            ])
        }
        
        return self._build_sample(query, context, rag_output, expected_output)

    def generate_social_proof_sample(self, domain: str) -> Dict[str, Any]:
        """Generate a sample for social_proof intent -> Product with modifiers."""
        products = self.product_loader.get_random_products(domain, 1)
        context, slim_products = self.context_gen.generate_product_context(domain, 1, 1)
        rag_output = self.context_gen.generate_rag_output(products)
        
        template = get_random_template(domain, "social_proof")
        fill_values = get_fill_values(domain)
        query = fill_template(template, fill_values, products[0] if products else None)
        
        target_sku = products[0].get("sku", "") if products else ""
        
        # Determine modifiers based on query
        modifiers = {}
        query_lower = query.lower()
        if any(word in query_lower for word in ["review", "rating", "star", "feedback"]):
            modifiers["reviews"] = True
        if any(word in query_lower for word in ["photo", "picture", "image", "before", "after"]):
            modifiers["ugc"] = True
        if not modifiers:
            modifiers["reviews"] = True
        
        expected_output = {
            "component": "Product",
            "props": {
                "products": [{"sku": target_sku}],
                "modifiers": modifiers
            },
            "reason": random.choice([
                "User asking for reviews",
                "Social proof request",
                "Customer feedback request",
                "Rating inquiry",
            ])
        }
        
        return self._build_sample(query, context, rag_output, expected_output)

    def generate_comparison_sample(self, domain: str) -> Dict[str, Any]:
        """Generate a sample for comparison intent -> Comparison component."""
        products = self.product_loader.get_random_products(domain, 2)
        context, slim_products = self.context_gen.generate_product_context(domain, 2, 2)
        rag_output = self.context_gen.generate_rag_output(products)
        
        template = get_random_template(domain, "comparison")
        fill_values = get_fill_values(domain)
        query = fill_template(template, fill_values, products[0] if products else None)
        
        skus = [{"sku": p.get("sku", "")} for p in products[:2] if p.get("sku")]
        
        # Ensure we have at least 2 SKUs for comparison
        if len(skus) < 2:
            # Fallback to Product component
            expected_output = {
                "component": "Product",
                "props": {"products": skus or [{"sku": ""}]},
                "reason": "Insufficient products for comparison, showing single product"
            }
        else:
            expected_output = {
                "component": "Comparison",
                "props": {
                    "products": skus,
                    "comparisonFields": random.choice([
                        ["price", "rating"],
                        ["price", "features"],
                        ["specs", "price"],
                    ])
                },
                "reason": random.choice([
                    "User comparing two products",
                    "Comparison request",
                    "Side by side comparison",
                    "Helping user decide",
                ])
            }
        
        return self._build_sample(query, context, rag_output, expected_output)

    def generate_feature_sample(self, domain: str) -> Dict[str, Any]:
        """Generate a sample for feature intent -> Feature component."""
        products = self.product_loader.get_random_products(domain, random.randint(1, 2))
        context, slim_products = self.context_gen.generate_product_context(domain, len(products), 1)
        rag_output = self.context_gen.generate_rag_output(products)
        
        template = get_random_template(domain, "feature")
        fill_values = get_fill_values(domain)
        query = fill_template(template, fill_values, products[0] if products else None)
        
        # Extract feature name from query
        feature_keywords = {
            "electronics": ["gaming", "Dolby", "HDR", "4K", "sound", "picture", "smart", 
                           "voice", "HDMI", "PS5", "surround", "Mini LED", "OLED"],
            "beauty": ["hydrating", "anti-aging", "brightening", "vegan", "cruelty-free",
                       "vitamin C", "retinol", "hyaluronic", "moisturizing", "exfoliating"],
        }
        
        feature_name = "features"
        for keyword in feature_keywords.get(domain, []):
            if keyword.lower() in query.lower():
                feature_name = keyword
                break
        
        skus = [{"sku": p.get("sku", "")} for p in products if p.get("sku")]
        
        expected_output = {
            "component": "Feature",
            "props": {
                "feature_name": feature_name,
                "products": skus
            },
            "reason": random.choice([
                f"User asking about {feature_name}",
                "Feature highlight request",
                "Specific feature inquiry",
                "Feature explanation needed",
            ])
        }
        
        return self._build_sample(query, context, rag_output, expected_output)

    def _build_sample(
        self,
        query: str,
        context: Dict[str, Any],
        rag_output: Dict[str, Any],
        expected_output: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build a complete training sample in OpenAI format."""
        # Build user content
        user_content = f"User query: '{query}'.\n"
        if context.get("recent_conversation"):
            user_content += f"\nCONVERSATION CONTEXT:\n{context['recent_conversation']}\n"
        if rag_output.get("recommendations"):
            user_content += f"\nRETRIEVED PRODUCT CONTEXT:\n{json.dumps(rag_output['recommendations'], ensure_ascii=False)}\n"
        user_content += "\nReturn ONLY the JSON per OUTPUT FORMAT (component + props only)."
        
        assistant_content = json.dumps(expected_output, ensure_ascii=False)

        return {
            "messages": [
                {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
        }


# =============================================================================
# DATASET GENERATOR
# =============================================================================

class DatasetGenerator:
    """Main orchestrator for generating the complete dataset."""

    def __init__(
        self,
        product_loader: ProductLoader,
        total_samples: int = TOTAL_SAMPLES,
        electronics_ratio: float = ELECTRONICS_RATIO
    ):
        self.product_loader = product_loader
        self.sample_gen = SampleGenerator(product_loader)
        self.total_samples = total_samples
        self.electronics_ratio = electronics_ratio

    def generate(self) -> List[Dict[str, Any]]:
        """Generate the complete dataset."""
        samples = []
        
        n_electronics = int(self.total_samples * self.electronics_ratio)
        n_beauty = self.total_samples - n_electronics
        
        print(f"\nGenerating {self.total_samples} samples...")
        print(f"  Electronics: {n_electronics}")
        print(f"  Beauty: {n_beauty}")
        print(f"  Distribution: {INTENT_DISTRIBUTION}\n")
        
        # Generate samples for each domain
        samples.extend(self._generate_domain_samples("electronics", n_electronics))
        samples.extend(self._generate_domain_samples("beauty", n_beauty))
        
        # Shuffle
        random.shuffle(samples)
        print(f"\nTotal samples generated: {len(samples)}")
        return samples

    def _generate_domain_samples(self, domain: str, n_samples: int) -> List[Dict[str, Any]]:
        """Generate samples for a specific domain."""
        samples = []
        
        generators = {
            "discovery": self.sample_gen.generate_discovery_sample,
            "deep_dive": self.sample_gen.generate_deep_dive_sample,
            "social_proof": self.sample_gen.generate_social_proof_sample,
            "comparison": self.sample_gen.generate_comparison_sample,
            "feature": self.sample_gen.generate_feature_sample,
        }
        
        for intent, ratio in INTENT_DISTRIBUTION.items():
            count = int(n_samples * ratio)
            generator = generators[intent]
            
            print(f"Generating {count} {domain} {intent} samples...")
            for i in range(count):
                try:
                    sample = generator(domain)
                    samples.append(sample)
                except Exception as e:
                    print(f"Error generating sample: {e}")
                    continue
                
                if (i + 1) % 1000 == 0:
                    print(f"  Progress: {i + 1}/{count}")
        
        return samples

    def save(self, samples: List[Dict[str, Any]], output_path: Path) -> None:
        """Save samples to JSONL file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"Saved {len(samples)} samples to {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate fine-tuning dataset for Canvas LLM")
    parser.add_argument("--samples", type=int, default=TOTAL_SAMPLES, help="Number of samples to generate")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--electronics-ratio", type=float, default=ELECTRONICS_RATIO, 
                        help="Ratio of electronics samples (default: 0.25)")
    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Determine output path
    output_path = Path(args.output) if args.output else OUTPUT_DIR / OUTPUT_FILENAME

    # Load products
    product_loader = ProductLoader(ELECTRONICS_JSON, BEAUTY_JSON)

    # Generate dataset
    generator = DatasetGenerator(product_loader, args.samples, args.electronics_ratio)
    samples = generator.generate()

    # Save
    generator.save(samples, output_path)

    print("\nDone!")


if __name__ == "__main__":
    main()
