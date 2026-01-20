"""
Fine-tuning dataset generator for Router LLM.

Generates training samples for the tool-calling router model that decides:
- call_tool (product_knowledge_base_retriever, product_detail_refetch, faq_knowledge_base_retriever)
- use_history
- history_and_tool
- chitchat

Usage:
    python router_dataset_generator.py [--samples N] [--output PATH]
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    MAX_HISTORY_TURNS,
    MAX_PRODUCTS_TO_LOAD,
    MIN_HISTORY_TURNS,
    OUTPUT_DIR,
    OUTPUT_FILENAME,
    PRODUCT_JSON_PATH,
    RANDOM_SEED,
    ROUTER_SYSTEM_PROMPT,
    SAMPLE_DISTRIBUTION,
    TOTAL_SAMPLES,
)
from faq_questions import get_random_faq_question
from query_templates import (
    FEATURES,
    PRODUCT_TYPES,
    fill_template,
    get_random_template,
)


class ProductLoader:
    """Load and manage products from the JSON catalog."""

    def __init__(self, json_path: Path, max_products: int = MAX_PRODUCTS_TO_LOAD):
        self.products: List[Dict[str, Any]] = []
        self.products_by_category: Dict[str, List[Dict[str, Any]]] = {}
        self.brands: List[str] = []
        self._load_products(json_path, max_products)

    def _load_products(self, json_path: Path, max_products: int) -> None:
        """Load products from JSON file."""
        print(f"Loading products from {json_path}...")
        start = time.time()

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        all_products = data.get("products", [])
        
        # Shuffle and limit for memory efficiency
        random.shuffle(all_products)
        self.products = all_products[:max_products]

        # Index by category
        for product in self.products:
            category = product.get("category", "Other")
            if category not in self.products_by_category:
                self.products_by_category[category] = []
            self.products_by_category[category].append(product)
            
            # Collect brands
            brand = product.get("brand")
            if brand and brand not in self.brands:
                self.brands.append(brand)

        elapsed = time.time() - start
        print(f"Loaded {len(self.products)} products in {elapsed:.2f}s")
        print(f"Categories: {list(self.products_by_category.keys())}")

    def get_random_product(self, category: Optional[str] = None) -> Dict[str, Any]:
        """Get a random product, optionally from a specific category."""
        if category and category in self.products_by_category:
            return random.choice(self.products_by_category[category])
        return random.choice(self.products)

    def get_random_products(self, n: int = 3, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get n random products."""
        pool = self.products_by_category.get(category, self.products) if category else self.products
        return random.sample(pool, min(n, len(pool)))

    def get_random_brand(self) -> str:
        """Get a random brand name."""
        return random.choice(self.brands) if self.brands else "Sephora Collection"


class ConversationContextGenerator:
    """Generate realistic conversation contexts for training samples."""

    def __init__(self, product_loader: ProductLoader):
        self.product_loader = product_loader

    def _slim_product(self, product: Dict[str, Any]) -> Dict[str, Any]:
        """Create a slim product representation for context."""
        features = []
        specs = product.get("specification", [])
        for spec in specs:
            for item in spec.get("items", []):
                if item.get("label") == "Features":
                    features = [f.strip() for f in item.get("value", "").split(",") if f.strip()]
                    break

        return {
            "sku": product.get("sku", ""),
            "title": product.get("title", ""),
            "features": features[:5],  # Limit features
        }

    def _generate_timestamp(self, offset_minutes: int = 0) -> str:
        """Generate a realistic timestamp."""
        base = datetime.now() - timedelta(minutes=offset_minutes)
        return base.strftime("%Y-%m-%d %H:%M:%S")

    def generate_empty_context(self) -> Dict[str, Any]:
        """Generate an empty context (new conversation)."""
        return {"recent_conversation": ""}

    # Diverse summary templates for OLDER_CONTEXT_SUMMARY
    SUMMARY_TEMPLATES = [
        "User has been browsing skincare and makeup products.",
        "User is interested in anti-aging products and has sensitive skin.",
        "User has been looking for gift ideas for a friend.",
        "User mentioned having oily skin and looking for mattifying products.",
        "User is building a skincare routine and has already discussed cleansers.",
        "User has been comparing different fragrance options.",
        "User is looking for cruelty-free and vegan beauty products.",
        "User mentioned budget concerns and prefers affordable options.",
        "User has been exploring haircare products for damaged hair.",
        "User previously discussed moisturizers and is now looking at serums.",
        "User expressed interest in Korean beauty products.",
        "User has been browsing holiday gift sets.",
        "User mentioned they have dry skin and need hydrating products.",
        "User is looking for travel-size products for an upcoming trip.",
        "User has been comparing luxury and drugstore alternatives.",
        "User previously asked about ingredients like retinol and vitamin C.",
        "User is interested in building a minimal skincare routine.",
        "User mentioned acne concerns and is looking for treatments.",
        "User has been browsing the new arrivals section.",
        "User is looking for products suitable for mature skin.",
    ]

    def generate_product_context(
        self, 
        num_products: int = 1, 
        num_turns: int = 1,
        include_summary: bool = False,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Generate a context with product history.
        
        Args:
            num_products: Number of products to include in context
            num_turns: Number of conversation turns
            include_summary: If True, ALWAYS include OLDER_CONTEXT_SUMMARY
        
        Returns:
            Tuple of (context_dict, list of products shown)
        """
        products = self.product_loader.get_random_products(num_products)
        slim_products = [self._slim_product(p) for p in products]

        lines = ["RECENT_TURNS (latest first, user/assistant pairs with timestamps):"]
        
        for i in range(num_turns):
            offset = i * 2
            user_ts = self._generate_timestamp(offset + 1)
            asst_ts = self._generate_timestamp(offset)
            
            # Generate realistic user/assistant turns
            if i == 0 and slim_products:
                user_query = random.choice([
                    f"show me {products[0].get('category', 'skincare').lower()} products",
                    f"looking for {random.choice(FEATURES)} products",
                    "recommend something good",
                ])
                assistant_response = random.choice([
                    "Here are some options I found for you...",
                    "I found these great products...",
                    "Take a look at these recommendations...",
                ])
            else:
                user_query = random.choice([
                    "tell me more", "what else", "any other options",
                ])
                assistant_response = random.choice([
                    "Sure, here's more information...",
                    "Let me show you more...",
                ])

            lines.append(f"{i+1}. [{user_ts}] user: {user_query}")
            lines.append(f"   [{asst_ts}] assistant: {assistant_response}")
            
            if i < len(slim_products):
                product_json = json.dumps(slim_products[i], ensure_ascii=False)
                lines.append(f"   Related Product(s) (assistant @ {asst_ts}): {product_json}")

        # Always include summary when requested (for 50% distribution control)
        if include_summary:
            lines.append("OLDER_CONTEXT_SUMMARY (background only):")
            lines.append(random.choice(self.SUMMARY_TEMPLATES))

        conversation_text = "\n".join(lines)
        return {"recent_conversation": conversation_text}, slim_products


class SampleGenerator:
    """Generate individual training samples."""

    def __init__(self, product_loader: ProductLoader):
        self.product_loader = product_loader
        self.context_gen = ConversationContextGenerator(product_loader)

    def generate_product_search_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for product_knowledge_base_retriever."""
        product = self.product_loader.get_random_product()
        category = product.get("category", "Skincare")
        
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # Randomly decide if new conversation or has history
        if random.random() > 0.6:
            context = self.context_gen.generate_empty_context()
            # For empty context, add summary as standalone if needed
            if include_summary:
                context["recent_conversation"] = "OLDER_CONTEXT_SUMMARY (background only):\n" + random.choice(self.context_gen.SUMMARY_TEMPLATES)
        else:
            context, _ = self.context_gen.generate_product_context(
                num_products=random.randint(1, 2),
                num_turns=random.randint(1, 2),
                include_summary=include_summary,
            )

        template = get_random_template("call_tool__product_knowledge_base_retriever")
        query = fill_template(template, product)
        
        # Build expected output
        search_query = self._extract_search_query(query, category)
        
        expected_output = {
            "decision": "call_tool",
            "tool": "product_knowledge_base_retriever",
            "parameters": {"query": [search_query]},
            "history_skus": [],
            "reason": random.choice([
                "new product search",
                "user looking for products",
                "search request",
                "product discovery query",
            ])
        }

        return self._build_sample(query, context, expected_output)

    def _extract_search_query(self, user_query: str, category: str) -> str:
        """Extract/build a search query from user input."""
        # Simple extraction - just clean up the query
        query = user_query.lower()
        for prefix in ["show me", "find me", "i need", "looking for", "can you recommend", 
                       "do you have", "i want", "suggest some", "recommend"]:
            query = query.replace(prefix, "").strip()
        return query if query else user_query

    def generate_detail_refetch_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for product_detail_refetch."""
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # Must have product in context
        context, products = self.context_gen.generate_product_context(
            num_products=random.randint(1, 3),
            num_turns=random.randint(1, 2),
            include_summary=include_summary,
        )

        if not products:
            # Fallback
            return self.generate_product_search_sample(force_include_summary=include_summary)

        template = get_random_template("call_tool__product_detail_refetch")
        query = fill_template(template, {"brand": products[0].get("title", "product")})
        
        # Use first product's SKU
        target_sku = products[0].get("sku", "")

        expected_output = {
            "decision": "call_tool",
            "tool": "product_detail_refetch",
            "parameters": {"sku": target_sku},
            "history_skus": [],
            "reason": random.choice([
                "user wants more details on shown product",
                "requesting product information",
                "follow-up on displayed product",
                "detail request for context product",
            ])
        }

        return self._build_sample(query, context, expected_output)

    def generate_faq_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for faq_knowledge_base_retriever."""
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # FAQ queries typically have empty or minimal context
        if random.random() > 0.7:
            context = self.context_gen.generate_empty_context()
            # For empty context, add summary as standalone if needed
            if include_summary:
                context["recent_conversation"] = "OLDER_CONTEXT_SUMMARY (background only):\n" + random.choice(self.context_gen.SUMMARY_TEMPLATES)
        else:
            context, _ = self.context_gen.generate_product_context(
                num_products=1,
                num_turns=1,
                include_summary=include_summary,
            )

        query = get_random_faq_question()

        expected_output = {
            "decision": "call_tool",
            "tool": "faq_knowledge_base_retriever",
            "parameters": {"query": [query]},
            "history_skus": [],
            "reason": random.choice([
                "FAQ question",
                "policy question",
                "support query",
                "technical question",
            ])
        }

        return self._build_sample(query, context, expected_output)

    def generate_use_history_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for use_history decision."""
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # Must have relevant context
        context, products = self.context_gen.generate_product_context(
            num_products=random.randint(1, 2),
            num_turns=random.randint(1, 3),
            include_summary=include_summary,
        )

        template = get_random_template("use_history")
        query = fill_template(template, products[0] if products else None)

        expected_output = {
            "decision": "use_history",
            "tool": None,
            "parameters": {},
            "history_skus": [],
            "reason": random.choice([
                "acknowledgement",
                "context already covers this",
                "follow-up on discussed topic",
                "confirmation response",
            ])
        }

        return self._build_sample(query, context, expected_output)

    def generate_chitchat_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for chitchat decision."""
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # Chitchat can have any context
        if random.random() > 0.5:
            context = self.context_gen.generate_empty_context()
            # For empty context, add summary as standalone if needed
            if include_summary:
                context["recent_conversation"] = "OLDER_CONTEXT_SUMMARY (background only):\n" + random.choice(self.context_gen.SUMMARY_TEMPLATES)
        else:
            context, _ = self.context_gen.generate_product_context(
                num_products=1,
                num_turns=1,
                include_summary=include_summary,
            )

        template = get_random_template("chitchat")
        query = fill_template(template)

        expected_output = {
            "decision": "chitchat",
            "tool": None,
            "parameters": {},
            "history_skus": [],
            "reason": random.choice([
                "greeting",
                "smalltalk",
                "social interaction",
                "non-shopping query",
            ])
        }

        return self._build_sample(query, context, expected_output)

    def generate_history_and_tool_sample(self, force_include_summary: bool = False) -> Dict[str, Any]:
        """Generate a sample for history_and_tool decision (comparison).
        
        Generates samples where user wants to compare products from context with new searches.
        Uses smarter SKU selection based on query type:
        - For "compare this with last" type queries: only 2 most recent SKUs
        - For "show alternatives" type queries: only 1 SKU
        """
        # Determine if we should include summary (50% when not forced)
        include_summary = force_include_summary or random.random() < 0.5
        
        # Determine comparison type: explicit two-product comparison vs alternatives
        is_explicit_comparison = random.random() < 0.5  # 50% explicit, 50% alternatives
        
        if is_explicit_comparison:
            # For explicit comparisons like "compare this with the last product"
            # Need exactly 2 products in context
            context, products = self.context_gen.generate_product_context(
                num_products=2,
                num_turns=2,
                include_summary=include_summary,
            )
            
            if len(products) < 2:
                return self.generate_product_search_sample(force_include_summary=include_summary)
            
            # Use templates that compare exactly 2 products
            from query_templates import COMPARE_TWO_PRODUCTS_TEMPLATES
            template = random.choice(COMPARE_TWO_PRODUCTS_TEMPLATES)
            query = fill_template(template, {"brand": self.product_loader.get_random_brand()})
            
            # Only use the 2 most recent SKUs (first 2 in context)
            history_skus = [p.get("sku", "") for p in products[:2] if p.get("sku")]
            
            # Build search query based on products being compared
            product_type = random.choice(PRODUCT_TYPES.get(
                products[0].get("category", "Skincare"), 
                PRODUCT_TYPES["Skincare"]
            ))
            search_query = random.choice([
                f"compare {product_type}",
                f"{product_type} comparison",
                f"similar {product_type}",
            ])
            
            reason = random.choice([
                "comparing two products from context",
                "user wants to compare shown products",
                "explicit comparison request between context products",
                "comparing current with previous product",
            ])
        else:
            # For alternative/comparison requests that reference only 1 product
            context, products = self.context_gen.generate_product_context(
                num_products=random.randint(1, 2),
                num_turns=random.randint(1, 2),
                include_summary=include_summary,
            )
            
            if not products:
                return self.generate_product_search_sample(force_include_summary=include_summary)
            
            template = get_random_template("history_and_tool__product_knowledge_base_retriever")
            product_type = random.choice(PRODUCT_TYPES.get(
                products[0].get("category", "Skincare"), 
                PRODUCT_TYPES["Skincare"]
            ))
            query = fill_template(template, {"brand": self.product_loader.get_random_brand()})
            query = query.replace("{product_type}", product_type)
            
            # Only use the most recent product's SKU for alternative searches
            history_skus = [products[0].get("sku", "")] if products[0].get("sku") else []
            
            search_query = random.choice([
                f"alternative {product_type}",
                f"similar to {products[0].get('title', product_type)[:30]}",
                f"compare {product_type} options",
                f"other {product_type}",
            ])
            
            reason = random.choice([
                "alternative search with history",
                "wants to compare with new options",
                "looking for alternatives to context product",
                "comparison request needing new search",
            ])

        expected_output = {
            "decision": "history_and_tool",
            "tool": "product_knowledge_base_retriever",
            "parameters": {"query": [search_query]},
            "history_skus": history_skus,
            "reason": reason
        }

        return self._build_sample(query, context, expected_output)

    def _build_sample(
        self, 
        query: str, 
        context: Dict[str, Any], 
        expected_output: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build a complete training sample in OpenAI format."""
        context_json = json.dumps(context, ensure_ascii=False)
        user_content = f"QUESTION: {query}\nCONTEXT: {context_json}"
        assistant_content = json.dumps(expected_output, ensure_ascii=False)

        return {
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
        }


class DatasetGenerator:
    """Main orchestrator for generating the complete dataset."""

    def __init__(self, product_loader: ProductLoader, total_samples: int = TOTAL_SAMPLES):
        self.product_loader = product_loader
        self.sample_gen = SampleGenerator(product_loader)
        self.total_samples = total_samples

    def generate(self) -> List[Dict[str, Any]]:
        """Generate the complete dataset."""
        samples = []
        counts = self._calculate_sample_counts()

        print(f"\nGenerating {self.total_samples} samples...")
        print(f"Distribution: {counts}\n")

        generators = {
            "call_tool__product_knowledge_base_retriever": self.sample_gen.generate_product_search_sample,
            "call_tool__product_detail_refetch": self.sample_gen.generate_detail_refetch_sample,
            "call_tool__faq_knowledge_base_retriever": self.sample_gen.generate_faq_sample,
            "use_history": self.sample_gen.generate_use_history_sample,
            "chitchat": self.sample_gen.generate_chitchat_sample,
            "history_and_tool__product_knowledge_base_retriever": self.sample_gen.generate_history_and_tool_sample,
        }

        for decision_type, count in counts.items():
            generator = generators.get(decision_type)
            if not generator:
                print(f"Warning: No generator for {decision_type}")
                continue

            print(f"Generating {count} samples for {decision_type}...")
            for i in range(count):
                try:
                    sample = generator()
                    samples.append(sample)
                except Exception as e:
                    print(f"Error generating sample: {e}")
                    continue

                if (i + 1) % 500 == 0:
                    print(f"  Generated {i + 1}/{count}...")

        # Shuffle final dataset
        random.shuffle(samples)
        print(f"\nTotal samples generated: {len(samples)}")
        return samples

    def _calculate_sample_counts(self) -> Dict[str, int]:
        """Calculate sample counts based on distribution."""
        counts = {}
        for decision_type, ratio in SAMPLE_DISTRIBUTION.items():
            counts[decision_type] = int(self.total_samples * ratio)
        
        # Adjust for rounding errors
        total = sum(counts.values())
        diff = self.total_samples - total
        if diff > 0:
            # Add remainder to largest category
            largest = max(counts, key=counts.get)
            counts[largest] += diff

        return counts

    def save(self, samples: List[Dict[str, Any]], output_path: Path) -> None:
        """Save samples to JSONL file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        print(f"Saved {len(samples)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate fine-tuning dataset for Router LLM")
    parser.add_argument("--samples", type=int, default=TOTAL_SAMPLES, help="Number of samples to generate")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Determine output path
    output_path = Path(args.output) if args.output else OUTPUT_DIR / OUTPUT_FILENAME

    # Load products
    product_loader = ProductLoader(PRODUCT_JSON_PATH)

    # Generate dataset
    generator = DatasetGenerator(product_loader, args.samples)
    samples = generator.generate()

    # Save
    generator.save(samples, output_path)

    print("\nDone!")


if __name__ == "__main__":
    main()
