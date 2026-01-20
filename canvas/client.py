#!/usr/bin/env python3
"""
Example client for the vLLM-served Canvas agent model.
Shows how to make requests to the OpenAI-compatible API.

Usage:
    python -m canvas.client
    python -m canvas.client --query "show me moisturizers"
"""

import argparse
import json
from openai import OpenAI

from . import config


def create_user_message(query: str, products: list = None):
    """Create formatted user message."""
    content = f"User query: '{query}'.\n"

    if products:
        content += f"\nRETRIEVED PRODUCT CONTEXT:\n{json.dumps(products, ensure_ascii=False)}\n"

    content += "\nReturn ONLY the JSON per OUTPUT FORMAT (component + props only)."
    return content


def main():
    parser = argparse.ArgumentParser(description="Client for Canvas agent vLLM API")
    parser.add_argument("--base-url", type=str,
                        default=f"http://localhost:{config.DEFAULT_PORT}/v1",
                        help="vLLM server URL")
    parser.add_argument("--model", type=str, default=config.DEFAULT_MODEL_NAME,
                        help="Model name")
    parser.add_argument("--query", type=str, default=None,
                        help="Query to test (interactive mode if not provided)")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="dummy")

    print("=" * 60)
    print("🎨 Canvas Agent Client")
    print(f"   Server: {args.base_url}")
    print(f"   Model:  {args.model}")
    print("=" * 60)

    # Sample products for testing
    sample_products = [
        {"sku": "123456", "title": "Hydrating Serum", "brand": "Brand A", "category": "Skincare"},
        {"sku": "789012", "title": "Vitamin C Cream", "brand": "Brand B", "category": "Skincare"},
    ]

    def ask_canvas(query: str, products: list = None):
        """Send a query to the canvas agent."""
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": config.CANVAS_SYSTEM_PROMPT},
                {"role": "user", "content": create_user_message(query, products or sample_products)}
            ],
            temperature=0,
            max_tokens=256
        )
        return response.choices[0].message.content

    if args.query:
        print(f"\n📝 Query: {args.query}")
        result = ask_canvas(args.query)
        print(f"\n🎨 Response:\n{result}")

        try:
            parsed = json.loads(result)
            print(f"\n📊 Parsed:")
            print(f"   Component: {parsed.get('component')}")
            print(f"   Props:     {parsed.get('props')}")
            print(f"   Reason:    {parsed.get('reason')}")
        except json.JSONDecodeError:
            pass
    else:
        print("\n🎮 Interactive Mode (type 'q' to quit)")
        print("-" * 40)

        while True:
            try:
                query = input("\n▶ Enter query: ").strip()
                if query.lower() == 'q':
                    print("👋 Goodbye!")
                    break
                if not query:
                    continue

                print("🔄 Calling canvas agent...")
                result = ask_canvas(query)

                try:
                    parsed = json.loads(result)
                    print(f"\n✅ Response:")
                    print(f"   Component: {parsed.get('component')}")
                    print(f"   Props:     {parsed.get('props')}")
                    print(f"   Reason:    {parsed.get('reason')}")
                except json.JSONDecodeError:
                    print(f"\n📄 Raw response:\n{result}")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break


if __name__ == "__main__":
    main()
