#!/usr/bin/env python3
"""
Example client for the vLLM-served Router model.
Shows how to make requests to the OpenAI-compatible API.

Usage:
    python -m router.client
    python -m router.client --query "show me Sony TV options for PS5 gaming"
"""

import argparse
import json
from openai import OpenAI

from . import config


def create_user_message(question: str, context: str = ""):
    """Create formatted user message."""
    if not context:
        context = '{"recent_conversation": ""}'
    return f"QUESTION: {question}\nCONTEXT: {context}"


def main():
    parser = argparse.ArgumentParser(description="Client for Router vLLM API")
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
    print("🤖 Router Model Client")
    print(f"   Server: {args.base_url}")
    print(f"   Model:  {args.model}")
    print("=" * 60)

    def ask_router(question: str, context: str = ""):
        """Send a query to the router."""
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": config.ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": create_user_message(question, context)}
            ],
            temperature=config.TEMPERATURE,
            max_tokens=256,
            extra_body=config.OPENAI_EXTRA_BODY,
        )
        return response.choices[0].message.content

    if args.query:
        print(f"\n📝 Query: {args.query}")
        result = ask_router(args.query)
        print(f"\n🤖 Response:\n{result}")

        try:
            parsed = json.loads(result)
            print(f"\n📊 Parsed:")
            print(f"   Decision: {parsed.get('decision')}")
            print(f"   Tool:     {parsed.get('tool')}")
            print(f"   Params:   {parsed.get('parameters')}")
            print(f"   Reason:   {parsed.get('reason')}")
            print(f"   Screen:   {parsed.get('screen_change')}")
            print(f"   Hint:     {parsed.get('frontend_hint')}")
            print(f"   Feature:  {parsed.get('feature_category')}")
            print(f"   Tab:      {parsed.get('customer_tab')}")
            print(f"   History:  {parsed.get('history_skus')}")
            print(f"   Exper.:   {(parsed.get('experience') or {}).get('experience_id')}")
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

                print("🔄 Calling router...")
                result = ask_router(query)

                try:
                    parsed = json.loads(result)
                    print(f"\n✅ Response:")
                    print(f"   Decision: {parsed.get('decision')}")
                    print(f"   Tool:     {parsed.get('tool')}")
                    print(f"   Params:   {parsed.get('parameters')}")
                    print(f"   Reason:   {parsed.get('reason')}")
                    print(f"   Screen:   {parsed.get('screen_change')}")
                    print(f"   Hint:     {parsed.get('frontend_hint')}")
                    print(f"   Feature:  {parsed.get('feature_category')}")
                    print(f"   Tab:      {parsed.get('customer_tab')}")
                    print(f"   History:  {parsed.get('history_skus')}")
                    print(f"   Exper.:   {(parsed.get('experience') or {}).get('experience_id')}")
                except json.JSONDecodeError:
                    print(f"\n📄 Raw response:\n{result}")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break


if __name__ == "__main__":
    main()
