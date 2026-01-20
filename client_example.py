#!/usr/bin/env python3
"""
Example client for the vLLM-served router model.
Shows how to make requests to the OpenAI-compatible API.

Usage:
    python client_example.py
    python client_example.py --query "show me vitamin c serum"
"""

import argparse
import json
from openai import OpenAI


# System prompt for the router
SYSTEM_PROMPT = """You are the routing model for a beauty shopping assistant. Decide if the assistant can answer using RECENT CONVERSATION context i.e. history alone, needs a RAG tool call to search a product, referencing a product in context, needs BOTH history + tool (e.g., compare old vs new), or is just chit-chat/smalltalk.

Return STRICT JSON: {"decision":"use_history|call_tool|history_and_tool|chitchat","tool":"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever","parameters":{},"history_skus":[],"reason":"short"}."""


def create_user_message(question: str, context: str = ""):
    """Create formatted user message."""
    if not context:
        context = '{"recent_conversation": ""}'
    return f"QUESTION: {question}\nCONTEXT: {context}"


def main():
    parser = argparse.ArgumentParser(description="Client for vLLM router API")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1",
                        help="vLLM server URL")
    parser.add_argument("--model", type=str, default="router-qwen3-4b",
                        help="Model name")
    parser.add_argument("--query", type=str, default=None,
                        help="Query to test (interactive mode if not provided)")
    args = parser.parse_args()
    
    # Initialize client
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
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": create_user_message(question, context)}
            ],
            temperature=0,
            max_tokens=256
        )
        return response.choices[0].message.content
    
    if args.query:
        # Single query mode
        print(f"\n📝 Query: {args.query}")
        result = ask_router(args.query)
        print(f"\n🤖 Response:\n{result}")
        
        # Try to parse and display nicely
        try:
            parsed = json.loads(result)
            print(f"\n📊 Parsed:")
            print(f"   Decision: {parsed.get('decision')}")
            print(f"   Tool:     {parsed.get('tool')}")
            print(f"   Params:   {parsed.get('parameters')}")
            print(f"   Reason:   {parsed.get('reason')}")
        except json.JSONDecodeError:
            pass
    else:
        # Interactive mode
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
                except json.JSONDecodeError:
                    print(f"\n📄 Raw response:\n{result}")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break


if __name__ == "__main__":
    main()
