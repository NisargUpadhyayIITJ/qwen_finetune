"""Validation script for the generated fine-tuning dataset."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


def validate_sample(sample: Dict[str, Any], line_num: int) -> List[str]:
    """Validate a single sample and return list of errors."""
    errors = []

    # Check messages structure
    if "messages" not in sample:
        errors.append(f"Line {line_num}: Missing 'messages' key")
        return errors

    messages = sample["messages"]
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append(f"Line {line_num}: Expected 3 messages, got {len(messages) if isinstance(messages, list) else 'non-list'}")
        return errors

    # Validate roles
    expected_roles = ["system", "user", "assistant"]
    for i, (msg, expected_role) in enumerate(zip(messages, expected_roles)):
        if msg.get("role") != expected_role:
            errors.append(f"Line {line_num}: Message {i} has role '{msg.get('role')}', expected '{expected_role}'")
        if "content" not in msg:
            errors.append(f"Line {line_num}: Message {i} missing 'content'")

    # Validate user message format
    user_content = messages[1].get("content", "")
    if not user_content.startswith("QUESTION:"):
        errors.append(f"Line {line_num}: User message should start with 'QUESTION:'")
    if "CONTEXT:" not in user_content:
        errors.append(f"Line {line_num}: User message should contain 'CONTEXT:'")

    # Validate assistant output JSON
    assistant_content = messages[2].get("content", "")
    try:
        output = json.loads(assistant_content)
        
        # Check required fields
        required_fields = ["decision", "tool", "parameters", "history_skus", "reason"]
        for field in required_fields:
            if field not in output:
                errors.append(f"Line {line_num}: Missing required field '{field}' in assistant output")

        # Validate decision value
        valid_decisions = ["use_history", "call_tool", "history_and_tool", "chitchat"]
        if output.get("decision") not in valid_decisions:
            errors.append(f"Line {line_num}: Invalid decision '{output.get('decision')}'")

        # Validate tool value
        valid_tools = [None, "product_knowledge_base_retriever", "product_detail_refetch", "faq_knowledge_base_retriever"]
        if output.get("tool") not in valid_tools:
            errors.append(f"Line {line_num}: Invalid tool '{output.get('tool')}'")

        # Validate decision/tool consistency
        decision = output.get("decision")
        tool = output.get("tool")
        if decision in ["call_tool", "history_and_tool"] and tool is None:
            errors.append(f"Line {line_num}: Decision '{decision}' requires a tool")
        if decision in ["use_history", "chitchat"] and tool is not None:
            errors.append(f"Line {line_num}: Decision '{decision}' should not have a tool")

    except json.JSONDecodeError as e:
        errors.append(f"Line {line_num}: Invalid JSON in assistant output: {e}")

    return errors


def validate_dataset(filepath: Path) -> Dict[str, Any]:
    """Validate the complete dataset and return statistics."""
    stats = {
        "total_samples": 0,
        "valid_samples": 0,
        "invalid_samples": 0,
        "decision_distribution": Counter(),
        "tool_distribution": Counter(),
        "errors": [],
    }

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            stats["total_samples"] += 1

            try:
                sample = json.loads(line)
                errors = validate_sample(sample, line_num)

                if errors:
                    stats["invalid_samples"] += 1
                    stats["errors"].extend(errors[:3])  # Limit errors per sample
                else:
                    stats["valid_samples"] += 1

                    # Track distribution
                    assistant_content = sample["messages"][2]["content"]
                    output = json.loads(assistant_content)
                    stats["decision_distribution"][output.get("decision")] += 1
                    stats["tool_distribution"][str(output.get("tool"))] += 1

            except json.JSONDecodeError as e:
                stats["invalid_samples"] += 1
                stats["errors"].append(f"Line {line_num}: Could not parse JSON: {e}")

    return stats


def print_random_samples(filepath: Path, n: int = 5) -> None:
    """Print n random samples for inspection."""
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    if not samples:
        print("No samples found!")
        return

    selected = random.sample(samples, min(n, len(samples)))
    
    print(f"\n{'='*80}")
    print(f"RANDOM SAMPLE INSPECTION ({n} samples)")
    print(f"{'='*80}")

    for i, sample in enumerate(selected, 1):
        print(f"\n--- Sample {i} ---")
        
        user_content = sample["messages"][1]["content"]
        assistant_content = sample["messages"][2]["content"]
        
        # Extract question
        question_start = user_content.find("QUESTION:") + 9
        context_start = user_content.find("CONTEXT:")
        question = user_content[question_start:context_start].strip()
        
        # Parse output
        output = json.loads(assistant_content)
        
        print(f"Question: {question[:80]}...")
        print(f"Decision: {output.get('decision')}")
        print(f"Tool: {output.get('tool')}")
        print(f"Parameters: {output.get('parameters')}")
        print(f"Reason: {output.get('reason')}")


def main():
    parser = argparse.ArgumentParser(description="Validate fine-tuning dataset")
    parser.add_argument("--input", type=str, required=True, help="Path to JSONL dataset file")
    parser.add_argument("--sample", type=int, default=0, help="Number of random samples to display")
    args = parser.parse_args()

    filepath = Path(args.input)
    if not filepath.exists():
        print(f"Error: File not found: {filepath}")
        sys.exit(1)

    print(f"Validating dataset: {filepath}")
    print("=" * 60)

    stats = validate_dataset(filepath)

    print(f"\nTotal samples: {stats['total_samples']}")
    print(f"Valid samples: {stats['valid_samples']}")
    print(f"Invalid samples: {stats['invalid_samples']}")
    print(f"Validation rate: {stats['valid_samples'] / max(1, stats['total_samples']) * 100:.1f}%")

    print(f"\nDecision Distribution:")
    for decision, count in sorted(stats["decision_distribution"].items()):
        pct = count / max(1, stats["total_samples"]) * 100
        print(f"  {decision}: {count} ({pct:.1f}%)")

    print(f"\nTool Distribution:")
    for tool, count in sorted(stats["tool_distribution"].items()):
        pct = count / max(1, stats["total_samples"]) * 100
        print(f"  {tool}: {count} ({pct:.1f}%)")

    if stats["errors"]:
        print(f"\nFirst {min(10, len(stats['errors']))} errors:")
        for error in stats["errors"][:10]:
            print(f"  - {error}")

    if args.sample > 0:
        print_random_samples(filepath, args.sample)

    # Exit code
    if stats["invalid_samples"] > 0:
        print(f"\n⚠️  Found {stats['invalid_samples']} invalid samples")
        sys.exit(1)
    else:
        print("\n✅ All samples valid!")
        sys.exit(0)


if __name__ == "__main__":
    main()
