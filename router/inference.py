#!/usr/bin/env python3
"""
Interactive inference script for testing the fine-tuned Router model.
Randomly selects samples from the dataset and shows model predictions vs ground truth.

Usage:
    python -m router.inference
    python -m router.inference --batch 10
"""

import json
import random
import argparse
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel

from . import config


def load_model(model_path: str):
    """Load the fine-tuned model."""
    print(f"🔄 Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    print("✅ Model loaded!\n")
    return model, tokenizer


def load_dataset_samples(dataset_path: str, use_test_split: bool = True):
    """Load dataset, optionally using only the test split."""
    print(f"📂 Loading dataset from: {dataset_path}")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    if use_test_split:
        splits = dataset.train_test_split(
            test_size=config.TEST_SPLIT_RATIO,
            seed=config.SPLIT_SEED
        )
        dataset = splits["test"]
        print(f"📊 Using test split: {len(dataset)} samples\n")
    else:
        print(f"📊 Full dataset: {len(dataset)} samples\n")

    return dataset


def parse_json_safe(text: str):
    """Safely parse JSON from model output."""
    text = text.strip()

    # Remove thinking tags if present
    if "<think>" in text:
        text = text.split("</think>")[-1].strip()

    # Find JSON boundaries
    start_idx = text.find("{")
    end_idx = text.rfind("}") + 1

    if start_idx == -1 or end_idx == 0:
        return None

    try:
        return json.loads(text[start_idx:end_idx])
    except json.JSONDecodeError:
        return None


def generate_response(model, tokenizer, messages):
    """Generate model response."""
    input_messages = [m for m in messages if m["role"] != "assistant"]

    inputs = tokenizer.apply_chat_template(
        input_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)


def display_sample(idx: int, sample: dict, prediction: str, ground_truth: str):
    """Display a sample comparison."""
    messages = sample["messages"]
    user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")

    pred_json = parse_json_safe(prediction)
    truth_json = parse_json_safe(ground_truth)

    print("\n" + "=" * 70)
    print(f"📝 SAMPLE #{idx}")
    print("=" * 70)

    # Show user input (truncated)
    print("\n🔹 USER INPUT:")
    if len(user_msg) > 300:
        print(f"   {user_msg[:300]}...")
    else:
        print(f"   {user_msg}")

    print("\n🔹 GROUND TRUTH:")
    if truth_json:
        print(f"   Decision: {truth_json.get('decision', 'N/A')}")
        print(f"   Tool:     {truth_json.get('tool', 'None')}")
        print(f"   Params:   {truth_json.get('parameters', {})}")
        print(f"   Reason:   {truth_json.get('reason', 'N/A')}")
    else:
        print(f"   {ground_truth[:200]}")

    print("\n🔹 MODEL PREDICTION:")
    if pred_json:
        print(f"   Decision: {pred_json.get('decision', 'N/A')}")
        print(f"   Tool:     {pred_json.get('tool', 'None')}")
        print(f"   Params:   {pred_json.get('parameters', {})}")
        print(f"   Reason:   {pred_json.get('reason', 'N/A')}")
    else:
        print(f"   [Raw output]: {prediction[:200]}")

    # Compare
    print("\n🔹 COMPARISON:")
    if pred_json and truth_json:
        decision_match = pred_json.get('decision') == truth_json.get('decision')
        tool_match = pred_json.get('tool') == truth_json.get('tool')
        print(f"   Decision Match: {'✅' if decision_match else '❌'}")
        print(f"   Tool Match:     {'✅' if tool_match else '❌'}")
    else:
        print("   ⚠️ Could not compare (JSON parse failed)")

    print("=" * 70)


def interactive_mode(model, tokenizer, dataset):
    """Run interactive testing loop."""
    print("\n" + "=" * 70)
    print("🎮 INTERACTIVE INFERENCE MODE")
    print("=" * 70)
    print("Commands:")
    print("  [Enter]  - Test a random sample")
    print("  [number] - Test specific sample index")
    print("  'q'      - Quit")
    print("=" * 70)

    while True:
        try:
            user_input = input("\n▶ Enter command: ").strip().lower()

            if user_input == 'q':
                print("\n👋 Goodbye!")
                break

            if user_input == '':
                idx = random.randint(0, len(dataset) - 1)
            elif user_input.isdigit():
                idx = int(user_input)
                if idx < 0 or idx >= len(dataset):
                    print(f"❌ Index out of range. Valid: 0-{len(dataset)-1}")
                    continue
            else:
                print("❌ Invalid input. Press Enter for random, or enter a number.")
                continue

            sample = dataset[idx]
            messages = sample["messages"]
            ground_truth = messages[-1]["content"]

            print(f"\n🔄 Generating prediction for sample {idx}...")
            prediction = generate_response(model, tokenizer, messages)

            display_sample(idx, sample, prediction, ground_truth)

        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def batch_mode(model, tokenizer, dataset, num_samples: int):
    """Test multiple random samples."""
    print(f"\n🔄 Testing {num_samples} random samples...\n")

    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))

    correct_decisions = 0
    correct_tools = 0
    total = 0

    for idx in indices:
        sample = dataset[idx]
        messages = sample["messages"]
        ground_truth = messages[-1]["content"]

        prediction = generate_response(model, tokenizer, messages)

        pred_json = parse_json_safe(prediction)
        truth_json = parse_json_safe(ground_truth)

        if pred_json and truth_json:
            total += 1
            if pred_json.get('decision') == truth_json.get('decision'):
                correct_decisions += 1
            if pred_json.get('tool') == truth_json.get('tool'):
                correct_tools += 1

        display_sample(idx, sample, prediction, ground_truth)

    if total > 0:
        print("\n" + "=" * 70)
        print("📊 BATCH SUMMARY")
        print("=" * 70)
        print(f"   Samples tested:    {total}")
        print(f"   Decision accuracy: {correct_decisions/total:.1%}")
        print(f"   Tool accuracy:     {correct_tools/total:.1%}")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Interactive inference for Router")
    parser.add_argument("--model", type=str,
                        default=str(config.OUTPUT_DIR / "lora_adapter"),
                        help="Model path")
    parser.add_argument("--dataset", type=str,
                        default=str(config.DATASET_PATH),
                        help="Dataset path")
    parser.add_argument("--batch", type=int, default=None,
                        help="Test N random samples (non-interactive)")
    parser.add_argument("--all-data", action="store_true",
                        help="Use full dataset instead of test split")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy output paths")
    args = parser.parse_args()

    if args.legacy:
        args.model = str(config.LEGACY_OUTPUT_DIR / "lora_adapter")

    model, tokenizer = load_model(args.model)
    dataset = load_dataset_samples(args.dataset, use_test_split=not args.all_data)

    if args.batch:
        batch_mode(model, tokenizer, dataset, args.batch)
    else:
        interactive_mode(model, tokenizer, dataset)


if __name__ == "__main__":
    main()
