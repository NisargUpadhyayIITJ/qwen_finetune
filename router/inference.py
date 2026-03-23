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
import os
import torch
from unsloth import FastLanguageModel

from . import config
from .dataset_utils import load_router_dataset
from .message_utils import (
    get_first_user_text,
    get_message_text,
    get_system_text,
    normalize_messages,
    render_chat_prompt,
    strip_thinking_markup,
    tokenize_rendered_prompt,
)


def load_model(model_path: str, load_in_4bit: bool = True):
    """Load the fine-tuned model."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"🔄 Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=load_in_4bit,
        device_map={"": 0},
    )
    FastLanguageModel.for_inference(model)
    print("✅ Model loaded!\n")
    return model, tokenizer


def load_dataset_samples(dataset_path: str, use_test_split: bool = True):
    """Load dataset samples for interactive inspection."""
    print(f"📂 Loading dataset from: {dataset_path}")
    dataset = load_router_dataset(dataset_path)

    if use_test_split:
        print(f"📊 Using held-out dataset: {len(dataset)} samples\n")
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
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    system_prompt = get_system_text(messages) or config.ROUTER_SYSTEM_PROMPT
    prompt = render_chat_prompt(
        tokenizer,
        messages,
        system_prompt=system_prompt,
        add_generation_prompt=True,
        enable_thinking=config.THINKING_ENABLED,
    )
    inputs = tokenize_rendered_prompt(tokenizer, prompt).to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            do_sample=config.DO_SAMPLE,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = text_tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return strip_thinking_markup(response)


def display_sample(idx: int, sample: dict, prediction: str, ground_truth: str):
    """Display a sample comparison."""
    messages = normalize_messages(sample["messages"])
    user_msg = get_first_user_text(messages)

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
        print(f"   Screen:   {truth_json.get('screen_change', 'N/A')}")
        print(f"   Hint:     {truth_json.get('frontend_hint', 'None')}")
        print(f"   Feature:  {truth_json.get('feature_category', 'None')}")
        print(f"   Tab:      {truth_json.get('customer_tab', 'None')}")
        print(f"   History:  {truth_json.get('history_skus', [])}")
        print(f"   Exper.:   {(truth_json.get('experience') or {}).get('experience_id')}")
    else:
        print(f"   {ground_truth[:200]}")

    print("\n🔹 MODEL PREDICTION:")
    if pred_json:
        print(f"   Decision: {pred_json.get('decision', 'N/A')}")
        print(f"   Tool:     {pred_json.get('tool', 'None')}")
        print(f"   Params:   {pred_json.get('parameters', {})}")
        print(f"   Reason:   {pred_json.get('reason', 'N/A')}")
        print(f"   Screen:   {pred_json.get('screen_change', 'N/A')}")
        print(f"   Hint:     {pred_json.get('frontend_hint', 'None')}")
        print(f"   Feature:  {pred_json.get('feature_category', 'None')}")
        print(f"   Tab:      {pred_json.get('customer_tab', 'None')}")
        print(f"   History:  {pred_json.get('history_skus', [])}")
        print(f"   Exper.:   {(pred_json.get('experience') or {}).get('experience_id')}")
    else:
        print(f"   [Raw output]: {prediction[:200]}")

    # Compare
    print("\n🔹 COMPARISON:")
    if pred_json and truth_json:
        decision_match = pred_json.get('decision') == truth_json.get('decision')
        tool_match = pred_json.get('tool') == truth_json.get('tool')
        screen_match = pred_json.get('screen_change') == truth_json.get('screen_change')
        hint_match = pred_json.get('frontend_hint') == truth_json.get('frontend_hint')
        print(f"   Decision Match: {'✅' if decision_match else '❌'}")
        print(f"   Tool Match:     {'✅' if tool_match else '❌'}")
        print(f"   Screen Match:   {'✅' if screen_match else '❌'}")
        print(f"   Hint Match:     {'✅' if hint_match else '❌'}")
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
            messages = normalize_messages(sample["messages"])
            ground_truth = get_message_text(messages[-1])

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
    correct_hints = 0
    total = 0

    for idx in indices:
        sample = dataset[idx]
        messages = normalize_messages(sample["messages"])
        ground_truth = get_message_text(messages[-1])

        prediction = generate_response(model, tokenizer, messages)

        pred_json = parse_json_safe(prediction)
        truth_json = parse_json_safe(ground_truth)

        if pred_json and truth_json:
            total += 1
            if pred_json.get('decision') == truth_json.get('decision'):
                correct_decisions += 1
            if pred_json.get('tool') == truth_json.get('tool'):
                correct_tools += 1
            if pred_json.get('frontend_hint') == truth_json.get('frontend_hint'):
                correct_hints += 1

        display_sample(idx, sample, prediction, ground_truth)

    if total > 0:
        print("\n" + "=" * 70)
        print("📊 BATCH SUMMARY")
        print("=" * 70)
        print(f"   Samples tested:    {total}")
        print(f"   Decision accuracy: {correct_decisions/total:.1%}")
        print(f"   Tool accuracy:     {correct_tools/total:.1%}")
        print(f"   Hint accuracy:     {correct_hints/total:.1%}")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Interactive inference for Router")
    parser.add_argument("--model", type=str,
                        default=str(config.OUTPUT_DIR / "lora_adapter"),
                        help="Model path")
    parser.add_argument("--dataset", type=str,
                        default=str(config.TEST_DATASET_PATH),
                        help="Dataset path")
    parser.add_argument("--batch", type=int, default=None,
                        help="Test N random samples (non-interactive)")
    parser.add_argument("--all-data", action="store_true",
                        help="Use full dataset instead of test split")
    parser.add_argument("--load-in-4bit", action="store_true", default=True,
                        help="Load the model in 4-bit to reduce memory usage")
    parser.add_argument("--no-load-in-4bit", action="store_false", dest="load_in_4bit",
                        help="Disable 4-bit loading for inference")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy output paths")
    args = parser.parse_args()

    if args.legacy:
        args.model = str(config.LEGACY_OUTPUT_DIR / "lora_adapter")

    model, tokenizer = load_model(args.model, load_in_4bit=args.load_in_4bit)
    dataset = load_dataset_samples(args.dataset, use_test_split=not args.all_data)

    if args.batch:
        batch_mode(model, tokenizer, dataset, args.batch)
    else:
        interactive_mode(model, tokenizer, dataset)


if __name__ == "__main__":
    main()
