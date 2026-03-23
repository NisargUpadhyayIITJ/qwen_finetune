#!/usr/bin/env python3
"""
Evaluation script for fine-tuned Router model.
Evaluates decision accuracy, tool selection, parameter extraction, and JSON validity.

Usage:
    python -m router.evaluate
    python -m router.evaluate --max-samples 100
"""

import json
import argparse
import os
from collections import defaultdict
from typing import Dict, List, Tuple
import torch
from unsloth import FastLanguageModel
from tqdm import tqdm

from . import config
from .dataset_utils import load_router_dataset
from .message_utils import (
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
    print(f"Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=load_in_4bit,
        device_map={"": 0},
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def prepare_test_data(dataset_path: str):
    """Load the held-out test dataset."""
    print(f"Loading dataset from: {dataset_path}")
    dataset = load_router_dataset(dataset_path)
    print(f"Test set size: {len(dataset)} samples")
    return dataset


def parse_json_safe(text: str) -> Tuple[Dict, bool]:
    """Safely parse JSON from model output."""
    text = text.strip()

    if "<think>" in text:
        text = text.split("</think>")[-1].strip()

    start_idx = text.find("{")
    end_idx = text.rfind("}") + 1

    if start_idx == -1 or end_idx == 0:
        return {}, False

    json_str = text[start_idx:end_idx]

    try:
        parsed = json.loads(json_str)
        return parsed, True
    except json.JSONDecodeError:
        return {}, False


def generate_response(model, tokenizer, messages: List[Dict]) -> str:
    """Generate model response for given messages."""
    return generate_responses(model, tokenizer, [messages], max_new_tokens=config.EVAL_MAX_NEW_TOKENS)[0]


def generate_responses(model, tokenizer, messages_batch: List[List[Dict]], max_new_tokens: int) -> List[str]:
    """Generate model responses for a batch of prompts."""
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    prompts = []
    for messages in messages_batch:
        system_prompt = get_system_text(messages) or config.ROUTER_SYSTEM_PROMPT
        prompts.append(
            render_chat_prompt(
                tokenizer,
                messages,
                system_prompt=system_prompt,
                add_generation_prompt=True,
                enable_thinking=config.THINKING_ENABLED,
            )
        )

    if text_tokenizer.pad_token_id is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    original_padding_side = text_tokenizer.padding_side
    text_tokenizer.padding_side = "left"
    try:
        inputs = text_tokenizer(
            prompts,
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
        ).to("cuda")
    finally:
        text_tokenizer.padding_side = original_padding_side

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=config.TEMPERATURE,
            do_sample=config.DO_SAMPLE,
            pad_token_id=text_tokenizer.pad_token_id,
            use_cache=True,
        )

    input_width = inputs["input_ids"].shape[1]
    responses = []
    for row_idx in range(outputs.shape[0]):
        generated_tokens = outputs[row_idx][input_width:]
        text = text_tokenizer.decode(generated_tokens, skip_special_tokens=True)
        responses.append(strip_thinking_markup(text))
    return responses


def evaluate_sample(pred: Dict, truth: Dict) -> Dict:
    """Compare prediction with ground truth."""
    results = {
        "decision_correct": pred.get("decision") == truth.get("decision"),
        "tool_correct": pred.get("tool") == truth.get("tool"),
        "pred_decision": pred.get("decision"),
        "true_decision": truth.get("decision"),
        "pred_tool": pred.get("tool"),
        "true_tool": truth.get("tool"),
        "pred_screen_change": pred.get("screen_change"),
        "true_screen_change": truth.get("screen_change"),
        "screen_change_correct": pred.get("screen_change") == truth.get("screen_change"),
        "pred_frontend_hint": pred.get("frontend_hint"),
        "true_frontend_hint": truth.get("frontend_hint"),
        "frontend_hint_correct": pred.get("frontend_hint") == truth.get("frontend_hint"),
        "pred_feature_category": pred.get("feature_category"),
        "true_feature_category": truth.get("feature_category"),
        "feature_category_correct": pred.get("feature_category") == truth.get("feature_category"),
        "pred_customer_tab": pred.get("customer_tab"),
        "true_customer_tab": truth.get("customer_tab"),
        "customer_tab_correct": pred.get("customer_tab") == truth.get("customer_tab"),
        "pred_reason": pred.get("reason"),
        "true_reason": truth.get("reason"),
        "reason_correct": pred.get("reason") == truth.get("reason"),
        "true_experience_id": (truth.get("experience") or {}).get("experience_id"),
    }

    # Check parameters
    pred_params = pred.get("parameters", {})
    true_params = truth.get("parameters", {})
    results["parameters_correct"] = pred_params == true_params

    # SKU match (for product_detail_refetch)
    if "sku" in true_params:
        results["sku_correct"] = pred_params.get("sku") == true_params.get("sku")

    # Query match (for knowledge base retrievers)
    if "query" in true_params:
        pred_query = pred_params.get("query", [])
        true_query = true_params.get("query", [])
        if isinstance(pred_query, str):
            pred_query = [pred_query]
        if isinstance(true_query, str):
            true_query = [true_query]
        results["query_match"] = pred_query == true_query

    # History SKUs match
    pred_skus = set(pred.get("history_skus", []))
    true_skus = set(truth.get("history_skus", []))
    results["history_skus_correct"] = pred_skus == true_skus
    results["experience_correct"] = (
        (pred.get("experience") or {}).get("experience_id") ==
        (truth.get("experience") or {}).get("experience_id")
    )

    return results


def compute_metrics(all_results: List[Dict]) -> Dict:
    """Compute aggregate metrics from all results."""
    metrics = {}

    metrics["json_valid_rate"] = sum(1 for r in all_results if r["json_valid"]) / len(all_results)

    valid_results = [r for r in all_results if r["json_valid"]]
    if not valid_results:
        return metrics

    metrics["decision_accuracy"] = sum(1 for r in valid_results if r["decision_correct"]) / len(valid_results)
    metrics["tool_accuracy"] = sum(1 for r in valid_results if r["tool_correct"]) / len(valid_results)
    metrics["screen_change_accuracy"] = sum(1 for r in valid_results if r["screen_change_correct"]) / len(valid_results)
    metrics["reason_accuracy"] = sum(1 for r in valid_results if r["reason_correct"]) / len(valid_results)
    metrics["parameter_exact_match"] = sum(1 for r in valid_results if r["parameters_correct"]) / len(valid_results)

    # Per-decision accuracy
    decision_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in valid_results:
        true_dec = r["true_decision"]
        decision_counts[true_dec]["total"] += 1
        if r["decision_correct"]:
            decision_counts[true_dec]["correct"] += 1

    metrics["per_decision_accuracy"] = {
        dec: counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        for dec, counts in decision_counts.items()
    }

    # Per-tool accuracy (when tool is used)
    tool_results = [r for r in valid_results if r["true_tool"] is not None]
    if tool_results:
        metrics["tool_selection_accuracy"] = sum(1 for r in tool_results if r["tool_correct"]) / len(tool_results)

    # SKU accuracy
    sku_results = [r for r in valid_results if "sku_correct" in r]
    if sku_results:
        metrics["sku_extraction_accuracy"] = sum(1 for r in sku_results if r["sku_correct"]) / len(sku_results)

    # Query match
    query_results = [r for r in valid_results if "query_match" in r]
    if query_results:
        metrics["query_match_rate"] = sum(1 for r in query_results if r["query_match"]) / len(query_results)

    frontend_results = [r for r in valid_results if r.get("true_frontend_hint") is not None]
    if frontend_results:
        metrics["frontend_hint_accuracy"] = sum(1 for r in frontend_results if r["frontend_hint_correct"]) / len(frontend_results)

    feature_results = [r for r in valid_results if r.get("true_feature_category") is not None]
    if feature_results:
        metrics["feature_category_accuracy"] = sum(1 for r in feature_results if r["feature_category_correct"]) / len(feature_results)

    customer_results = [r for r in valid_results if r.get("true_customer_tab") is not None]
    if customer_results:
        metrics["customer_tab_accuracy"] = sum(1 for r in customer_results if r["customer_tab_correct"]) / len(customer_results)

    experience_results = [r for r in valid_results if r.get("true_experience_id") is not None]
    if experience_results:
        metrics["experience_accuracy"] = sum(1 for r in experience_results if r["experience_correct"]) / len(experience_results)

    return metrics


def build_confusion_matrix(all_results: List[Dict]) -> Dict:
    """Build confusion matrix for decisions."""
    decisions = ["use_history", "call_tool", "history_and_tool", "chitchat"]
    matrix = {true: {pred: 0 for pred in decisions} for true in decisions}

    valid_results = [r for r in all_results if r["json_valid"]]
    for r in valid_results:
        true_dec = r["true_decision"]
        pred_dec = r["pred_decision"]
        if true_dec in matrix and pred_dec in matrix[true_dec]:
            matrix[true_dec][pred_dec] += 1

    return matrix


def print_report(metrics: Dict, confusion_matrix: Dict, num_samples: int):
    """Print formatted evaluation report."""
    print("\n" + "=" * 70)
    print("                    EVALUATION REPORT")
    print("=" * 70)

    print(f"\n📊 OVERALL METRICS (n={num_samples})")
    print("-" * 40)
    print(f"  JSON Valid Rate:      {metrics.get('json_valid_rate', 0):.1%}")
    print(f"  Decision Accuracy:    {metrics.get('decision_accuracy', 0):.1%}")
    print(f"  Tool Accuracy:        {metrics.get('tool_accuracy', 0):.1%}")
    print(f"  Screen Change Acc:    {metrics.get('screen_change_accuracy', 0):.1%}")
    print(f"  Parameter Exact Acc:  {metrics.get('parameter_exact_match', 0):.1%}")
    print(f"  Reason Accuracy:      {metrics.get('reason_accuracy', 0):.1%}")

    if "tool_selection_accuracy" in metrics:
        print(f"  Tool Selection Acc:   {metrics['tool_selection_accuracy']:.1%}")
    if "sku_extraction_accuracy" in metrics:
        print(f"  SKU Extraction Acc:   {metrics['sku_extraction_accuracy']:.1%}")
    if "query_match_rate" in metrics:
        print(f"  Query Match Rate:     {metrics['query_match_rate']:.1%}")
    if "frontend_hint_accuracy" in metrics:
        print(f"  Frontend Hint Acc:    {metrics['frontend_hint_accuracy']:.1%}")
    if "feature_category_accuracy" in metrics:
        print(f"  Feature Category Acc: {metrics['feature_category_accuracy']:.1%}")
    if "customer_tab_accuracy" in metrics:
        print(f"  Customer Tab Acc:     {metrics['customer_tab_accuracy']:.1%}")
    if "experience_accuracy" in metrics:
        print(f"  Experience Acc:       {metrics['experience_accuracy']:.1%}")

    print(f"\n📈 PER-DECISION ACCURACY")
    print("-" * 40)
    for dec, acc in metrics.get("per_decision_accuracy", {}).items():
        print(f"  {dec:20s}: {acc:.1%}")

    print(f"\n📋 CONFUSION MATRIX (rows=actual, cols=predicted)")
    print("-" * 70)
    decisions = ["use_history", "call_tool", "history_and_tool", "chitchat"]

    header = "            " + "".join(f"{d[:8]:>10s}" for d in decisions)
    print(header)

    for true_dec in decisions:
        row_total = sum(confusion_matrix.get(true_dec, {}).values())
        row = f"{true_dec[:10]:12s}"
        for pred_dec in decisions:
            count = confusion_matrix.get(true_dec, {}).get(pred_dec, 0)
            pct = (count / row_total * 100) if row_total > 0 else 0
            row += f"{pct:9.1f}%"
        print(row)

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Router model")
    parser.add_argument("--model", type=str,
                        default=str(config.OUTPUT_DIR / "lora_adapter"),
                        help="Path to model")
    parser.add_argument("--dataset", type=str,
                        default=str(config.TEST_DATASET_PATH),
                        help="Path to dataset")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to evaluate")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE,
                        help="Number of prompts to evaluate per generation batch")
    parser.add_argument("--max-new-tokens", type=int, default=config.EVAL_MAX_NEW_TOKENS,
                        help="Maximum tokens to generate per evaluation sample")
    parser.add_argument("--load-in-4bit", action="store_true", default=True,
                        help="Load the eval model in 4-bit to reduce memory usage")
    parser.add_argument("--no-load-in-4bit", action="store_false", dest="load_in_4bit",
                        help="Disable 4-bit loading for evaluation")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy output paths")
    args = parser.parse_args()

    if args.legacy:
        args.model = str(config.LEGACY_OUTPUT_DIR / "lora_adapter")

    model, tokenizer = load_model(args.model, load_in_4bit=args.load_in_4bit)
    test_set = prepare_test_data(args.dataset)

    if args.max_samples:
        test_set = test_set.select(range(min(args.max_samples, len(test_set))))
        print(f"Limiting to {len(test_set)} samples")

    print("\n🔄 Running evaluation...")
    all_results = []

    pending_messages: List[List[Dict]] = []
    pending_truths: List[Dict] = []

    for sample in tqdm(test_set, desc="Evaluating"):
        messages = normalize_messages(sample["messages"])
        ground_truth_text = get_message_text(messages[-1])
        ground_truth, gt_valid = parse_json_safe(ground_truth_text)

        if not gt_valid:
            continue

        pending_messages.append(messages)
        pending_truths.append(ground_truth)

        if len(pending_messages) < args.batch_size:
            continue

        prediction_texts = generate_responses(
            model,
            tokenizer,
            pending_messages,
            max_new_tokens=args.max_new_tokens,
        )
        for prediction_text, truth in zip(prediction_texts, pending_truths):
            prediction, pred_valid = parse_json_safe(prediction_text)
            result = {
                "json_valid": pred_valid,
                "prediction_text": prediction_text,
                "ground_truth": truth,
            }
            if pred_valid:
                result.update(evaluate_sample(prediction, truth))
            all_results.append(result)
        pending_messages = []
        pending_truths = []

    if pending_messages:
        prediction_texts = generate_responses(
            model,
            tokenizer,
            pending_messages,
            max_new_tokens=args.max_new_tokens,
        )
        for prediction_text, truth in zip(prediction_texts, pending_truths):
            prediction, pred_valid = parse_json_safe(prediction_text)
            result = {
                "json_valid": pred_valid,
                "prediction_text": prediction_text,
                "ground_truth": truth,
            }
            if pred_valid:
                result.update(evaluate_sample(prediction, truth))
            all_results.append(result)

    metrics = compute_metrics(all_results)
    confusion_matrix = build_confusion_matrix(all_results)

    print_report(metrics, confusion_matrix, len(all_results))

    if args.output:
        output_data = {
            "metrics": metrics,
            "confusion_matrix": confusion_matrix,
            "num_samples": len(all_results),
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()
