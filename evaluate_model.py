#!/usr/bin/env python3
"""
Evaluation script for fine-tuned Qwen3 router model.
Evaluates decision accuracy, tool selection, parameter extraction, and JSON validity.
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from tqdm import tqdm
import numpy as np

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_MODEL_PATH = "/mnt/volume-1-franklin/qwen_finetune/outputs/lora_adapter"
DEFAULT_DATASET_PATH = "/mnt/volume-1-franklin/qwen_finetune/router_training_data.jsonl"
MAX_SEQ_LENGTH = 4096
TEST_SPLIT_RATIO = 0.1
MAX_NEW_TOKENS = 512


def load_model(model_path: str):
    """Load the fine-tuned model."""
    print(f"Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def prepare_test_data(dataset_path: str, test_ratio: float = 0.1, seed: int = 42):
    """Load dataset and create test split."""
    print(f"Loading dataset from: {dataset_path}")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    
    # Split into train/test
    splits = dataset.train_test_split(test_size=test_ratio, seed=seed)
    test_set = splits["test"]
    print(f"Test set size: {len(test_set)} samples")
    return test_set


def parse_json_safe(text: str) -> Tuple[Dict, bool]:
    """Safely parse JSON from model output."""
    # Try to extract JSON from the text
    text = text.strip()
    
    # Remove any thinking tags if present
    if "<think>" in text:
        text = text.split("</think>")[-1].strip()
    
    # Find JSON object boundaries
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
    # Prepare input (without assistant response)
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
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    return response


def evaluate_sample(pred: Dict, truth: Dict) -> Dict:
    """Compare prediction with ground truth."""
    results = {
        "decision_correct": pred.get("decision") == truth.get("decision"),
        "tool_correct": pred.get("tool") == truth.get("tool"),
        "pred_decision": pred.get("decision"),
        "true_decision": truth.get("decision"),
        "pred_tool": pred.get("tool"),
        "true_tool": truth.get("tool"),
    }
    
    # Check parameters
    pred_params = pred.get("parameters", {})
    true_params = truth.get("parameters", {})
    
    # SKU match (for product_detail_refetch)
    if "sku" in true_params:
        results["sku_correct"] = pred_params.get("sku") == true_params.get("sku")
    
    # Query match (for knowledge base retrievers)
    if "query" in true_params:
        pred_query = pred_params.get("query", [])
        true_query = true_params.get("query", [])
        # Normalize to lists
        if isinstance(pred_query, str):
            pred_query = [pred_query]
        if isinstance(true_query, str):
            true_query = [true_query]
        results["query_match"] = pred_query == true_query
    
    # History SKUs match
    pred_skus = set(pred.get("history_skus", []))
    true_skus = set(truth.get("history_skus", []))
    results["history_skus_correct"] = pred_skus == true_skus
    
    return results


def compute_metrics(all_results: List[Dict]) -> Dict:
    """Compute aggregate metrics from all results."""
    metrics = {}
    
    # Overall accuracy
    metrics["json_valid_rate"] = sum(1 for r in all_results if r["json_valid"]) / len(all_results)
    
    valid_results = [r for r in all_results if r["json_valid"]]
    if not valid_results:
        return metrics
    
    metrics["decision_accuracy"] = sum(1 for r in valid_results if r["decision_correct"]) / len(valid_results)
    metrics["tool_accuracy"] = sum(1 for r in valid_results if r["tool_correct"]) / len(valid_results)
    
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
    
    if "tool_selection_accuracy" in metrics:
        print(f"  Tool Selection Acc:   {metrics['tool_selection_accuracy']:.1%}")
    if "sku_extraction_accuracy" in metrics:
        print(f"  SKU Extraction Acc:   {metrics['sku_extraction_accuracy']:.1%}")
    if "query_match_rate" in metrics:
        print(f"  Query Match Rate:     {metrics['query_match_rate']:.1%}")
    
    print(f"\n📈 PER-DECISION ACCURACY")
    print("-" * 40)
    for dec, acc in metrics.get("per_decision_accuracy", {}).items():
        print(f"  {dec:20s}: {acc:.1%}")
    
    print(f"\n📋 CONFUSION MATRIX (rows=actual, cols=predicted)")
    print("-" * 70)
    decisions = ["use_history", "call_tool", "history_and_tool", "chitchat"]
    
    # Header
    header = "            " + "".join(f"{d[:8]:>10s}" for d in decisions)
    print(header)
    
    # Rows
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
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Qwen3 router model")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to model")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Path to dataset")
    parser.add_argument("--test-ratio", type=float, default=TEST_SPLIT_RATIO, help="Test split ratio")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to evaluate")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON file")
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model)
    
    # Prepare test data
    test_set = prepare_test_data(args.dataset, args.test_ratio)
    
    if args.max_samples:
        test_set = test_set.select(range(min(args.max_samples, len(test_set))))
        print(f"Limiting to {len(test_set)} samples")
    
    # Evaluate
    print("\n🔄 Running evaluation...")
    all_results = []
    
    for sample in tqdm(test_set, desc="Evaluating"):
        messages = sample["messages"]
        
        # Get ground truth (last assistant message)
        ground_truth_text = messages[-1]["content"]
        ground_truth, gt_valid = parse_json_safe(ground_truth_text)
        
        if not gt_valid:
            continue  # Skip malformed ground truth
        
        # Generate prediction
        prediction_text = generate_response(model, tokenizer, messages)
        prediction, pred_valid = parse_json_safe(prediction_text)
        
        # Evaluate
        result = {
            "json_valid": pred_valid,
            "prediction_text": prediction_text,
            "ground_truth": ground_truth,
        }
        
        if pred_valid:
            result.update(evaluate_sample(prediction, ground_truth))
        
        all_results.append(result)
    
    # Compute metrics
    metrics = compute_metrics(all_results)
    confusion_matrix = build_confusion_matrix(all_results)
    
    # Print report
    print_report(metrics, confusion_matrix, len(all_results))
    
    # Save results if requested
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
