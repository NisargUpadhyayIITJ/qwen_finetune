#!/usr/bin/env python3
"""
Evaluation script for fine-tuned Canvas agent model.
Evaluates component accuracy, props correctness, and JSON validity.

Usage:
    python -m canvas.evaluate
    python -m canvas.evaluate --max-samples 100
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from tqdm import tqdm

from . import config


def load_model(model_path: str):
    """Load the fine-tuned model."""
    print(f"Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def prepare_test_data(dataset_path: str, test_ratio: float = 0.1, seed: int = 42):
    """Load dataset and create test split."""
    print(f"Loading dataset from: {dataset_path}")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    splits = dataset.train_test_split(test_size=test_ratio, seed=seed)
    test_set = splits["test"]
    print(f"Test set size: {len(test_set)} samples")
    return test_set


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

    response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    return response


def evaluate_sample(pred: Dict, truth: Dict) -> Dict:
    """Compare prediction with ground truth."""
    results = {
        "component_correct": pred.get("component") == truth.get("component"),
        "pred_component": pred.get("component"),
        "true_component": truth.get("component"),
    }

    # Check props
    pred_props = pred.get("props", {})
    true_props = truth.get("props", {})

    # Products match
    pred_products = pred_props.get("products", [])
    true_products = true_props.get("products", [])

    if isinstance(pred_products, list) and isinstance(true_products, list):
        # Normalize to SKU strings for comparison
        pred_skus = set()
        true_skus = set()
        for p in pred_products:
            if isinstance(p, str):
                pred_skus.add(p)
            elif isinstance(p, dict):
                pred_skus.add(p.get("sku", ""))
        for t in true_products:
            if isinstance(t, str):
                true_skus.add(t)
            elif isinstance(t, dict):
                true_skus.add(t.get("sku", ""))

        results["products_match"] = pred_skus == true_skus

    return results


def compute_metrics(all_results: List[Dict]) -> Dict:
    """Compute aggregate metrics from all results."""
    metrics = {}

    metrics["json_valid_rate"] = sum(1 for r in all_results if r["json_valid"]) / len(all_results)

    valid_results = [r for r in all_results if r["json_valid"]]
    if not valid_results:
        return metrics

    metrics["component_accuracy"] = sum(1 for r in valid_results if r["component_correct"]) / len(valid_results)

    # Per-component accuracy
    component_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in valid_results:
        true_comp = r["true_component"]
        component_counts[true_comp]["total"] += 1
        if r["component_correct"]:
            component_counts[true_comp]["correct"] += 1

    metrics["per_component_accuracy"] = {
        comp: counts["correct"] / counts["total"] if counts["total"] > 0 else 0
        for comp, counts in component_counts.items()
    }

    # Products match rate
    products_results = [r for r in valid_results if "products_match" in r]
    if products_results:
        metrics["products_match_rate"] = sum(1 for r in products_results if r["products_match"]) / len(products_results)

    return metrics


def build_confusion_matrix(all_results: List[Dict]) -> Dict:
    """Build confusion matrix for components."""
    components = ["Display", "Product", "Comparison", "Feature"]
    matrix = {true: {pred: 0 for pred in components} for true in components}

    valid_results = [r for r in all_results if r["json_valid"]]
    for r in valid_results:
        true_comp = r["true_component"]
        pred_comp = r["pred_component"]
        if true_comp in matrix and pred_comp in matrix[true_comp]:
            matrix[true_comp][pred_comp] += 1

    return matrix


def print_report(metrics: Dict, confusion_matrix: Dict, num_samples: int):
    """Print formatted evaluation report."""
    print("\n" + "=" * 70)
    print("                    EVALUATION REPORT")
    print("=" * 70)

    print(f"\n📊 OVERALL METRICS (n={num_samples})")
    print("-" * 40)
    print(f"  JSON Valid Rate:       {metrics.get('json_valid_rate', 0):.1%}")
    print(f"  Component Accuracy:    {metrics.get('component_accuracy', 0):.1%}")

    if "products_match_rate" in metrics:
        print(f"  Products Match Rate:   {metrics['products_match_rate']:.1%}")

    print(f"\n📈 PER-COMPONENT ACCURACY")
    print("-" * 40)
    for comp, acc in metrics.get("per_component_accuracy", {}).items():
        print(f"  {comp:15s}: {acc:.1%}")

    print(f"\n📋 CONFUSION MATRIX (rows=actual, cols=predicted)")
    print("-" * 70)
    components = ["Display", "Product", "Comparison", "Feature"]

    header = "            " + "".join(f"{c[:8]:>10s}" for c in components)
    print(header)

    for true_comp in components:
        row_total = sum(confusion_matrix.get(true_comp, {}).values())
        row = f"{true_comp[:10]:12s}"
        for pred_comp in components:
            count = confusion_matrix.get(true_comp, {}).get(pred_comp, 0)
            pct = (count / row_total * 100) if row_total > 0 else 0
            row += f"{pct:9.1f}%"
        print(row)

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Canvas agent model")
    parser.add_argument("--model", type=str,
                        default=str(config.OUTPUT_DIR / "lora_adapter"),
                        help="Path to model")
    parser.add_argument("--dataset", type=str,
                        default=str(config.DATASET_PATH),
                        help="Path to dataset")
    parser.add_argument("--test-ratio", type=float,
                        default=config.TEST_SPLIT_RATIO,
                        help="Test split ratio")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to evaluate")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    test_set = prepare_test_data(args.dataset, args.test_ratio)

    if args.max_samples:
        test_set = test_set.select(range(min(args.max_samples, len(test_set))))
        print(f"Limiting to {len(test_set)} samples")

    print("\n🔄 Running evaluation...")
    all_results = []

    for sample in tqdm(test_set, desc="Evaluating"):
        messages = sample["messages"]
        ground_truth_text = messages[-1]["content"]
        ground_truth, gt_valid = parse_json_safe(ground_truth_text)

        if not gt_valid:
            continue

        prediction_text = generate_response(model, tokenizer, messages)
        prediction, pred_valid = parse_json_safe(prediction_text)

        result = {
            "json_valid": pred_valid,
            "prediction_text": prediction_text,
            "ground_truth": ground_truth,
        }

        if pred_valid:
            result.update(evaluate_sample(prediction, ground_truth))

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
