#!/usr/bin/env python3
"""Evaluate a fine-tuned Canvas model on the held-out test set."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

from . import config


def load_model(model_path: str):
    print(f"Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=False,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=config.CHAT_TEMPLATE)
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def load_test_set(dataset_path: str):
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    print(f"Loaded {len(dataset)} test samples from {dataset_path}")
    return dataset


def parse_json_safe(text: str) -> Tuple[Dict[str, Any], bool]:
    text = (text or "").strip()
    if "<think>" in text:
        text = text.split("</think>")[-1].strip()
    start_idx = text.find("{")
    end_idx = text.rfind("}") + 1
    if start_idx == -1 or end_idx == 0:
        return {}, False
    try:
        return json.loads(text[start_idx:end_idx]), True
    except json.JSONDecodeError:
        return {}, False


def canonicalize(obj: Dict[str, Any]) -> Dict[str, Any]:
    props = obj.get("props") if isinstance(obj.get("props"), dict) else {}
    navigation = obj.get("navigation") if isinstance(obj.get("navigation"), dict) else {}
    nav_type = navigation.get("type") or navigation.get("resolvedType") or navigation.get("requestedType") or props.get("routeType")

    products = []
    raw_products = props.get("products") if isinstance(props.get("products"), list) else []
    for item in raw_products:
        if isinstance(item, dict) and item.get("sku"):
            products.append(str(item["sku"]))

    sku = str(props.get("sku") or navigation.get("sku") or navigation.get("id") or "").strip()
    sku2 = str(navigation.get("sku2") or navigation.get("skuB") or "").strip()
    feature_id = str(props.get("selectedFeatureId") or props.get("featureId") or navigation.get("featureId") or "").strip()
    customer_tab = str(props.get("customerTab") or navigation.get("customerTab") or "").strip()
    form_preferences = obj.get("form_preferences") if isinstance(obj.get("form_preferences"), dict) else None
    saved_preferences = form_preferences.get("saved") if isinstance(form_preferences, dict) else None
    saved_preferences = saved_preferences if isinstance(saved_preferences, dict) else {}

    return {
        "component": obj.get("component"),
        "navigation_type": nav_type,
        "sku": sku,
        "sku2": sku2,
        "products": sorted(products),
        "feature_id": feature_id,
        "customer_tab": customer_tab,
        "saved_preferences": saved_preferences,
    }


def generate_response(model, tokenizer, messages: List[Dict[str, Any]]) -> str:
    input_messages = [message for message in messages if message["role"] != "assistant"]
    inputs = tokenizer.apply_chat_template(
        input_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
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


def evaluate_sample(pred: Dict[str, Any], truth: Dict[str, Any]) -> Dict[str, Any]:
    pred_canon = canonicalize(pred)
    truth_canon = canonicalize(truth)

    result = {
        "component_correct": pred_canon["component"] == truth_canon["component"],
        "navigation_type_correct": pred_canon["navigation_type"] == truth_canon["navigation_type"],
        "sku_correct": pred_canon["sku"] == truth_canon["sku"],
        "sku_pair_correct": {pred_canon["sku"], pred_canon["sku2"]} == {truth_canon["sku"], truth_canon["sku2"]},
        "products_correct": pred_canon["products"] == truth_canon["products"],
        "feature_id_correct": pred_canon["feature_id"] == truth_canon["feature_id"],
        "customer_tab_correct": pred_canon["customer_tab"] == truth_canon["customer_tab"],
        "form_preferences_correct": pred_canon["saved_preferences"] == truth_canon["saved_preferences"],
        "exact_match": pred_canon == truth_canon,
        "pred_component": pred_canon["component"],
        "true_component": truth_canon["component"],
    }
    return result


def compute_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    total = len(results)
    metrics["json_valid_rate"] = sum(1 for item in results if item["json_valid"]) / total if total else 0.0
    valid_results = [item for item in results if item["json_valid"]]
    if not valid_results:
        return metrics

    def rate(key: str) -> float:
        return sum(1 for item in valid_results if item.get(key)) / len(valid_results)

    metrics["component_accuracy"] = rate("component_correct")
    metrics["navigation_type_accuracy"] = rate("navigation_type_correct")
    metrics["sku_accuracy"] = rate("sku_correct")
    metrics["sku_pair_accuracy"] = rate("sku_pair_correct")
    metrics["products_accuracy"] = rate("products_correct")
    metrics["feature_id_accuracy"] = rate("feature_id_correct")
    metrics["customer_tab_accuracy"] = rate("customer_tab_correct")
    metrics["form_preferences_accuracy"] = rate("form_preferences_correct")
    metrics["exact_match_rate"] = rate("exact_match")

    component_counts = defaultdict(lambda: {"correct": 0, "total": 0})
    for item in valid_results:
        true_component = item["true_component"]
        component_counts[true_component]["total"] += 1
        if item["component_correct"]:
            component_counts[true_component]["correct"] += 1
    metrics["per_component_accuracy"] = {
        component: counts["correct"] / counts["total"]
        for component, counts in component_counts.items()
        if counts["total"]
    }
    return metrics


def build_confusion_matrix(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    components = ["Display", "Product", "Comparison", "Feature"]
    matrix = {true: {pred: 0 for pred in components} for true in components}
    for item in results:
        if not item["json_valid"]:
            continue
        true_component = item["true_component"]
        pred_component = item["pred_component"]
        if true_component in matrix and pred_component in matrix[true_component]:
            matrix[true_component][pred_component] += 1
    return matrix


def print_report(metrics: Dict[str, Any], confusion_matrix: Dict[str, Dict[str, int]], num_samples: int) -> None:
    print("\n" + "=" * 72)
    print("EVALUATION REPORT")
    print("=" * 72)
    print(f"Samples:                  {num_samples}")
    print(f"JSON valid rate:          {metrics.get('json_valid_rate', 0):.1%}")
    print(f"Component accuracy:       {metrics.get('component_accuracy', 0):.1%}")
    print(f"Navigation type accuracy: {metrics.get('navigation_type_accuracy', 0):.1%}")
    print(f"SKU accuracy:             {metrics.get('sku_accuracy', 0):.1%}")
    print(f"SKU pair accuracy:        {metrics.get('sku_pair_accuracy', 0):.1%}")
    print(f"Products accuracy:        {metrics.get('products_accuracy', 0):.1%}")
    print(f"Feature ID accuracy:      {metrics.get('feature_id_accuracy', 0):.1%}")
    print(f"Customer tab accuracy:    {metrics.get('customer_tab_accuracy', 0):.1%}")
    print(f"Form pref accuracy:       {metrics.get('form_preferences_accuracy', 0):.1%}")
    print(f"Exact match rate:         {metrics.get('exact_match_rate', 0):.1%}")

    print("\nPer-component accuracy")
    for component, accuracy in metrics.get("per_component_accuracy", {}).items():
        print(f"  {component:12s} {accuracy:.1%}")

    print("\nConfusion matrix (rows=true, cols=pred)")
    header = " " * 14 + "".join(f"{component[:10]:>12s}" for component in ["Display", "Product", "Comparison", "Feature"])
    print(header)
    for true_component, row in confusion_matrix.items():
        rendered = f"{true_component[:12]:12s}  "
        rendered += "".join(f"{row[pred_component]:12d}" for pred_component in ["Display", "Product", "Comparison", "Feature"])
        print(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fine-tuned Canvas model")
    parser.add_argument("--model", type=str, default=str(config.OUTPUT_DIR / "lora_adapter"))
    parser.add_argument("--dataset", type=str, default=str(config.TEST_DATASET_PATH))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    dataset = load_test_set(args.dataset)
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    results: List[Dict[str, Any]] = []
    invalid_truth = 0
    print("\nRunning evaluation...")
    for sample in tqdm(dataset, desc="Evaluating"):
        truth, truth_ok = parse_json_safe(sample["messages"][-1]["content"])
        if not truth_ok:
            invalid_truth += 1
            continue

        prediction_text = generate_response(model, tokenizer, sample["messages"])
        prediction, pred_ok = parse_json_safe(prediction_text)
        row = {
            "json_valid": pred_ok,
            "prediction_text": prediction_text,
            "ground_truth": truth,
        }
        if pred_ok:
            row.update(evaluate_sample(prediction, truth))
        results.append(row)

    metrics = compute_metrics(results)
    confusion_matrix = build_confusion_matrix(results)
    print_report(metrics, confusion_matrix, len(results))
    if invalid_truth:
        print(f"\nSkipped {invalid_truth} rows because ground-truth JSON was invalid.")

    if args.output:
        payload = {
            "metrics": metrics,
            "confusion_matrix": confusion_matrix,
            "num_samples": len(results),
            "results": results,
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\nSaved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
