#!/usr/bin/env python3
"""Interactive inference for the fine-tuned Canvas model."""

from __future__ import annotations

import argparse
import json
import random

import torch
from datasets import load_dataset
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


def load_samples(dataset_path: str):
    return load_dataset("json", data_files=dataset_path, split="train")


def parse_json_safe(text: str):
    text = (text or "").strip()
    if "<think>" in text:
        text = text.split("</think>")[-1].strip()
    start_idx = text.find("{")
    end_idx = text.rfind("}") + 1
    if start_idx == -1 or end_idx == 0:
        return None
    try:
        return json.loads(text[start_idx:end_idx])
    except json.JSONDecodeError:
        return None


def generate_response(model, tokenizer, messages):
    inputs = tokenizer.apply_chat_template(
        [message for message in messages if message["role"] != "assistant"],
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


def display_sample(idx: int, sample: dict, prediction: str) -> None:
    truth = parse_json_safe(sample["messages"][-1]["content"])
    pred = parse_json_safe(prediction)

    print("\n" + "=" * 72)
    print(f"SAMPLE {idx}")
    print("=" * 72)
    print("\nUser prompt:")
    print(sample["messages"][1]["content"][:800])

    print("\nGround truth:")
    print(json.dumps(truth, ensure_ascii=False, indent=2)[:2000] if truth else sample["messages"][-1]["content"][:2000])

    print("\nPrediction:")
    print(json.dumps(pred, ensure_ascii=False, indent=2)[:2000] if pred else prediction[:2000])

    if truth and pred:
        print("\nComponent match:", "yes" if truth.get("component") == pred.get("component") else "no")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive inference for Canvas model")
    parser.add_argument("--model", type=str, default=str(config.OUTPUT_DIR / "lora_adapter"))
    parser.add_argument("--dataset", type=str, default=str(config.TEST_DATASET_PATH))
    parser.add_argument("--batch", type=int, default=0, help="Show N random samples instead of interactive mode")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    dataset = load_samples(args.dataset)
    print(f"Loaded {len(dataset)} samples from {args.dataset}")

    if args.batch > 0:
        for idx in random.sample(range(len(dataset)), min(args.batch, len(dataset))):
            prediction = generate_response(model, tokenizer, dataset[idx]["messages"])
            display_sample(idx, dataset[idx], prediction)
        return

    print("\nPress Enter for a random sample, or type q to quit.")
    while True:
        command = input("\n> ").strip().lower()
        if command == "q":
            break
        idx = random.randrange(len(dataset))
        prediction = generate_response(model, tokenizer, dataset[idx]["messages"])
        display_sample(idx, dataset[idx], prediction)


if __name__ == "__main__":
    main()
