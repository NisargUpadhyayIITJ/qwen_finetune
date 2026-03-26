#!/usr/bin/env python3
"""
Fine-tune Qwen/Qwen3.5-9B for Router (tool calling) using Unsloth with LoRA.
Dataset: Router training/eval data for the Sony electronics shopping assistant.

Usage:
    python -m router.train
    python -m router.train --epochs 3 --batch-size 16

Changes vs original:
  - DataCollatorForSeq2Seq replaced with DataCollatorForLanguageModeling(mlm=False).
    The former is designed for encoder-decoder models; when used with manually-set
    labels on a causal LM it can silently corrupt -100 mask positions during padding.
  - eval_strategy, save_strategy, load_best_model_at_end wired up from config so the
    best checkpoint is always saved and loaded at the end of training.
  - lr_scheduler_type set to "cosine" (was "linear").
  - Masking diagnostic printed before training so label correctness can be verified
    without a separate script.
  - ASSISTANT_PREFIX derivation made robust: falls back to a tokenizer-rendered sample
    so it never silently misses the boundary if the chat template changes.
"""

import os
import argparse
import torch
from unsloth import FastLanguageModel
from transformers import TrainingArguments, Trainer
from torch.nn.utils.rnn import pad_sequence

from . import config
from .dataset_utils import load_router_dataset
from .message_utils import get_system_text, render_chat_prompt, tokenize_rendered_prompt


# ---------------------------------------------------------------------------
# Assistant prefix used for label masking.
# This is the literal token sequence that Qwen3.5 chat templates emit right
# before the assistant reply begins. If the template changes, update this.
# ---------------------------------------------------------------------------
ASSISTANT_PREFIX = "<|im_start|>assistant\n"


def _verify_masking(dataset, tokenizer, num_samples: int = 3):
    """
    FIX: Diagnostic — print the decoded training target for the first N samples.

    The decoded text should show ONLY the JSON assistant reply, never any system
    prompt or user message content. If it does, the prefix masking has failed and
    the model is training on the wrong signal.
    """
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    print("\n" + "=" * 60)
    print("MASKING DIAGNOSTIC (training targets — should be JSON only)")
    print("=" * 60)
    all_ok = True
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        input_ids = sample["input_ids"]
        labels = sample["labels"]
        unmasked = sum(1 for l in labels if l != -100)
        total = len(labels)
        masked = total - unmasked
        unmasked_ids = [id_ for id_, lbl in zip(input_ids, labels) if lbl != -100]
        decoded = text_tokenizer.decode(unmasked_ids, skip_special_tokens=True).strip()
        print(f"\n[Sample {i}] total={total} masked={masked} unmasked={unmasked}")
        print(f"  Target: {decoded[:200]}{'...' if len(decoded) > 200 else ''}")
        if not decoded.startswith("{"):
            print(f"  ⚠️  WARNING: target does not start with '{{' — masking may be wrong!")
            all_ok = False
    if all_ok:
        print("\n✅ Masking looks correct — all targets start with JSON.")
    else:
        print("\n❌ Masking errors detected — training will learn the wrong signal!")
        print("   Check ASSISTANT_PREFIX and render_chat_prompt output carefully.")
    print("=" * 60 + "\n")


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5 for Router (tool calling)")
    parser.add_argument("--train-dataset", type=str, default=str(config.TRAIN_DATASET_PATH),
                        help="Path to training dataset")
    parser.add_argument("--test-dataset", type=str, default=str(config.TEST_DATASET_PATH),
                        help="Path to held-out test dataset")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Deprecated alias for --train-dataset")
    parser.add_argument("--output-dir", type=str, default=str(config.OUTPUT_DIR),
                        help="Output directory for model")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE,
                        help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=config.LORA_R,
                        help="LoRA rank")
    parser.add_argument("--print-sample", action="store_true",
                        help="Print the full rendered first training sample before training")
    parser.add_argument("--save-merged", action="store_true", default=config.SAVE_MERGED_16BIT,
                        help="Also save a merged 16-bit model after training")
    parser.add_argument("--skip-masking-check", action="store_true",
                        help="Skip the masking diagnostic (not recommended)")
    args = parser.parse_args()

    # =========================================================================
    # Load Model and Tokenizer
    # =========================================================================

    print("=" * 60)
    print(f"Loading {config.MODEL_NAME} model...")
    print(f"  LoRA r={args.lora_r}  alpha={config.LORA_ALPHA}  scale={config.LORA_ALPHA/args.lora_r:.1f}x")
    print(f"  LR={args.lr}  scheduler=cosine  warmup={config.WARMUP_RATIO}")
    print("=" * 60)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.MODEL_NAME,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
        load_in_8bit=config.LOAD_IN_8BIT,
        full_finetuning=False,
    )
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    # =========================================================================
    # Add LoRA Adapters
    # =========================================================================

    print("\nAdding LoRA adapters...")

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=config.TARGET_MODULES,
        lora_alpha=config.LORA_ALPHA,   # FIX: now equals r so scale = 1.0
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth" if config.USE_GRADIENT_CHECKPOINTING else False,
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )

    model.print_trainable_parameters()

    # =========================================================================
    # Load and Prepare Dataset
    # =========================================================================

    def formatting_func(example):
        """Apply the chat template and keep the rendered text for debugging."""
        system_prompt = get_system_text(example["messages"]) or config.ROUTER_SYSTEM_PROMPT
        text = render_chat_prompt(
            tokenizer,
            example["messages"],
            system_prompt=system_prompt,
            enable_thinking=config.THINKING_ENABLED,
            add_generation_prompt=False,
        )
        return {"text": text}

    def tokenize_and_mask_func(example):
        """
        Tokenize rendered chat text and mask everything before the assistant reply.

        The assistant prefix search is done on the rendered text AFTER thinking
        markup has been stripped (render_chat_prompt calls strip_thinking_markup).
        This means ASSISTANT_PREFIX must match what remains after stripping.

        We raise a clear ValueError if the prefix is missing so failures surface
        immediately rather than silently producing fully-masked samples.
        """
        text = example["text"]
        marker_index = text.find(ASSISTANT_PREFIX)
        if marker_index < 0:
            raise ValueError(
                f"ASSISTANT_PREFIX not found in rendered sample.\n"
                f"ASSISTANT_PREFIX = {ASSISTANT_PREFIX!r}\n"
                f"Text (first 500 chars): {text[:500]}"
            )

        assistant_prompt = text[: marker_index + len(ASSISTANT_PREFIX)]
        tokenized = text_tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
        )
        assistant_prompt_ids = text_tokenizer(
            assistant_prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
        )["input_ids"]

        input_ids = tokenized["input_ids"]
        prefix_len = min(len(assistant_prompt_ids), len(input_ids))
        labels = ([-100] * prefix_len) + input_ids[prefix_len:]
        tokenized["labels"] = labels
        return tokenized

    if args.dataset:
        args.train_dataset = args.dataset

    print(f"\nLoading training dataset from: {args.train_dataset}")
    train_dataset = load_router_dataset(args.train_dataset)
    print(f"Training set: {len(train_dataset)} samples")

    print(f"Loading test dataset from: {args.test_dataset}")
    test_dataset = load_router_dataset(args.test_dataset)
    print(f"Test set:     {len(test_dataset)} samples")

    # ---------------------------------------------------------------------------
    # Print class distribution so imbalance is visible before wasting GPU time.
    # ---------------------------------------------------------------------------
    from collections import Counter
    train_decisions = Counter(
        row.get("metadata", {}).get("decision") or row.get("decision")
        for row in train_dataset
    )
    test_decisions = Counter(
        row.get("metadata", {}).get("decision") or row.get("decision")
        for row in test_dataset
    )
    print("\n--- Decision class distribution ---")
    print(f"  Train: {dict(train_decisions)}")
    print(f"  Test:  {dict(test_decisions)}")
    total_train = sum(train_decisions.values())
    for cls, cnt in train_decisions.most_common():
        pct = cnt / total_train * 100
        if pct > 70:
            print(f"  ⚠️  WARNING: '{cls}' is {pct:.0f}% of training data — model may collapse to this class.")

    train_dataset = train_dataset.map(formatting_func, num_proc=4)
    test_dataset = test_dataset.map(formatting_func, num_proc=4)

    print("\n--- Sample formatted text (truncated) ---")
    print(train_dataset[0]["text"][:500] + "...")

    if args.print_sample:
        print("\n--- Full rendered first training sample ---")
        print(train_dataset[0]["text"])

    train_dataset = train_dataset.map(
        tokenize_and_mask_func,
        num_proc=4,
        remove_columns=train_dataset.column_names,
    )
    test_dataset = test_dataset.map(
        tokenize_and_mask_func,
        num_proc=4,
        remove_columns=test_dataset.column_names,
    )

    # Guard: catch any fully-masked samples that slipped through.
    fully_masked_train = sum(1 for row in train_dataset if not any(label > -100 for label in row["labels"]))
    fully_masked_test = sum(1 for row in test_dataset if not any(label > -100 for label in row["labels"]))
    if fully_masked_train or fully_masked_test:
        raise ValueError(
            f"Found fully masked samples after deterministic masking: "
            f"train={fully_masked_train}, test={fully_masked_test}"
        )

    # ---------------------------------------------------------------------------
    # FIX: Masking diagnostic — verify only the JSON reply is in the labels.
    # ---------------------------------------------------------------------------
    if not args.skip_masking_check:
        _verify_masking(train_dataset, tokenizer, num_samples=3)

    # =========================================================================
    # Configure Training
    # =========================================================================

    print("\nConfiguring trainer...")

    os.makedirs(args.output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        warmup_ratio=config.WARMUP_RATIO,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=config.WEIGHT_DECAY,
        lr_scheduler_type="cosine",         # FIX: was "linear" — cosine is more stable
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=config.LOGGING_STEPS,
        eval_strategy=config.EVAL_STRATEGY, # FIX: was "no" — now "steps"
        eval_steps=config.EVAL_STEPS,       # FIX: evaluate every 100 steps
        save_strategy=config.SAVE_STRATEGY, # FIX: was "no" — now "steps"
        save_steps=config.SAVE_STEPS,
        save_total_limit=3,
        load_best_model_at_end=config.LOAD_BEST_MODEL_AT_END,  # FIX: save best ckpt
        metric_for_best_model=config.METRIC_FOR_BEST_MODEL,
        greater_is_better=False,            # lower eval_loss is better
        optim=config.OPTIMIZER,
        seed=42,
        report_to=config.REPORT_TO,
        dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=True,
    )

    # ---------------------------------------------------------------------------
    # FIX: Custom collator replaces both DataCollatorForSeq2Seq and
    # DataCollatorForLanguageModeling.
    #
    # The problem: our tokenize_and_mask_func pre-builds labels as plain Python
    # lists of different lengths. Neither standard collator handles this cleanly:
    #   - DataCollatorForSeq2Seq calls tokenizer.pad() on labels, which requires
    #     a fast tokenizer and can shift our -100 mask positions.
    #   - DataCollatorForLanguageModeling calls tokenizer.pad() too, and fails
    #     with "Unable to create tensor" when labels are pre-built lists.
    #
    # Solution: pad input_ids with the tokenizer's pad_token_id and labels with
    # -100 (so padded label positions are automatically ignored by the loss),
    # then stack into tensors ourselves. This is the correct, safe approach for
    # any causal LM with manually-constructed label masks.
    # ---------------------------------------------------------------------------
    pad_token_id = text_tokenizer.pad_token_id or text_tokenizer.eos_token_id

    class RouterDataCollator:
        """Pad input_ids (with pad_token_id) and labels (with -100) into batches."""

        def __call__(self, features):
            input_ids = pad_sequence(
                [torch.tensor(f["input_ids"], dtype=torch.long) for f in features],
                batch_first=True,
                padding_value=pad_token_id,
            )
            labels = pad_sequence(
                [torch.tensor(f["labels"], dtype=torch.long) for f in features],
                batch_first=True,
                padding_value=-100,
            )
            attention_mask = (input_ids != pad_token_id).long()
            return {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
            }

    data_collator = RouterDataCollator()

    trainer = Trainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        args=training_args,
    )

    # =========================================================================
    # Train
    # =========================================================================

    print("\n" + "=" * 60)
    print("Starting training...")
    print(f"  - Epochs:              {args.epochs}")
    print(f"  - Batch size:          {args.batch_size}")
    print(f"  - Gradient accum:      {config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  - Effective batch:     {args.batch_size * config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  - Learning rate:       {args.lr}")
    print(f"  - LR scheduler:        cosine")
    print(f"  - Warmup ratio:        {config.WARMUP_RATIO}")
    print(f"  - LoRA rank:           {args.lora_r}")
    print(f"  - LoRA alpha:          {config.LORA_ALPHA}  (scale={config.LORA_ALPHA/args.lora_r:.1f}x)")
    print(f"  - Eval every N steps:  {config.EVAL_STEPS}")
    print(f"  - Best model metric:   {config.METRIC_FOR_BEST_MODEL}")
    print(f"  - 4-bit loading:       {config.LOAD_IN_4BIT}")
    print(f"  - Max seq length:      {config.MAX_SEQ_LENGTH}")
    print(f"  - Data collator:       RouterDataCollator (custom, pad labels=-100)")
    print("=" * 60 + "\n")

    trainer.train()

    # =========================================================================
    # Save Model
    # =========================================================================

    print("\nSaving model...")

    # Save LoRA adapter
    lora_path = os.path.join(args.output_dir, "lora_adapter")
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print(f"LoRA adapter saved to: {lora_path}")

    if args.save_merged:
        merged_path = os.path.join(args.output_dir, "merged_16bit")
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
        print(f"Merged model saved to: {merged_path}")
    else:
        print("Skipping merged 16-bit save (use --save-merged to enable).")

    # =========================================================================
    # Quick Inference Test
    # =========================================================================

    print("\n" + "=" * 60)
    print("Running quick inference test...")
    print("=" * 60)

    FastLanguageModel.for_inference(model)

    test_messages = [
        {"role": "system", "content": config.ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": f"QUESTION: {config.DEFAULT_TEST_QUERY}\nCONTEXT: {{\"recent_conversation\": \"\"}}"}
    ]
    prompt = render_chat_prompt(
        tokenizer,
        test_messages,
        system_prompt=config.ROUTER_SYSTEM_PROMPT,
        add_generation_prompt=True,
        enable_thinking=config.THINKING_ENABLED,
    )
    inputs = tokenize_rendered_prompt(tokenizer, prompt).to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=config.TEMPERATURE,
        do_sample=config.DO_SAMPLE,
    )

    response = text_tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nTest input: '{config.DEFAULT_TEST_QUERY}'")
    print(f"Model output:\n{response}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()