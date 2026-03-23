#!/usr/bin/env python3
"""
Fine-tune Qwen/Qwen3.5-9B for Router (tool calling) using Unsloth with LoRA.
Dataset: Router training/eval data for the Sony electronics shopping assistant.

Usage:
    python -m router.train
    python -m router.train --epochs 3 --batch-size 16
"""

import os
import argparse
import torch
from unsloth import FastLanguageModel
from transformers import TrainingArguments, DataCollatorForSeq2Seq, Trainer

from . import config
from .dataset_utils import load_router_dataset
from .message_utils import get_system_text, render_chat_prompt, tokenize_rendered_prompt


ASSISTANT_PREFIX = "<|im_start|>assistant\n"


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
    args = parser.parse_args()

    # =========================================================================
    # Load Model and Tokenizer
    # =========================================================================

    print("=" * 60)
    print(f"Loading {config.MODEL_NAME} model...")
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
        lora_alpha=config.LORA_ALPHA,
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
        """Tokenize rendered chat text and mask everything before the assistant reply."""
        text = example["text"]
        marker_index = text.find(ASSISTANT_PREFIX)
        if marker_index < 0:
            raise ValueError("Assistant prefix not found in rendered training sample.")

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

    fully_masked_train = sum(1 for row in train_dataset if not any(label > -100 for label in row["labels"]))
    fully_masked_test = sum(1 for row in test_dataset if not any(label > -100 for label in row["labels"]))
    if fully_masked_train or fully_masked_test:
        raise ValueError(
            f"Found fully masked samples after deterministic masking: "
            f"train={fully_masked_train}, test={fully_masked_test}"
        )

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
        lr_scheduler_type="linear",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=config.LOGGING_STEPS,
        eval_strategy=config.EVAL_STRATEGY,
        save_strategy=config.SAVE_STRATEGY,
        save_total_limit=3,
        optim=config.OPTIMIZER,
        seed=42,
        report_to=config.REPORT_TO,
        # group_by_length=config.GROUP_BY_LENGTH,
        dataloader_num_workers=config.DATALOADER_NUM_WORKERS,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=text_tokenizer),
        args=training_args,
    )

    # =========================================================================
    # Train
    # =========================================================================

    print("\n" + "=" * 60)
    print("Starting training...")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Gradient accumulation: {config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  - Effective batch size: {args.batch_size * config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  - Learning rate: {args.lr}")
    print(f"  - LoRA rank: {args.lora_r}")
    print(f"  - 4-bit loading: {config.LOAD_IN_4BIT}")
    print(f"  - Max sequence length: {config.MAX_SEQ_LENGTH}")
    print(f"  - Optimizer: {config.OPTIMIZER}")
    print(f"  - Gradient checkpointing: {config.USE_GRADIENT_CHECKPOINTING}")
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
