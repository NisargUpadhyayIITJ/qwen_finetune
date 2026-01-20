#!/usr/bin/env python3
"""
Fine-tune Qwen3-4B-Instruct for Canvas agent using Unsloth with LoRA.
Dataset: Canvas training data for React component selection.

Usage:
    python -m canvas.train
    python -m canvas.train --epochs 3 --batch-size 16
"""

import os
import argparse
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq

from . import config


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3 for Canvas agent")
    parser.add_argument("--dataset", type=str, default=str(config.DATASET_PATH),
                        help="Path to training dataset")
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
    args = parser.parse_args()

    # =========================================================================
    # Load Model and Tokenizer
    # =========================================================================

    print("=" * 60)
    print("Loading Qwen3-4B-Instruct model...")
    print("=" * 60)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.MODEL_NAME,
        max_seq_length=config.MAX_SEQ_LENGTH,
        load_in_4bit=config.LOAD_IN_4BIT,
        load_in_8bit=config.LOAD_IN_8BIT,
        full_finetuning=False,
    )

    # Apply chat template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen3-instruct")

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
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )

    model.print_trainable_parameters()

    # =========================================================================
    # Load and Prepare Dataset
    # =========================================================================

    print(f"\nLoading dataset from: {args.dataset}")

    full_dataset = load_dataset("json", data_files=args.dataset, split="train")
    print(f"Full dataset size: {len(full_dataset)} samples")

    # Split into train/test
    splits = full_dataset.train_test_split(
        test_size=config.TEST_SPLIT_RATIO,
        seed=config.SPLIT_SEED
    )
    train_dataset = splits["train"]
    test_dataset = splits["test"]
    print(f"Train set: {len(train_dataset)} samples")
    print(f"Test set:  {len(test_dataset)} samples (held out)")

    def formatting_func(example):
        """Apply chat template to messages."""
        messages = example["messages"]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": text}

    train_dataset = train_dataset.map(formatting_func, num_proc=4)

    print("\n--- Sample formatted text (truncated) ---")
    print(train_dataset[0]["text"][:500] + "...")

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
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=3,
        optim="adamw_8bit",
        seed=42,
        report_to="wandb",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=config.MAX_SEQ_LENGTH,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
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

    # Save merged model (16-bit)
    merged_path = os.path.join(args.output_dir, "merged_16bit")
    model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
    print(f"Merged model saved to: {merged_path}")

    # =========================================================================
    # Quick Inference Test
    # =========================================================================

    print("\n" + "=" * 60)
    print("Running quick inference test...")
    print("=" * 60)

    FastLanguageModel.for_inference(model)

    test_messages = [
        {"role": "system", "content": config.CANVAS_SYSTEM_PROMPT},
        {"role": "user", "content": "User query: 'show me moisturizers'.\n\nRETRIEVED PRODUCT CONTEXT:\n[{\"sku\": \"123\", \"title\": \"Hydrating Cream\", \"brand\": \"Brand A\"}]\n\nReturn ONLY the JSON per OUTPUT FORMAT."}
    ]

    inputs = tokenizer.apply_chat_template(
        test_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=256,
        temperature=0.0,
        do_sample=False,
    )

    response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    print("\nTest input: 'show me moisturizers'")
    print(f"Model output:\n{response}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
