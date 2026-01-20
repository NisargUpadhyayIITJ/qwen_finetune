#!/usr/bin/env python3
"""
Fine-tune Qwen3-4B-Instruct for tool calling using Unsloth with LoRA.
Dataset: Router training data for beauty shopping assistant.
"""

import os
import json
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
MAX_SEQ_LENGTH = 4096
LOAD_IN_4BIT = False  # Using 16-bit for H100
LOAD_IN_8BIT = False

# LoRA Configuration
LORA_R = 64  # Higher rank for tool-calling task
LORA_ALPHA = 64
LORA_DROPOUT = 0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training Configuration
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-4
NUM_EPOCHS = 5
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01

# Paths
DATASET_PATH = "/mnt/volume-1-franklin/qwen_finetune/router_training_data.jsonl"
OUTPUT_DIR = "/mnt/volume-1-franklin/qwen_finetune/outputs"

# ============================================================================
# Load Model and Tokenizer
# ============================================================================

print("=" * 60)
print("Loading Qwen3-4B-Instruct model...")
print("=" * 60)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=LOAD_IN_4BIT,
    load_in_8bit=LOAD_IN_8BIT,
    full_finetuning=False,
)

# Apply chat template
tokenizer = get_chat_template(tokenizer, chat_template="qwen3-instruct")

# ============================================================================
# Add LoRA Adapters
# ============================================================================

print("\nAdding LoRA adapters...")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=TARGET_MODULES,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    use_rslora=False,
    loftq_config=None,
)

# Print trainable parameters
model.print_trainable_parameters()

# ============================================================================
# Load and Prepare Dataset
# ============================================================================

print("\nLoading dataset...")

# Load full dataset
full_dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
print(f"Full dataset size: {len(full_dataset)} samples")

# Split into train/test (90/10) with fixed seed for reproducibility
TEST_SPLIT_RATIO = 0.1
SPLIT_SEED = 42
splits = full_dataset.train_test_split(test_size=TEST_SPLIT_RATIO, seed=SPLIT_SEED)
train_dataset = splits["train"]
test_dataset = splits["test"]
print(f"Train set: {len(train_dataset)} samples")
print(f"Test set:  {len(test_dataset)} samples (held out for evaluation)")

def formatting_func(example):
    """Apply chat template to messages."""
    messages = example["messages"]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return {"text": text}

# Apply formatting to training data only
train_dataset = train_dataset.map(formatting_func, num_proc=4)

# Show sample
print("\n--- Sample formatted text (truncated) ---")
print(train_dataset[0]["text"][:500] + "...")

# ============================================================================
# Configure Training
# ============================================================================

print("\nConfiguring trainer...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    warmup_ratio=WARMUP_RATIO,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    lr_scheduler_type="linear",
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=3,
    optim="adamw_8bit",
    seed=42,
    report_to="wandb",  # Disable wandb/tensorboard
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    args=training_args,
)

# ============================================================================
# Train
# ============================================================================

print("\n" + "=" * 60)
print("Starting training...")
print(f"  - Epochs: {NUM_EPOCHS}")
print(f"  - Batch size: {BATCH_SIZE}")
print(f"  - Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
print(f"  - Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
print(f"  - Learning rate: {LEARNING_RATE}")
print(f"  - LoRA rank: {LORA_R}")
print("=" * 60 + "\n")

trainer_stats = trainer.train()

# ============================================================================
# Save Model
# ============================================================================

print("\nSaving model...")

# Save LoRA adapter
lora_path = os.path.join(OUTPUT_DIR, "lora_adapter")
model.save_pretrained(lora_path)
tokenizer.save_pretrained(lora_path)
print(f"LoRA adapter saved to: {lora_path}")

# Save merged model (16-bit)
merged_path = os.path.join(OUTPUT_DIR, "merged_16bit")
model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
print(f"Merged model saved to: {merged_path}")

# ============================================================================
# Quick Inference Test
# ============================================================================

print("\n" + "=" * 60)
print("Running quick inference test...")
print("=" * 60)

FastLanguageModel.for_inference(model)

test_messages = [
    {
        "role": "system",
        "content": "You are the routing model for a beauty shopping assistant. Return STRICT JSON: {\"decision\":\"use_history|call_tool|history_and_tool|chitchat\",\"tool\":\"product_detail_refetch|product_knowledge_base_retriever|faq_knowledge_base_retriever\",\"parameters\":{},\"history_skus\":[],\"reason\":\"short\"}."
    },
    {
        "role": "user",
        "content": "QUESTION: show me vitamin c serum\nCONTEXT: {\"recent_conversation\": \"\"}"
    }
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
print("\nTest input: 'show me vitamin c serum'")
print(f"Model output:\n{response}")

print("\n" + "=" * 60)
print("Training complete!")
print("=" * 60)
