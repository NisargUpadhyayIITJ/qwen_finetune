#!/usr/bin/env python3
"""Fine-tune Qwen3.5-9B for the Canvas agent using Unsloth + LoRA."""

from __future__ import annotations

import argparse
import builtins
import inspect
import math
import os
import random
import sys
import warnings
from pathlib import Path

try:
    import unsloth
except Exception as exc:
    if not isinstance(exc, NameError):
        raise
    if not any(name in str(exc) for name in ("auto_docstring", "strict", "interval")):
        raise

    # Transformers 5.4 config classes reference these symbols when Unsloth re-execs
    # their source; seed them into builtins, then retry the import cleanly.
    from huggingface_hub.dataclasses import strict
    from transformers.utils import auto_docstring
    from transformers.utils.type_validators import interval

    builtins.auto_docstring = auto_docstring
    builtins.strict = strict
    builtins.interval = interval

    for module_name in list(sys.modules):
        if module_name == "unsloth" or module_name.startswith("unsloth."):
            del sys.modules[module_name]

    warnings.filterwarnings(
        "ignore",
        message=r"WARNING: Unsloth should be imported before .*",
        category=UserWarning,
    )
    import unsloth

import torch
from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

from . import config


def _unwrap_text_tokenizer(processing_class):
    return getattr(processing_class, "tokenizer", processing_class)


def _safe_token_string(tokenizer, attr_name: str):
    token = getattr(tokenizer, attr_name, None)
    if not token or token == "<EOS_TOKEN>" or token == "<PAD_TOKEN>":
        return None
    if not hasattr(tokenizer, "convert_tokens_to_ids"):
        return token
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    if token_id is None:
        return None
    try:
        if isinstance(token_id, int) and getattr(tokenizer, "unk_token_id", None) is not None and token_id == tokenizer.unk_token_id:
            return None
    except Exception:
        pass
    return token


def _format_messages(tokenizer, example: dict) -> dict:
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def _load_datasets(train_path: str, eval_path: str):
    return load_dataset(
        "json",
        data_files={"train": train_path, "test": eval_path},
    )


def _gpu_total_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 ** 3)


def _resolve_gradient_checkpointing(mode: str) -> bool | str:
    normalized = (mode or "auto").strip().lower()
    if normalized in {"false", "off", "none", "0"}:
        return False
    if normalized in {"true", "on", "unsloth"}:
        return "unsloth"
    return "unsloth"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5-9B for Canvas planning")
    parser.add_argument("--train-dataset", type=str, default=str(config.TRAIN_DATASET_PATH))
    parser.add_argument("--eval-dataset", type=str, default=str(config.TEST_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(config.OUTPUT_DIR))
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--lora-r", type=int, default=config.LORA_R)
    parser.add_argument("--max-seq-length", type=int, default=config.TRAIN_MAX_SEQ_LENGTH)
    parser.add_argument("--eval-strategy", type=str, default=config.EVAL_STRATEGY)
    parser.add_argument("--save-strategy", type=str, default=config.SAVE_STRATEGY)
    parser.add_argument("--train-eval-limit", type=int, default=config.TRAIN_EVAL_LIMIT)
    parser.add_argument("--gradient-checkpointing", type=str, default=config.GRADIENT_CHECKPOINTING_MODE)
    parser.add_argument("--activation-offloading", action="store_true", default=config.ACTIVATION_OFFLOADING)
    parser.add_argument("--save-merged", action="store_true", help="Also export a merged 16-bit checkpoint")
    args = parser.parse_args()

    random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    gradient_checkpointing_mode = _resolve_gradient_checkpointing(args.gradient_checkpointing)

    print("=" * 72)
    print(f"Loading model: {config.MODEL_NAME}")
    print("=" * 72)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.MODEL_NAME,
        max_seq_length=args.max_seq_length,
        load_in_4bit=config.LOAD_IN_4BIT,
        load_in_8bit=config.LOAD_IN_8BIT,
        full_finetuning=False,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=config.CHAT_TEMPLATE)
    text_tokenizer = _unwrap_text_tokenizer(tokenizer)

    eos_token = _safe_token_string(text_tokenizer, "eos_token")
    eos_token_id = getattr(text_tokenizer, "eos_token_id", None)
    if not eos_token and eos_token_id is not None and hasattr(text_tokenizer, "convert_ids_to_tokens"):
        candidate = text_tokenizer.convert_ids_to_tokens(eos_token_id)
        if candidate and candidate not in {"<EOS_TOKEN>", "<PAD_TOKEN>"}:
            eos_token = candidate
            text_tokenizer.eos_token = eos_token
    pad_token = _safe_token_string(text_tokenizer, "pad_token")
    if not pad_token and eos_token:
        text_tokenizer.pad_token = eos_token
        pad_token = eos_token

    print(f"Using processing class: {type(tokenizer).__name__}")
    print(f"Using text tokenizer:   {type(text_tokenizer).__name__}")
    print(f"EOS token: {repr(eos_token)}")
    print(f"PAD token: {repr(pad_token)}")

    print("\nAdding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=config.TARGET_MODULES,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing=gradient_checkpointing_mode,
        random_state=config.RANDOM_SEED,
        use_rslora=False,
        loftq_config=None,
    )
    model.print_trainable_parameters()

    print(f"\nLoading datasets:\n  train={args.train_dataset}\n  eval={args.eval_dataset}")
    dataset = _load_datasets(args.train_dataset, args.eval_dataset)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]
    sample_eval_messages = [message for message in eval_dataset[0]["messages"] if message["role"] != "assistant"]

    if args.train_eval_limit > 0 and len(eval_dataset) > args.train_eval_limit:
        eval_dataset = eval_dataset.select(range(args.train_eval_limit))

    print(f"Train rows: {len(train_dataset)}")
    print(f"Eval rows:  {len(eval_dataset)}")

    train_columns = train_dataset.column_names
    train_dataset = train_dataset.map(
        lambda row: _format_messages(text_tokenizer, row),
        remove_columns=train_columns,
        num_proc=min(8, os.cpu_count() or 1),
    )
    eval_columns = eval_dataset.column_names
    eval_dataset = eval_dataset.map(
        lambda row: _format_messages(text_tokenizer, row),
        remove_columns=eval_columns,
        num_proc=min(8, os.cpu_count() or 1),
    )

    print("\n--- Sample formatted prompt (truncated) ---")
    print(train_dataset[0]["text"][:1200] + "...")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = max(1, math.ceil(len(train_dataset) / max(1, args.batch_size * args.grad_accum)))
    total_train_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_train_steps * config.WARMUP_RATIO))

    training_kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_steps": warmup_steps,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": config.WEIGHT_DECAY,
        "lr_scheduler_type": "cosine",
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "logging_steps": config.LOGGING_STEPS,
        "save_strategy": args.save_strategy,
        "save_total_limit": config.SAVE_TOTAL_LIMIT,
        "optim": "adamw_8bit",
        "seed": config.RANDOM_SEED,
        "report_to": config.REPORT_TO or "none",
        "remove_unused_columns": True,
        "dataset_text_field": "text",
        "max_length": args.max_seq_length,
        "packing": False,
        "dataloader_num_workers": config.DATALOADER_NUM_WORKERS,
        "dataloader_pin_memory": config.DATALOADER_PIN_MEMORY,
        "auto_find_batch_size": config.AUTO_FIND_BATCH_SIZE,
        "eval_accumulation_steps": 1,
    }
    if config.DATALOADER_PERSISTENT_WORKERS and config.DATALOADER_NUM_WORKERS > 0:
        training_kwargs["dataloader_persistent_workers"] = True
    training_signature = inspect.signature(SFTConfig.__init__)
    if "evaluation_strategy" in training_signature.parameters:
        training_kwargs["evaluation_strategy"] = args.eval_strategy
    elif "eval_strategy" in training_signature.parameters:
        training_kwargs["eval_strategy"] = args.eval_strategy
    if "gradient_checkpointing" in training_signature.parameters:
        training_kwargs["gradient_checkpointing"] = bool(gradient_checkpointing_mode)
    if "gradient_checkpointing_kwargs" in training_signature.parameters and gradient_checkpointing_mode:
        training_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "completion_only_loss" in training_signature.parameters:
        training_kwargs["completion_only_loss"] = config.COMPLETION_ONLY_LOSS
    if "activation_offloading" in training_signature.parameters:
        training_kwargs["activation_offloading"] = args.activation_offloading
    if "eval_on_start" in training_signature.parameters:
        training_kwargs["eval_on_start"] = False

    training_args = SFTConfig(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "data_collator": DataCollatorForSeq2Seq(tokenizer=text_tokenizer),
        "args": training_args,
    }
    if args.eval_strategy.lower() != "no":
        trainer_kwargs["eval_dataset"] = eval_dataset
    trainer_signature = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = text_tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = text_tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("\n" + "=" * 72)
    print("Starting training")
    print("=" * 72)
    print(f"Epochs:                 {args.epochs}")
    print(f"Train batch size:       {args.batch_size}")
    print(f"Eval batch size:        {args.eval_batch_size}")
    print(f"Gradient accumulation:  {args.grad_accum}")
    print(f"Effective batch size:   {args.batch_size * args.grad_accum}")
    print(f"Warmup steps:           {warmup_steps}")
    print(f"Learning rate:          {args.lr}")
    print(f"LoRA rank:              {args.lora_r}")
    print(f"Max sequence length:    {args.max_seq_length}")
    print(f"Eval strategy:          {args.eval_strategy}")
    print(f"Gradient checkpointing: {gradient_checkpointing_mode}")
    print(f"Auto find batch size:   {config.AUTO_FIND_BATCH_SIZE}")
    print(f"Activation offloading:  {args.activation_offloading}")
    print(f"GPU memory (GiB):       {round(_gpu_total_memory_gb(), 1)}")

    trainer.train()

    lora_path = output_dir / "lora_adapter"
    print(f"\nSaving LoRA adapter to {lora_path}")
    model.save_pretrained(str(lora_path))
    tokenizer.save_pretrained(str(lora_path))

    if args.save_merged:
        merged_path = output_dir / "merged_16bit"
        print(f"Saving merged checkpoint to {merged_path}")
        model.save_pretrained_merged(str(merged_path), tokenizer, save_method="merged_16bit")

    print("\nRunning quick sanity-check generation...")
    FastLanguageModel.for_inference(model)
    inputs = text_tokenizer.apply_chat_template(
        sample_eval_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")
    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=0.0,
        do_sample=False,
        pad_token_id=text_tokenizer.eos_token_id,
    )
    response = text_tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    print(response[:1600])

    print("\n" + "=" * 72)
    print("Training complete")
    print("=" * 72)


if __name__ == "__main__":
    main()
