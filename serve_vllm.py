#!/usr/bin/env python3
"""
vLLM server script for the fine-tuned Qwen3 router model.
Provides OpenAI-compatible API endpoint.

Usage:
    python serve_vllm.py                    # Serve merged model
    python serve_vllm.py --use-lora         # Serve base model with LoRA adapter
    python serve_vllm.py --port 8080        # Custom port
"""

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Serve fine-tuned Qwen3 router with vLLM")
    parser.add_argument("--model-path", type=str, 
                        default="/mnt/volume-1-franklin/qwen_finetune/outputs/merged_16bit",
                        help="Path to merged model")
    parser.add_argument("--lora-path", type=str,
                        default="/mnt/volume-1-franklin/qwen_finetune/outputs/lora_adapter",
                        help="Path to LoRA adapter")
    parser.add_argument("--base-model", type=str,
                        default="unsloth/Qwen3-4B-Instruct-2507",
                        help="Base model for LoRA serving")
    parser.add_argument("--use-lora", action="store_true",
                        help="Use LoRA adapter instead of merged model")
    parser.add_argument("--model-name", type=str, default="router-qwen3-4b",
                        help="Name to serve the model as")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to bind to")
    parser.add_argument("--max-model-len", type=int, default=64000,
                        help="Maximum sequence length")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.2,
                        help="GPU memory utilization (0.0-1.0)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism")
    
    args = parser.parse_args()
    
    # Build command
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--dtype", "bfloat16",
        "--trust-remote-code",
    ]
    
    if args.use_lora:
        # Serve base model with LoRA adapter
        cmd.extend([
            "--model", args.base_model,
            "--enable-lora",
            "--lora-modules", f"{args.model_name}={args.lora_path}",
        ])
        print(f"🔧 Serving base model with LoRA adapter")
        print(f"   Base model: {args.base_model}")
        print(f"   LoRA path:  {args.lora_path}")
    else:
        # Serve merged model
        cmd.extend([
            "--model", args.model_path,
            "--served-model-name", args.model_name,
        ])
        print(f"🔧 Serving merged model")
        print(f"   Model path: {args.model_path}")
    
    print(f"\n📡 Server settings:")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Model name: {args.model_name}")
    print(f"   Max sequence length: {args.max_model_len}")
    print(f"   GPU memory utilization: {args.gpu_memory_utilization}")
    
    print(f"\n🚀 Starting vLLM server...")
    print(f"   API endpoint: http://{args.host}:{args.port}/v1")
    print(f"\n" + "=" * 60)
    
    # Run server
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped.")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
