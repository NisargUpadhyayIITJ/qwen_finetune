#!/usr/bin/env python3
"""
vLLM server script for the fine-tuned Router model.
Provides OpenAI-compatible API endpoint.

Usage:
    python -m router.serve                    # Serve merged model
    python -m router.serve --use-lora         # Serve with LoRA adapter
    python -m router.serve --port 8000        # Custom port
"""

import argparse
import subprocess
import sys

from . import config


def main():
    parser = argparse.ArgumentParser(description="Serve fine-tuned Router with vLLM")
    parser.add_argument("--model-path", type=str,
                        default=str(config.OUTPUT_DIR / "merged_16bit"),
                        help="Path to merged model")
    parser.add_argument("--lora-path", type=str,
                        default=str(config.OUTPUT_DIR / "lora_adapter"),
                        help="Path to LoRA adapter")
    parser.add_argument("--base-model", type=str,
                        default=config.MODEL_NAME,
                        help="Base model for LoRA serving")
    parser.add_argument("--use-lora", action="store_true",
                        help="Use LoRA adapter instead of merged model")
    parser.add_argument("--model-name", type=str, default=config.DEFAULT_MODEL_NAME,
                        help="Name to serve the model as")
    parser.add_argument("--host", type=str, default=config.DEFAULT_HOST,
                        help="Host to bind to")
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT,
                        help="Port to bind to")
    parser.add_argument("--max-model-len", type=int, default=config.MAX_SEQ_LENGTH,
                        help="Maximum sequence length")
    parser.add_argument("--gpu-memory-utilization", type=float,
                        default=config.GPU_MEMORY_UTILIZATION,
                        help="GPU memory utilization (0.0-1.0)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism")
    # Legacy support
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy output paths (outputs/ instead of outputs/router/)")

    args = parser.parse_args()

    # Use legacy paths if requested
    if args.legacy:
        args.model_path = str(config.LEGACY_OUTPUT_DIR / "merged_16bit")
        args.lora_path = str(config.LEGACY_OUTPUT_DIR / "lora_adapter")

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
        cmd.extend([
            "--model", args.base_model,
            "--enable-lora",
            "--lora-modules", f"{args.model_name}={args.lora_path}",
        ])
        print(f"🔧 Serving Router with LoRA adapter")
        print(f"   Base model: {args.base_model}")
        print(f"   LoRA path:  {args.lora_path}")
    else:
        cmd.extend([
            "--model", args.model_path,
            "--served-model-name", args.model_name,
        ])
        print(f"🔧 Serving Router (merged model)")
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

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped.")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
