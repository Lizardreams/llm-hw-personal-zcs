"""
Efficient Inference for Language Models - Individual Project
============================================================
Evaluates training-free KV cache compression methods on Pythia-70M.
Tests on wikitext and pg-19 datasets.

Usage:
    python run.py                          # Run with default settings
    python run.py --device cpu             # Run on CPU
    python run.py --max_new_tokens 100     # Generate more tokens
    python run.py --all_methods            # Test all available methods
"""

import argparse
import json
import os

import torch
import transformers
import datasets

from src.eval import run_evaluation, print_summary
from src.compress import get_compressor_methods


def main():
    parser = argparse.ArgumentParser(
        description="Efficient LLM Inference - KV Cache Compression Evaluation"
    )
    parser.add_argument(
        "--model", type=str, default="EleutherAI/pythia-70m",
        help="Model name (default: EleutherAI/pythia-70m)"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run on (default: cuda)"
    )
    parser.add_argument(
        "--datasets", type=str, nargs="+", default=["wikitext", "pg19"],
        help="Datasets to evaluate (default: wikitext pg19)"
    )
    parser.add_argument(
        "--methods", type=str, nargs="+", default=None,
        help="Specific methods to test (default: Dense, StreamingLLM, SnapKV, PyramidKV)"
    )
    parser.add_argument(
        "--all_methods", action="store_true",
        help="Test all available press methods"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=50,
        help="Maximum new tokens to generate (default: 50)"
    )
    parser.add_argument(
        "--max_samples", type=int, default=1,
        help="Number of samples per dataset (default: 1)"
    )
    parser.add_argument(
        "--compression_ratio", type=float, default=0.5,
        help="Compression ratio for KV cache (default: 0.5)"
    )
    parser.add_argument(
        "--output", type=str, default="results.json",
        help="Output file for results (default: results.json)"
    )

    args = parser.parse_args()

    if args.all_methods:
        methods = list(get_compressor_methods().keys())
    elif args.methods:
        methods = args.methods
    else:
        methods = ["Dense (Baseline)", "StreamingLLM", "SnapKV", "PyramidKV"]

    print("=" * 60)
    print("Efficient LLM Inference - Individual Project")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Datasets: {args.datasets}")
    print(f"Methods: {methods}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Compression ratio: {args.compression_ratio}")
    print("=" * 60)

    results = run_evaluation(
        model_name=args.model,
        device=args.device,
        datasets=args.datasets,
        press_methods=methods,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        compression_ratio=args.compression_ratio,
    )

    print_summary(results)

    # Save results
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
