import torch
import time
from typing import Dict, List, Any

from .model import load_model_and_tokenizer
from .data import load_wikitext, load_pg19
from .compress import get_compressor_methods
from .metrics import count_flops_per_token, compute_ppl


def generate_with_kv_compression(model, input_ids, compressor, max_new_tokens, tokenizer, device):
    """
    Manual generation loop with KV cache compression after each step.
    This allows us to compress the KV cache during autoregressive generation.
    """
    generated = input_ids.clone()
    past_key_values = None
    prompt_len = input_ids.shape[1]

    ttft = None
    tpot_values = []

    for step in range(max_new_tokens):
        if step == 0:
            # Prefill: process all prompt tokens
            t0 = time.time()
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    past_key_values=None,
                    use_cache=True,
                )
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            ttft = t1 - t0
            past_key_values = outputs.past_key_values
        else:
            # Decode: process single token
            current_token = generated[:, -1:]
            t0 = time.time()
            with torch.no_grad():
                outputs = model(
                    input_ids=current_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            tpot_values.append(t1 - t0)
            past_key_values = outputs.past_key_values

        # Get next token (greedy)
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)

        # Compress KV cache after each step
        past_key_values = compressor.compress(past_key_values)

        # Stop if EOS
        if next_token.item() == tokenizer.eos_token_id:
            break

    new_tokens = generated.shape[1] - prompt_len
    avg_tpot = sum(tpot_values) / len(tpot_values) if tpot_values else 0.0

    return generated, ttft, avg_tpot, new_tokens


def run_evaluation(
    model_name: str = "EleutherAI/pythia-70m",
    device: str = "cuda",
    datasets: List[str] = None,
    press_methods: List[str] = None,
    max_new_tokens: int = 50,
    max_samples: int = 1,
    compression_ratio: float = 0.5,
):
    """
    Run full evaluation across datasets and compression methods.
    """
    if datasets is None:
        datasets = ["wikitext", "pg19"]
    if press_methods is None:
        press_methods = ["Dense (Baseline)", "StreamingLLM", "SnapKV", "PyramidKV"]

    print(f"Loading model: {model_name}")
    model, tokenizer = load_model_and_tokenizer(model_name, device)
    model.eval()

    num_layers = model.config.num_hidden_layers
    all_methods = get_compressor_methods(compression_ratio=compression_ratio, num_layers=num_layers)
    results = {}

    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*60}")

        if dataset_name == "wikitext":
            texts = load_wikitext(tokenizer, max_samples=max_samples, max_length=2048)
        elif dataset_name == "pg19":
            texts = load_pg19(tokenizer, max_samples=max_samples, max_length=8192)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        for method_name in press_methods:
            if method_name not in all_methods:
                print(f"Warning: {method_name} not found, skipping.")
                continue

            compressor = all_methods[method_name]
            print(f"\n  Method: {method_name}")

            # --- PPL Evaluation ---
            ppl_results = []
            for i, input_ids_raw in enumerate(texts):
                compressor.reset()
                compressor.enabled = True
                ppl_data = compute_ppl(
                    input_ids_raw, model,
                    compressor=None if method_name == "Dense (Baseline)" else compressor,
                    device=device,
                )
                ppl_results.append(ppl_data)
                print(f"    Sample {i}: PPL={ppl_data['ppl']:.4f}")

            avg_ppl = round(sum(r["ppl"] for r in ppl_results) / len(ppl_results), 4)

            # --- Speed Evaluation ---
            method_results = []
            for i, input_ids in enumerate(texts):
                input_ids = input_ids.unsqueeze(0).to(device)
                prompt_len = input_ids.shape[1]

                # Warmup
                with torch.no_grad():
                    _ = model(input_ids[:, :10])

                compressor.reset()
                compressor.enabled = True

                t_start = time.time()
                generated, ttft, avg_tpot, new_tokens = generate_with_kv_compression(
                    model, input_ids, compressor, max_new_tokens, tokenizer, device
                )
                t_end = time.time()

                total_time = t_end - t_start
                throughput = new_tokens / total_time if total_time > 0 else 0.0

                flops_per_token = count_flops_per_token(model.config, prompt_len)
                total_flops = flops_per_token * new_tokens

                sample_result = {
                    "sample_idx": i,
                    "prompt_length": prompt_len,
                    "new_tokens": new_tokens,
                    "total_time_s": round(total_time, 4),
                    "ttft_s": round(ttft, 4),
                    "tpot_s": round(avg_tpot, 4),
                    "throughput_tokens_per_s": round(throughput, 2),
                    "total_flops": round(total_flops, 2),
                    "avg_flops_per_token": round(flops_per_token, 2),
                }
                method_results.append(sample_result)

                print(f"    Sample {i}: TTFT={ttft:.4f}s, TPOT={avg_tpot:.4f}s, "
                      f"Throughput={throughput:.2f} tok/s, Tokens={new_tokens}")

            avg_result = {
                "method": method_name,
                "dataset": dataset_name,
                "num_samples": len(method_results),
                "avg_ppl": avg_ppl,
                "avg_prompt_length": sum(r["prompt_length"] for r in method_results) / len(method_results),
                "avg_ttft_s": round(sum(r["ttft_s"] for r in method_results) / len(method_results), 4),
                "avg_tpot_s": round(sum(r["tpot_s"] for r in method_results) / len(method_results), 4),
                "avg_throughput": round(sum(r["throughput_tokens_per_s"] for r in method_results) / len(method_results), 2),
                "avg_total_flops": round(sum(r["total_flops"] for r in method_results) / len(method_results), 2),
                "avg_flops_per_token": round(sum(r["avg_flops_per_token"] for r in method_results) / len(method_results), 2),
            }
            results[f"{dataset_name}/{method_name}"] = avg_result

            print(f"    Avg: PPL={avg_result['avg_ppl']:.4f}, TTFT={avg_result['avg_ttft_s']:.4f}s, "
                  f"TPOT={avg_result['avg_tpot_s']:.4f}s, "
                  f"Throughput={avg_result['avg_throughput']:.2f} tok/s")

    return results


def print_summary(results: Dict[str, Any]):
    """Print a formatted summary table of results."""
    print("\n\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for dataset_name in ["wikitext", "pg19"]:
        print(f"\n--- {dataset_name} ---")
        print(f"{'Method':<25} {'PPL':<12} {'TTFT(s)':<12} {'TPOT(s)':<12} {'Throughput':<14}")
        print("-" * 75)
        for key, r in results.items():
            if dataset_name in key:
                print(f"{r['method']:<25} {r['avg_ppl']:<12.4f} {r['avg_ttft_s']:<12.4f} "
                      f"{r['avg_tpot_s']:<12.4f} {r['avg_throughput']:<14.2f}")
