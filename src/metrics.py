import time
import torch
import numpy as np
from typing import Dict, Any, Optional


def count_flops_per_token(model_config, seq_len: int) -> float:
    """
    Estimate FLOPs per forward pass for a single token based on model config.
    Uses the standard transformer FLOPs approximation: ~2 * N_params for a forward pass.
    For more granular estimation, we approximate per-layer FLOPs.
    """
    hidden_size = model_config.hidden_size
    num_layers = model_config.num_hidden_layers
    num_heads = model_config.num_attention_heads
    head_dim = hidden_size // num_heads
    intermediate_size = model_config.intermediate_size

    flops = 0.0

    # QKV projection: 3 * hidden_size * hidden_size
    flops += 3 * hidden_size * hidden_size
    # Attention scores: Q @ K^T: seq_len * head_dim * num_heads * hidden_size
    flops += seq_len * head_dim * num_heads * hidden_size
    # Attention output projection: hidden_size * hidden_size
    flops += hidden_size * hidden_size
    # FFN: 2 * hidden_size * intermediate_size
    flops += 2 * hidden_size * intermediate_size

    flops *= num_layers
    # LM head: hidden_size * vocab_size
    flops += hidden_size * model_config.vocab_size

    return flops


def compute_metrics(
    input_ids: torch.Tensor,
    model,
    tokenizer,
    device: str = "cuda",
    max_new_tokens: int = 50,
) -> Dict[str, Any]:
    """
    Compute TTFT, TPOT, Throughput, and FLOPs for a given input.
    Returns a dict with all metrics.
    """
    input_ids = input_ids.unsqueeze(0).to(device)
    prompt_len = input_ids.shape[1]

    model.eval()
    with torch.no_grad():
        # Warmup
        _ = model.generate(
            input_ids,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        torch.cuda.synchronize() if device == "cuda" else None

        # Measure generation
        start_time = time.time()

        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=False,
        )

        torch.cuda.synchronize() if device == "cuda" else None
        end_time = time.time()

        generated_ids = outputs.sequences[0]
        new_tokens = len(generated_ids) - prompt_len
        total_time = end_time - start_time

        # TTFT: time to generate the first new token
        # We approximate TTFT as the time for the prefill phase
        # For a more precise measurement, we'd need to hook into the generate step
        ttft = total_time * (prompt_len / (prompt_len + new_tokens))

        # TPOT: average time per output token (excluding first token)
        tpot = (total_time - ttft) / max(new_tokens - 1, 1) if new_tokens > 1 else total_time

        # Throughput: tokens per second
        throughput = new_tokens / total_time if total_time > 0 else 0.0

        # FLOPs estimation
        flops_per_token = count_flops_per_token(model.config, prompt_len)
        total_flops = flops_per_token * new_tokens
        avg_flops = flops_per_token

    return {
        "prompt_length": prompt_len,
        "new_tokens": new_tokens,
        "total_time_s": round(total_time, 4),
        "ttft_s": round(ttft, 4),
        "tpot_s": round(tpot, 4),
        "throughput_tokens_per_s": round(throughput, 2),
        "total_flops": round(total_flops, 2),
        "avg_flops_per_token": round(avg_flops, 2),
    }


def compute_ppl(
    input_ids: torch.Tensor,
    model,
    compressor: Optional[object] = None,
    device: str = "cuda",
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """
    Compute Perplexity (PPL) with optional KV cache compression.
    Processes text in chunks, compressing KV cache between chunks to simulate
    the effect of compression on prediction quality.

    PPL = exp(cross_entropy_loss)

    Returns dict with ppl and avg_loss.
    """
    input_ids = input_ids.unsqueeze(0).to(device)
    seq_len = input_ids.shape[1]

    if seq_len < 2:
        return {"ppl": float("nan"), "avg_loss": float("nan")}

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    past_key_values = None

    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk = input_ids[:, start:end]

            outputs = model(
                input_ids=chunk,
                past_key_values=past_key_values,
                use_cache=True,
                labels=chunk,
            )

            loss = outputs.loss
            if loss is not None:
                chunk_tokens = end - start
                total_loss += loss.item() * chunk_tokens
                total_tokens += chunk_tokens

            past_key_values = outputs.past_key_values

            if compressor is not None:
                past_key_values = compressor.compress(past_key_values)

    if total_tokens == 0:
        return {"ppl": float("nan"), "avg_loss": float("nan")}

    avg_loss = total_loss / total_tokens
    ppl = torch.exp(torch.tensor(avg_loss)).item()

    return {
        "ppl": round(ppl, 4),
        "avg_loss": round(avg_loss, 6),
        "total_tokens": total_tokens,
    }
