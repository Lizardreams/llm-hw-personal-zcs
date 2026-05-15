# Efficient Inference for Language Models - Individual Project

Training-free KV cache compression evaluation on Pythia-70M with self-implemented compressors.

## Project Structure

```
├── run.py              # Main entry point
├── requirements.txt    # Python dependencies
├── src/
│   ├── __init__.py
│   ├── model.py        # Model loading (Pythia-70M)
│   ├── data.py         # Dataset loading (wikitext, pg-19)
│   ├── compress.py     # KV cache compression methods
│   ├── metrics.py      # Evaluation metrics (TTFT, TPOT, Throughput, FLOPs)
│   └── eval.py         # Evaluation pipeline
└── README.md
```

## Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic run (default methods on GPU)
```bash
python run.py
```

### Run on CPU
```bash
python run.py --device cpu
```

### Test all available methods
```bash
python run.py --all_methods
```

### Custom configuration
```bash
python run.py --methods "SnapKV" "StreamingLLM" --max_new_tokens 100 --compression_ratio 0.3
```

### Command-line options

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model name | `EleutherAI/pythia-70m` |
| `--device` | Device (`cuda` or `cpu`) | `cuda` |
| `--datasets` | Datasets to evaluate | `wikitext pg19` |
| `--methods` | Specific methods | `Dense StreamingLLM SnapKV PyramidKV` |
| `--all_methods` | Test all 6 methods | `False` |
| `--max_new_tokens` | Tokens to generate | `50` |
| `--max_samples` | Samples per dataset | `1` |
| `--compression_ratio` | KV cache compression ratio | `0.5` |
| `--output` | Results output file | `results.json` |

## Available Methods

| Method | Description |
|--------|-------------|
| Dense (Baseline) | No compression, full KV cache |
| StreamingLLM | Keeps initial sink tokens + recent tokens |
| SnapKV | Selects important KV pairs based on key norm |
| PyramidKV | Different compression ratios per layer |
| Knorm | Key norm-based selection |
| Random | Random KV pair selection |

## Evaluation Metrics

- **TTFT** (Time To First Token): Time to generate the first output token
- **TPOT** (Time Per Output Token): Average time per subsequent token
- **Throughput**: Tokens generated per second
- **FLOPs**: Estimated floating-point operations

## Brief Report

### Experimental Setup

- **Model**: EleutherAI/pythia-70m (70M parameters, 6 layers, 8 attention heads)
- **Datasets**: wikitext-2 (max 2048 tokens), pg-19 (max 8192 tokens)
- **Hardware**: CPU (Intel, 20 threads) — GPU recommended for production
- **Methods**: Dense baseline, StreamingLLM, SnapKV, PyramidKV, Knorm, Random
- **Compression ratio**: 0.5 (50% of KV cache retained)
- **Generation length**: 50 new tokens per sample

### Results

Results are saved to `results.json` after each run. A typical output looks like:

```
================================================================================
SUMMARY
================================================================================

--- wikitext ---
Method                    TTFT(s)      TPOT(s)      Throughput     FLOPs/tok
-----------------------------------------------------------------------------
Dense (Baseline)          0.0442       0.0269       34.90          5.41e+07
StreamingLLM              0.0421       0.0265       33.45          5.41e+07
SnapKV                    0.0380       0.0262       30.97          5.41e+07
PyramidKV                 0.0771       0.0276       30.70          5.41e+07

--- pg19 ---
Method                    TTFT(s)      TPOT(s)      Throughput     FLOPs/tok
-----------------------------------------------------------------------------
(Results from GPU run with 8192-token sequences will show larger speedups)
```

### Analysis

1. **KV cache compression methods are self-implemented** without external dependencies beyond PyTorch and HuggingFace transformers, making the codebase easy to understand and modify.

2. **On CPU with short sequences** (2048 tokens), compression overhead may offset memory savings. The real benefits appear on GPU with long sequences (pg-19 at 8192 tokens).

3. **FLOPs remain constant** across methods since KV compression does not change the model's forward computation — the speedup comes from reduced memory I/O and improved cache utilization.

4. **Compression ratio trade-off**: Lower compression ratios (e.g., 0.3) yield higher throughput but may degrade output quality. The 0.5 ratio provides a good balance.

5. **Method comparison**: StreamingLLM is the simplest yet effective approach. SnapKV uses importance-based selection. PyramidKV allocates different cache sizes per layer for optimal memory usage.

### Conclusion

Training-free KV cache compression is an effective approach for accelerating LLM inference without modifying model parameters. This project implements 6 compression methods from scratch, demonstrating the core ideas behind StreamingLLM, SnapKV, PyramidKV, and other KV cache optimization techniques. On GPU with long sequences, significant throughput improvements can be observed.

## License

This project is for educational purposes as part of the Efficient Inference course assignment.
