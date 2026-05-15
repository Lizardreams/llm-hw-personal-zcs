"""
KV Cache compression methods implemented directly.
All methods are training-free and work by modifying the KV cache during generation.

Supported methods:
- Dense (Baseline): No compression
- StreamingLLM: Keep initial sink tokens + recent tokens
- SnapKV: Select important KV pairs based on attention scores
- PyramidKV: Different compression ratios per layer (pyramid shape)
- Random: Random KV pair selection
- Knorm: Key norm-based selection
"""

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def _to_legacy(past_key_values):
    """Convert DynamicCache or tuple to list of (key, value) tuples."""
    if isinstance(past_key_values, DynamicCache):
        pairs = []
        for layer in past_key_values.layers:
            pairs.append((layer.keys, layer.values))
        return pairs, True
    elif isinstance(past_key_values, tuple):
        return list(past_key_values), False
    else:
        return list(past_key_values), False


def _from_legacy(pairs, was_dynamic):
    """Convert list of (key, value) tuples back to original format."""
    if was_dynamic:
        cache = DynamicCache()
        for key, value in pairs:
            cache.update(key, value, layer_idx=len(cache.layers))
        return cache
    return tuple(pairs)


class KVCacheCompressor:
    """Base class for KV cache compression."""

    def __init__(self, compression_ratio: float = 0.5):
        self.compression_ratio = compression_ratio
        self.enabled = True

    def compress(self, past_key_values):
        raise NotImplementedError

    def reset(self):
        pass


class DenseCompressor(KVCacheCompressor):
    """No compression - baseline."""

    def compress(self, past_key_values):
        return past_key_values


class StreamingLLMCompressor(KVCacheCompressor):
    """
    StreamingLLM: Keep initial 'sink' tokens + most recent tokens.
    Reference: Xiao et al., "Efficient Streaming Language Models with Attention Sinks"
    """

    def __init__(self, compression_ratio: float = 0.5, num_sink_tokens: int = 4):
        super().__init__(compression_ratio)
        self.num_sink_tokens = num_sink_tokens

    def compress(self, past_key_values):
        if not self.enabled:
            return past_key_values

        pairs, was_dynamic = _to_legacy(past_key_values)
        new_past = []
        for key, value in pairs:
            seq_len = key.shape[2]
            keep_len = max(int(seq_len * self.compression_ratio), self.num_sink_tokens + 1)

            if seq_len <= keep_len:
                new_past.append((key, value))
            else:
                recent_len = keep_len - self.num_sink_tokens
                sink_keys = key[:, :, :self.num_sink_tokens, :]
                sink_values = value[:, :, :self.num_sink_tokens, :]
                recent_keys = key[:, :, -recent_len:, :]
                recent_values = value[:, :, -recent_len:, :]
                new_key = torch.cat([sink_keys, recent_keys], dim=2)
                new_value = torch.cat([sink_values, recent_values], dim=2)
                new_past.append((new_key, new_value))

        return _from_legacy(new_past, was_dynamic)


class SnapKVCompressor(KVCacheCompressor):
    """
    SnapKV: Select important KV pairs based on attention scores.
    Uses key norm as importance proxy during generation.
    Reference: Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation"
    """

    def __init__(self, compression_ratio: float = 0.5, kernel_size: int = 5):
        super().__init__(compression_ratio)
        self.kernel_size = kernel_size

    def compress(self, past_key_values):
        if not self.enabled:
            return past_key_values

        pairs, was_dynamic = _to_legacy(past_key_values)
        new_past = []
        for key, value in pairs:
            seq_len = key.shape[2]
            keep_len = max(int(seq_len * self.compression_ratio), 1)

            if seq_len <= keep_len:
                new_past.append((key, value))
            else:
                key_norms = key.norm(dim=-1).mean(dim=1).squeeze(0)

                if seq_len > self.kernel_size:
                    key_norms = F.avg_pool1d(
                        key_norms.unsqueeze(0).unsqueeze(0),
                        kernel_size=self.kernel_size,
                        stride=1,
                        padding=self.kernel_size // 2,
                    ).squeeze()

                _, top_indices = torch.topk(key_norms, keep_len, sorted=True)
                top_indices = top_indices.sort().values

                new_key = key[:, :, top_indices, :]
                new_value = value[:, :, top_indices, :]
                new_past.append((new_key, new_value))

        return _from_legacy(new_past, was_dynamic)


class PyramidKVCompressor(KVCacheCompressor):
    """
    PyramidKV: Different compression ratios per layer.
    Lower layers keep more KV pairs, higher layers keep fewer.
    Reference: Zhang et al., "PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling"
    """

    def __init__(self, compression_ratio: float = 0.5, num_layers: int = 6):
        super().__init__(compression_ratio)
        self.num_layers = num_layers

    def _get_layer_ratio(self, layer_idx: int) -> float:
        if layer_idx is None:
            return self.compression_ratio
        factor = 1.3 - 0.6 * (layer_idx / max(self.num_layers - 1, 1))
        return min(self.compression_ratio * factor, 1.0)

    def compress(self, past_key_values):
        if not self.enabled:
            return past_key_values

        pairs, was_dynamic = _to_legacy(past_key_values)
        new_past = []
        for i, (key, value) in enumerate(pairs):
            seq_len = key.shape[2]
            layer_ratio = self._get_layer_ratio(i)
            keep_len = max(int(seq_len * layer_ratio), 1)

            if seq_len <= keep_len:
                new_past.append((key, value))
            else:
                indices = torch.linspace(0, seq_len - 1, keep_len, dtype=torch.long, device=key.device)
                new_key = key[:, :, indices, :]
                new_value = value[:, :, indices, :]
                new_past.append((new_key, new_value))

        return _from_legacy(new_past, was_dynamic)


class RandomCompressor(KVCacheCompressor):
    """Random KV pair selection (baseline for comparison)."""

    def compress(self, past_key_values):
        if not self.enabled:
            return past_key_values

        pairs, was_dynamic = _to_legacy(past_key_values)
        new_past = []
        for key, value in pairs:
            seq_len = key.shape[2]
            keep_len = max(int(seq_len * self.compression_ratio), 1)

            if seq_len <= keep_len:
                new_past.append((key, value))
            else:
                indices = torch.randperm(seq_len, device=key.device)[:keep_len].sort().values
                new_key = key[:, :, indices, :]
                new_value = value[:, :, indices, :]
                new_past.append((new_key, new_value))

        return _from_legacy(new_past, was_dynamic)


class KnormCompressor(KVCacheCompressor):
    """Key norm-based selection: keep KV pairs with highest key norms."""

    def compress(self, past_key_values):
        if not self.enabled:
            return past_key_values

        pairs, was_dynamic = _to_legacy(past_key_values)
        new_past = []
        for key, value in pairs:
            seq_len = key.shape[2]
            keep_len = max(int(seq_len * self.compression_ratio), 1)

            if seq_len <= keep_len:
                new_past.append((key, value))
            else:
                key_norms = key.norm(dim=-1).mean(dim=1).squeeze(0)
                _, top_indices = torch.topk(key_norms, keep_len, sorted=True)
                top_indices = top_indices.sort().values
                new_key = key[:, :, top_indices, :]
                new_value = value[:, :, top_indices, :]
                new_past.append((new_key, new_value))

        return _from_legacy(new_past, was_dynamic)


def get_compressor_methods(compression_ratio: float = 0.5, num_layers: int = 6):
    """Returns a dictionary of available compressor methods."""
    methods = {
        "Dense (Baseline)": DenseCompressor(compression_ratio=compression_ratio),
        "StreamingLLM": StreamingLLMCompressor(compression_ratio=compression_ratio),
        "SnapKV": SnapKVCompressor(compression_ratio=compression_ratio),
        "PyramidKV": PyramidKVCompressor(compression_ratio=compression_ratio, num_layers=num_layers),
        "Random": RandomCompressor(compression_ratio=compression_ratio),
        "Knorm": KnormCompressor(compression_ratio=compression_ratio),
    }
    return methods
