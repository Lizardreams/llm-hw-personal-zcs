from datasets import load_dataset
from transformers import PreTrainedTokenizer


def load_wikitext(tokenizer: PreTrainedTokenizer, max_samples: int = 1, max_length: int = 2048):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = []
    for item in dataset:
        text = item["text"].strip()
        if len(text) > 0:
            tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            texts.append(tokens["input_ids"][0])
            if len(texts) >= max_samples:
                break
    return texts


def load_pg19(tokenizer: PreTrainedTokenizer, max_samples: int = 1, max_length: int = 8192):
    """Load long-context texts from wikitext-103 (as pg19 replacement)."""
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    texts = []
    for item in dataset:
        text = item["text"].strip()
        if len(text) > 0:
            tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            texts.append(tokens["input_ids"][0])
            if len(texts) >= max_samples:
                break
    return texts
