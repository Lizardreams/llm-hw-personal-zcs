import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name: str = "EleutherAI/pythia-70m", device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cuda" and model.device.type != "cuda":
        model = model.to(device)
    elif device == "cpu":
        model = model.to("cpu")

    model.eval()
    return model, tokenizer
