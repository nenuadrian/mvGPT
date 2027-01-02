import os
from dataclasses import asdict

import torch

from mvgpt.model import GPT, GPTConfig
from mvgpt.tokenizer import BPETokenizer, WordTokenizer

CHECKPOINTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")
# Each training run logs to a separate folder in here, for TensorBoard.
RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


def save_checkpoint(path, model, tokenizer, **meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {"model": model.state_dict(), "config": asdict(model.config)}
    # A BPE tokenizer is saved as the merges, and a word-level one as the vocabulary.
    if isinstance(tokenizer, BPETokenizer):
        state["merges"] = tokenizer.merges
    else:
        state["vocab"] = tokenizer.id_to_token
    torch.save({**state, **meta}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    tokenizer = BPETokenizer(ckpt["merges"]) if "merges" in ckpt else WordTokenizer(ckpt["vocab"])
    return model, tokenizer, ckpt
