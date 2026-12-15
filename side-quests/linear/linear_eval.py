"""The small models side by side: loss by position on held-out pages four windows long, which goes past the window they
were trained on, and copying random tokens inside the window.

    python side-quests/linear/linear_eval.py checkpoints/race-*/model.pt
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Python puts this side quest's folder on its path, and this adds the repo's root, for mvgpt/model.py, mvgpt/data.py and the rest,
# and episode 22's long.py and episode 29's hyena_eval.py.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "side-quests" / "long-context"))
sys.path.insert(1, str(ROOT / "side-quests" / "hyena"))

from mvgpt.checkpoint import load_checkpoint
from mvgpt.evaluate.hellaswag import RESULTS
from hyena_eval import copying
from long import full_losses, long_pages
from mvgpt.model import pick_device

BINS = 16  # each page's positions in this many groups


def kind(model):
    c = model.config
    name = {"attention": "attention", "hyena": "Hyena", "linear": f"linear, decay {c.decay}"}[c.mixer]
    return name + (f", attention in blocks {list(c.attention_layers)}" if c.attention_layers else "")


@torch.no_grad()
def past_the_window(model, tokenizer, device, pages, factor):
    # Each token of held-out pages factor windows long predicted from all the tokens before it on the page, in one
    # pass, averaged by position. Attention's rotations go on past the window, as in episode 22, untrained; linear
    # attention's state goes on as it does inside it.
    W = model.config.block_size
    losses = torch.stack([full_losses(model, ids) for ids in long_pages(tokenizer, factor * W, pages, device)])
    bins = losses.view(len(losses), BINS, -1).mean(dim=(0, 2))
    inside = losses[:, :W].mean().item()
    return {"inside": round(inside, 4), "past": round(losses[:, W:].mean().item(), 4),
            "bins": [round(x, 4) for x in bins.tolist()], "bin": factor * W // BINS}


def main():
    parser = argparse.ArgumentParser(description="Loss by position past the window, and copying, for each model.")
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--pages", type=int, default=64)
    parser.add_argument("--factor", type=int, default=4, help="pages this many windows long")
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--out", default=os.path.join(RESULTS, "linear", "eval.json"))
    args = parser.parse_args()

    results = {}
    for path in args.checkpoints:
        model, tokenizer, _ = load_checkpoint(path, args.device)
        model.eval()
        name = os.path.basename(os.path.dirname(path))
        r = {"kind": kind(model), "window": model.config.block_size, "params": model.num_params()}
        print(f"{name}: {r['kind']}, {r['params']:,} parameters", flush=True)
        r["long"] = past_the_window(model, tokenizer, args.device, args.pages, args.factor)
        L = r["long"]
        print(f"  pages of {args.factor * r['window']:,} tokens: loss {L['inside']:.3f} in the window, "
              f"{L['past']:.3f} past it", flush=True)
        r["copy"] = copying(model, tokenizer, args.device)
        c = r["copy"]
        print(f"  {c['tokens']:,} random tokens twice: loss {c['first']:.2f} the first time, {c['second']:.2f} "
              f"the second, {c['copied']:.0%} copied", flush=True)
        results[name] = r
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
