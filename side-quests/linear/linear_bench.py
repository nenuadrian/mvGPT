"""Attention, Hyena and linear attention timed on the same numbers: a layer of each, forward and backward, at windows
from 1,024 tokens to 16,384, and whole models writing a token at a time after texts of up to 32,768 tokens, with what
each keeps in its cache.

    python side-quests/linear/linear_bench.py layers
    python side-quests/linear/linear_bench.py writing
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

# Python puts this side quest's folder on its path, and this adds the repo's root, for model.py and the rest.
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))

from bench import sync
from hellaswag import RESULTS
from hyena import Hyena
from linear_attention import LinearAttention
from model import GPT, CausalSelfAttention, GPTConfig, KVCache, pick_device, rotary

KINDS = {"attention": dict(mixer="attention"), "Hyena": dict(mixer="hyena"),
         "linear": dict(mixer="linear", decay="token")}


def config(kind, T, embd=384, heads=6, **more):
    return GPTConfig(block_size=T, n_embd=embd, n_head=heads, dropout=0.0, rope=True, **KINDS[kind], **more)


def timed(run, device, runs):
    run()  # a first run to warm up
    times = []
    for _ in range(runs):
        sync(device)
        start = time.perf_counter()
        run()
        sync(device)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def layers(args):
    print(f"{args.tokens:,} tokens a batch, 384 channels, forward and backward, on {args.device}")
    print(f"{'tokens':>8} {'windows':>8}" + "".join(f"{kind:>14}" for kind in KINDS))
    rows = []
    for T in args.lengths:
        batch = max(1, args.tokens // T)
        row = {"length": T, "batch": batch}
        for kind in KINDS:
            torch.manual_seed(0)
            c = config(kind, T)
            layer = {"attention": CausalSelfAttention, "Hyena": Hyena, "linear": LinearAttention}[kind](c, 0)
            layer = layer.to(args.device)
            x = torch.randn(batch, T, c.n_embd, device=args.device, requires_grad=True)
            grad = torch.randn_like(x)
            angles = rotary(0, T, c.n_embd // c.n_head, args.device)

            def run():
                y = layer(x, angles=angles) if kind == "attention" else layer(x)
                y.backward(grad)
                x.grad = None
                layer.zero_grad(set_to_none=True)

            try:
                row[kind] = timed(run, x.device, args.runs)
            except (RuntimeError, NotImplementedError) as error:
                # On the Mac's GPU, attention builds the whole table of scores, and past some size MPS can't index it.
                row[kind] = None
                row[f"{kind}_error"] = str(error).split("\n")[0]
            del layer, x, grad
            if args.device == "mps":
                torch.mps.empty_cache()
        print(f"{T:>8,} {batch:>8}" + "".join(f"{f'{row[k]:,.1f} ms' if row[k] else 'fails':>14}" for k in KINDS),
              flush=True)
        rows.append(row)
    return {"tokens": args.tokens, "device": args.device, "rows": rows}


def cache_bytes(cache):
    # What the cache holds for the text, in all its blocks: keys and values, Hyena's gated values, linear attention's
    # states, and the short filters' last two projections. Hyena's filter is left out, as in episode 29's count: it's
    # the same for any text.
    tensors = [t for t in cache.keys + cache.values if t is not None]
    tensors += [s[name] for s in cache.hyena if s is not None for name in ("z", "p")]
    tensors += [s[name] for s in cache.linear if s is not None for name in ("state", "p")]
    return sum(t.numel() * t.element_size() for t in tensors)


@torch.no_grad()
def writing(args):
    # Whole models of our small runs' size, with random weights: the time a token takes doesn't depend on what the
    # weights have learned, and random ones can be made at any length.
    # A window long enough for the longest text and the tokens written after it: Hyena's filter is as long as its
    # window, and goes no further.
    longest = max(args.contexts) + args.new
    print(f"6 blocks of 384 channels, writing {args.new} tokens after a text, on {args.device}")
    print(f"{'text':>8}" + "".join(f"{kind:>24}" for kind in KINDS))
    rows = []
    models = {}
    for kind in KINDS:
        torch.manual_seed(0)
        models[kind] = GPT(config(kind, longest, n_layer=6, vocab_size=32_768)).to(args.device).eval()
    for length in args.contexts:
        row = {"length": length}
        for kind, model in models.items():
            ids = torch.randint(256, 32_768, (1, length), device=args.device)
            cache = KVCache(model.config.n_layer)
            # The text through the cache in pieces of 2,048: in one piece, attention's scores for 32,768 tokens are
            # more numbers than MPS can index.
            for start in range(0, length, 2048):
                logits, _ = model(ids[:, start : start + 2048], cache=cache)
            times = []
            for _ in range(args.new):
                next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
                sync(ids.device)
                start = time.perf_counter()
                logits, _ = model(next_id, cache=cache)
                sync(ids.device)
                times.append((time.perf_counter() - start) * 1000)
            row[kind] = {"ms": round(statistics.median(times), 3), "bytes": cache_bytes(cache)}
            del cache
            if args.device == "mps":
                torch.mps.empty_cache()
        print(f"{length:>8,}" + "".join(f"{row[k]['ms']:>9.1f} ms {row[k]['bytes'] / 2**20:>8.1f} MB" for k in KINDS),
              flush=True)
        rows.append(row)
    return {"device": args.device, "new": args.new, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description="Attention, Hyena and linear attention, timed.")
    parser.add_argument("what", choices=["layers", "writing"])
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--tokens", type=int, default=65536, help="tokens a batch, for layers")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    parser.add_argument("--new", type=int, default=32, help="tokens written after each text, for writing")
    parser.add_argument("--out", help="a JSON file (default results/linear/<what>.json)")
    args = parser.parse_args()
    result = layers(args) if args.what == "layers" else writing(args)
    out = args.out or os.path.join(RESULTS, "linear", f"{args.what}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
