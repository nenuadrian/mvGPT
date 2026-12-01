import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

# Python puts this side quest's folder on its path, and this adds the repo's root, for model.py, data.py and the rest.
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))

from attention import attention_by_hand, flash_attention_pytorch
from bench import sync


def pytorch(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


METHODS = {"by-hand": attention_by_hand, "pytorch": pytorch, "flash-pytorch": flash_attention_pytorch}
if torch.cuda.is_available():
    from flash import flash_attention

    METHODS["triton"] = flash_attention

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def inputs(args, T):
    torch.manual_seed(0)
    shape = (args.batch, args.heads, T, 64)
    dtype = DTYPES[args.dtype]
    q, k, v = (torch.randn(shape, device=args.device, dtype=dtype, requires_grad=args.backward) for _ in range(3))
    return q, k, v, torch.randn(shape, device=args.device, dtype=dtype)


def run_once(fn, q, k, v, grad, backward):
    out = fn(q, k, v)
    if backward:
        # The gradients of q, k and v, as training needs them, for some gradient of the output.
        out.backward(grad)
        q.grad = k.grad = v.grad = None


def milliseconds(fn, q, k, v, grad, backward, runs):
    run_once(fn, q, k, v, grad, backward)  # a first run, to warm up (and for Triton to compile the kernels)
    times = []
    for _ in range(runs):
        sync(q.device)
        start = time.perf_counter()
        run_once(fn, q, k, v, grad, backward)
        sync(q.device)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def peak_memory(name, T, args):
    # The most memory attention takes on top of q, k and v (and its output's gradient), in bytes.
    fn = METHODS[name]
    if args.device == "cuda":
        q, k, v, grad = inputs(args, T)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run_once(fn, q, k, v, grad, args.backward)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - before
    if args.device == "cpu":
        # On the CPU, from a process of its own: the most memory it ever held, less what it held before.
        flags = ["--batch", str(args.batch), "--heads", str(args.heads), "--dtype", args.dtype] + (["--backward"] if args.backward else [])
        out = subprocess.run([sys.executable, __file__, "--device", "cpu", "--peak", name, str(T)] + flags,
                             capture_output=True, text=True, check=True)
        return int(out.stdout)
    return None  # the Mac's GPU doesn't say how much memory it held at most


def max_rss():
    # Linux gives it in kilobytes, macOS in bytes.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def what_pytorch_runs(args):
    # Which of its attentions PyTorch picks here and, on an NVIDIA GPU, the kernels it launches, from its profiler.
    q, k, v, _ = inputs(args, 1024)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if args.device == "cuda" else [])
    with torch.no_grad(), profile(activities=activities) as prof:
        pytorch(q, k, v)
        sync(q.device)
    events = prof.key_averages()
    ops = [e.key for e in events if e.key.startswith("aten::_scaled_dot_product")]
    kernels = [e.key.removeprefix("void ").split("<")[0].split("(")[0] for e in events if e.device_type == DeviceType.CUDA]
    return ops + kernels


def flops(T, args):
    # Two products of a T x T table and the 64 channels, half of it masked away: 2 x 2 x T x T x 64 / 2,
    # per head; the backward pass does five where the forward does two.
    forward = 2 * args.batch * args.heads * T * T * 64
    return forward * 3.5 if args.backward else forward


def main():
    parser = argparse.ArgumentParser(description="Time causal attention, and measure the memory it takes, by length.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--dtype", default="float32", choices=list(DTYPES))
    parser.add_argument("--backward", action="store_true", help="the backward pass too, as in training")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", help="a JSON file to write the measurements to")
    parser.add_argument("--peak", nargs=2, metavar=("METHOD", "LENGTH"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.peak:  # in a process of its own, for peak_memory
        q, k, v, grad = inputs(args, int(args.peak[1]))
        before = max_rss()
        run_once(METHODS[args.peak[0]], q, k, v, grad, args.backward)
        print(max_rss() - before)
        return

    device = torch.cuda.get_device_name() if args.device == "cuda" else args.device
    passes = "forward and backward" if args.backward else "forward"
    print(f"{args.batch} x {args.heads} heads x 64 channels, {args.dtype}, {passes}, on {device}")
    print("PyTorch's attention here:", ", ".join(what_pytorch_runs(args)))
    rows = []
    for T in args.lengths:
        print(f"{T:,} tokens")
        for name in args.methods:
            try:
                q, k, v, grad = inputs(args, T)
                ms = milliseconds(METHODS[name], q, k, v, grad, args.backward, args.runs)
                del q, k, v, grad
                memory = peak_memory(name, T, args)
            except torch.OutOfMemoryError:
                print(f"  {name:<16}out of memory", flush=True)
                rows.append({"length": T, "method": name, "oom": True})
                torch.cuda.empty_cache()
                continue
            tflops = flops(T, args) / ms / 1e9
            mb = "" if memory is None else f"{memory / 2**20:>10,.0f} MB"
            speed = f"{tflops:>8.1f} TFLOP/s" if args.device == "cuda" else ""
            print(f"  {name:<16}{ms:>10,.2f} ms{mb}{speed}", flush=True)
            rows.append({"length": T, "method": name, "ms": ms, "bytes": memory, "tflops": tflops})
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"device": device, "batch": args.batch, "heads": args.heads, "dtype": args.dtype,
                       "backward": args.backward, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
