---
description: "The episodes that step off the pipeline to look at one thing, with the folders that hold their code."
---

# Side quests

Most episodes add to one pipeline. The model, tokenizers, data and sampling are the package in `mvgpt/`, and the
scripts are in `train/` for pretraining and fine-tuning with SFT, LoRA, DPO, PPO and GRPO, in `evaluate/` for
measuring models, and in `serve/` for the app and the server. Some episodes step off it to look at one thing, such as
the profiler, a longer context, an agent, Hyena or Mojo. Their scripts are in `side-quests/`, in a folder for each,
and nothing in the pipeline imports them.

| Folder | Episodes | Pages | Files |
| --- | --- | --- | --- |
| `profiling/` | 6 | [Profiling](profiling.md) | `explore.py`, `profiler.py`, `decisions.py` |
| `long-context/` | 10, 22 | [Rotary position embeddings](rope.md), [A longer context](long-context.md) | `context.py`, `long.py`, `passkey.py`, `long_train.py` |
| `tokenizer/` | 11, 34 | [A BPE tokenizer, in C++](bpe.md), [The tokenizer, measured and fixed](bpe-measured.md) | `bpe_bench.py`, `bpe_measure.py`, `tsan.sh` |
| `flash-attention/` | 13 | [Flash attention](flash-attention.md) | `attention_bench.py` |
| `diffusion/` | 15 | [Text diffusion](diffusion.md) | `diffusion_bench.py` |
| `agents/` | 20, 21, 24 to 28 | [Tool use](tools.md), [An agent](agent.md), [A graph database](graph.md), [The agent asks the graph](graph-agent.md), [Constrained decoding](constrained-decoding.md), [Speculative decoding](speculative-decoding.md), [Inside the model](attention.md) | `tools.py`, `agent.py`, `graph.py`, `constrain.py`, `speculative.py`, `interpret.py`, `viewer.py` and their data, training and evaluation scripts |
| `optimizers/` | 23 | [Optimizers](optimizers.md) | `optimizers.py`, `bakeoff.py`, `bakeoff_report.py` |
| `hyena/` | 29 | [A GPT without attention](hyena.md) | `hyena_bench.py`, `hyena_runs.sh`, `hyena_eval.py`, `flow.py`, `recall.py` |
| `trl/` | 30 | [GRPO, with Hugging Face's TRL](trl.md) | `trl_grpo.py` |
| `moe/` | 31 | [A mixture of experts](moe.md) | `experts.py`, `moe_bench.py` |
| `mlx/` | 32 | [Our GPT in MLX](mlx.md) | `mlx_model.py`, `mlx_bench.py`, `mlx_pretrain.py` |
| `sae/` | 33 | [Features, with a sparse autoencoder](sae.md) | `sae.py` |
| `mojo/` | 35 | [Our GPT's kernels in Mojo](mojo.md) | `kernels.mojo`, `mojo_model.py`, `mojo_bench.py`, `launches.mojo` |
| `linear/` | 37 | [Linear attention](linear-attention.md) | `linear_bench.py`, `linear_eval.py`, `linear_runs.sh` |

A side quest's tests are in the same folder, next to what they test.

## Running one

A side quest runs from the root of the repository, by path, and writes to the same `checkpoints/`, `results/`
and `runs/` as everything else.

```bash
python side-quests/hyena/hyena_bench.py --lengths 256 1024 4096
python -m pytest side-quests/agents       # one side quest's tests
python -m pytest tests side-quests        # all the tests
```

Python puts the folder of the script it runs on the import path, so the files of a side quest import each other by their
names. They import the pipeline as the package that `pip install -e .` installs, such as `from mvgpt.model import
GPT` or `from mvgpt.evaluate.hellaswag import RESULTS`. Three of them use another side quest's files, and add that
folder to the path. `hyena/hyena_eval.py` uses `long.py` and `passkey.py` from `long-context/`, `hyena/flow.py` uses
`interpret.py` from `agents/`, and `mojo/mojo_bench.py` uses the race and the model from `mlx/`.

## What's in the pipeline

Some files from these episodes are in the pipeline, as the rest of it imports them. `mvgpt/model.py` builds Hyena's
blocks from `mvgpt/hyena.py`, `train/pretrain.py` trains a diffusion model with `mvgpt/diffusion.py`, and
`train/pretrain_ddp.py` can attend with `mvgpt/attention.py` or `mvgpt/flash.py`. `evaluate/bench.py`,
`evaluate/hellaswag.py` and `evaluate/bits.py` time and evaluate models for many scripts. Their tests stay in
`tests/`.

An episode's video and the Colab notebook use the code at the episode's tag (`ep029/end`, for example). Up to episode
37, the pipeline's files are at the root there, so the commands there are the ones the video runs.
