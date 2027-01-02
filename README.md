# mvGPT

A minimum viable GPT: a small decoder-only transformer, written from scratch in PyTorch, that you
can read from one end to the other. It has 14.6 million parameters and learns to write children's
stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), in minutes on a
laptop.

<p align="center">
  <a href="#each-episode-in-colab">Run it in Colab</a> ·
  <a href="#run-it">Run it locally</a> ·
  <a href="#side-quests">Side quests</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="https://huggingface.co/nenuadrian/mvGPT">The model on the Hub</a> ·
  <a href="https://www.youtube.com/playlist?list=PLR-9Y4UPbi8n5DURn9WMeMu3V_EJ7GD-A">Watch the series</a> ·
  <a href="https://mvgpt.nenuadrian.com/try/">Talk to it in your browser</a> ·
  <a href="https://mvgpt.nenuadrian.com/getting-started/">Documentation</a>
</p>

<div align="center">
  <a href="https://www.youtube.com/playlist?list=PLR-9Y4UPbi8n5DURn9WMeMu3V_EJ7GD-A"><img src="https://img.shields.io/badge/YouTube-watch%20the%20series-FF0000?logo=youtube&amp;logoColor=white" alt="YouTube"></a>
  <a href="https://discord.gg/VYERpfXXru"><img src="https://img.shields.io/badge/Discord-join%20the%20chat-5865F2?logo=discord&amp;logoColor=white" alt="Join the chat on Discord"></a>
  <a href="https://huggingface.co/nenuadrian/mvGPT"><img src="https://img.shields.io/badge/Hugging%20Face-trained%20models-FFD21E?logo=huggingface&amp;logoColor=black" alt="The trained models on Hugging Face"></a>
  <a href="https://github.com/nenuadrian/mvGPT/actions/workflows/tests.yml"><img src="https://github.com/nenuadrian/mvGPT/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/nenuadrian/mvGPT/actions/workflows/website.yml"><img src="https://github.com/nenuadrian/mvGPT/actions/workflows/website.yml/badge.svg" alt="Website"></a>
</div>

<!-- notebooks -->
## Each episode in Colab

A notebook for each episode runs the commands of the video on the code, as the episode left it (the
`epNNN/end` tag), on a Colab GPU. Models from earlier episodes come from
[the Hub](https://huggingface.co/nenuadrian/mvGPT-checkpoints), the files the videos used.

| | Episode | |
|---|---|---|
| 1 | [Build a GPT from scratch in PyTorch](https://youtu.be/Vff1s2GzI_o) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep001-architecture.ipynb) |
| 2 | [Pretraining a GPT from scratch in PyTorch](https://youtu.be/KA0aVTQ5Wak) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep002-pretraining.ipynb) |
| 3 | [Fine-tuning a GPT to follow instructions with SFT](https://youtu.be/WUsVr66Bgq0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep003-sft.ipynb) |
| 4 | [KV cache from scratch in PyTorch](https://youtu.be/JPlzOZouQxQ) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep004-kv-cache.ipynb) |
| 5 | [Deploy a GPT with Hugging Face, Gradio and a browser](https://youtu.be/rn72Y_9dVE0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep005-deploy.ipynb) |
| 6 | [Profiling a GPT with PyTorch's profiler](https://youtu.be/7C0USj9KtI0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep006-profiling.ipynb) |
| 7 | [Teaching a GPT from preferences with DPO](https://youtu.be/aQ4WxQfB2S4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep007-dpo.ipynb) |
| 8 | [Reinforcement learning for a GPT with PPO](https://youtu.be/8ewa70rUPME) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep008-ppo.ipynb) |
| 9 | [LoRA fine-tuning a GPT with 2% of the weights](https://youtu.be/m5THIkAJJFk) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep009-lora.ipynb) |
| 10 | [Rotary position embeddings (RoPE) from scratch](https://youtu.be/CVeEPW67Gv8) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep010-rope.ipynb) |
| 11 | [A byte-level BPE tokenizer for a GPT in C++](https://youtu.be/_o0mJYWdKQQ) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep011-bpe.ipynb) |
| 12 | [Distributed training in PyTorch on 4 GPUs with DDP](https://youtu.be/5-RJVvuGZyE) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep012-distributed.ipynb) |
| 13 | [Flash attention from scratch in PyTorch and Triton](https://youtu.be/HEYzYWquKos) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep013-flash-attention.ipynb) |
| 14 | [Batching to serve a GPT to many users at once](https://youtu.be/6XGhd_83uwU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep014-serving.ipynb) |
| 15 | [A text diffusion GPT that writes all at once](https://youtu.be/LVWHstzgqE4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep015-diffusion.ipynb) |
| 16 | [Reinforcement learning without a critic using GRPO](https://youtu.be/SoFl6r8Qz-0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep016-grpo.ipynb) |
| 17 | [A modern GPT block with RMSNorm, SwiGLU and QK-norm](https://youtu.be/cPiQO4AilGY) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep017-modern-block.ipynb) |
| 18 | [Grouped-query attention for a smaller KV cache](https://youtu.be/SpKMenz36TM) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep018-gqa.ipynb) |
| 19 | [Pretraining a GPT on the web overnight](https://youtu.be/15vafg1wdpI) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep019-web.ipynb) |
| 20 | [LLM tool calling from scratch with a calculator](https://youtu.be/UrlqjWEuYH4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep020-tools.ipynb) |
| 21 | [AI agent from scratch, with subagents](https://youtu.be/9SYXGDioA6g) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep021-agent.ipynb) |
| 22 | [Long context LLM by stretching RoPE with YaRN](https://youtu.be/2C2JYv2agzo) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep022-long-context.ipynb) |
| 23 | [Muon vs AdamW, Lion and Sophia in a fair race](https://youtu.be/0ysdFCrmdlU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep023-optimizers.ipynb) |
| 24 | [Our GPT writes Cypher to ask a graph database](https://youtu.be/NxeRk1Q8LXY) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep024-knowledge-graph.ipynb) |
| 25 | [AI agent with a graph database and a calculator](https://youtu.be/MeQ2iTAjobQ) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep025-graph-agent.ipynb) |
| 26 | [Structured LLM output with constrained decoding](https://youtu.be/KypK6nrP-nE) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep026-constrained-decoding.ipynb) |
| 27 | [Speculative decoding from scratch](https://youtu.be/gyC0YdAOlio) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep027-speculative-decoding.ipynb) |
| 28 | [Attention heads in our GPT, seen and tested](https://youtu.be/Lq4id0KSNWk) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep028-attention.ipynb) |
| 29 | [Hyena, a GPT without attention, measured](https://youtu.be/43X5VL86mXg) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep029-hyena.ipynb) |
| 30 | [GRPO in Hugging Face TRL on our own small GPT](https://youtu.be/MalYv-Ov9N0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep030-trl.ipynb) |
| 31 | [Mixture of experts from scratch in PyTorch](https://youtu.be/TwfM0aXovPo) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep031-moe.ipynb) |
| 33 | [Sparse autoencoder features inside our GPT](https://youtu.be/34t5PYpZ1W0) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep033-sae.ipynb) |
| 34 | [Measuring and fixing our C++ BPE tokenizer](https://youtu.be/G525_7elarw) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep034-tokenizer.ipynb) |
| 36 | [Checking a GPT's math from inside the training loop with pdb](https://youtu.be/XzoNFsjZM3Q) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep036-pdb.ipynb) |
| 37 | [Linear attention, a GPT that writes as an RNN](https://youtu.be/fAJqednGyHs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep037-linear-attention.ipynb) |
<!-- /notebooks -->

## Run it

A coding agent can take you through it, whether you want to try the model, train it or contribute, once you give it
this prompt.

```text
Set up mvGPT with me from https://github.com/nenuadrian/mvGPT
and read skills/mvgpt/SKILL.md first.
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .  # mvgpt as a package, for the scripts and tests, with the C++ tokenizer

python evaluate/summary.py   # the model as PyTorch sees it: modules, parameters, shapes
python mvgpt/data.py         # download TinyStories, build the vocabulary, store the stories as token ids
python train/pretrain.py 10  # pretrain for 10 minutes
python mvgpt/sample.py checkpoints/pretrain/model.pt "Once upon a time"
python train/sft.py 10       # fine-tune on instructions for 10 minutes
python mvgpt/sample.py checkpoints/sft/model.pt "Words: dog, ball, happy. Story:"
python evaluate/evaluate.py checkpoints/pretrain/model.pt checkpoints/sft/model.pt
tensorboard --logdir runs    # the training runs, at http://localhost:6006
python mvgpt/plot.py runs/*  # read the runs' logs and plot them to results/
python evaluate/bench.py checkpoints/sft/model.pt --device cpu  # check the KV cache and time it
python mvgpt/hub.py checkpoints/sft/model.pt hf/sft  # save it as a GPT-2 for transformers, and as ONNX
python serve/app.py          # write stories in a web app, at http://127.0.0.1:7860
python train/preferences.py 2000 200  # pairs of stories, the one that uses more of the words preferred
python train/dpo.py 10                # learn from the pairs with DPO for 10 minutes
python -m pytest tests/test_dpo.py  # the loss against the formula, without prompts and padding, and what training does
python train/ppo.py 10 0.05           # reinforcement learning with PPO, a KL weight of 0.05, for 10 minutes
python train/lora.py 10               # fine-tune on instructions with LoRA, 2% of the weights, for 10 minutes
python -m pytest tests/test_lora.py  # fresh adapters, what a training step changes, and the merged model
python train/pretrain.py 10 --rope    # pretrain with rotary position embeddings, to checkpoints/pretrain-rope
python serve/server.py        # the model as an OpenAI-style completions API, at http://127.0.0.1:8000
python serve/load.py          # a crowd of players against the server: tokens a second, and how long they wait
python mvgpt/diffusion.py mask                           # a held-out story with some of the tokens hidden
python train/pretrain.py 10 --rope --bpe --diffusion     # a masked diffusion model, to checkpoints/pretrain-rope-bpe-diffusion
python mvgpt/diffusion.py write checkpoints/pretrain-rope-bpe-diffusion/model.pt --ladder 8 16 32 64  # write by unhiding
python mvgpt/diffusion.py fill checkpoints/pretrain-rope-bpe-diffusion/model.pt "Once upon a time, there was a little dog named Max." "Max was never scared of the dark again."
python evaluate/bits.py checkpoints/pretrain-rope-bpe/model.pt checkpoints/pretrain-rope-bpe-diffusion/model.pt  # bits per character, a bound for diffusion
python train/pretrain.py 5 --rope --bpe --diffusion --init checkpoints/pretrain-rope-bpe/model.pt  # from a next-token model
python train/grpo.py 10 0.05          # reinforcement learning with GRPO: 8 stories per instruction, no critic, for 10 minutes
python evaluate/summary.py --rope --modern  # a modern block: RMSNorm, SwiGLU, QK-norm and no biases
python train/pretrain.py 10 --rope --modern  # pretrain with it, to checkpoints/pretrain-rope-modern
python -m pytest tests/test_block.py         # check the modern block against PyTorch and the original block
python evaluate/summary.py --rope --modern --kv-heads 2  # grouped-query attention: 2 heads of keys and values, and the KV cache's size
python -m pytest tests/test_gqa.py           # check it against multi-head attention, and the cache against the whole sequence
python mvgpt/data.py --web 1  # FineWeb-Edu: merges learned on web pages, the held-out pages, and one file of tokens
torchrun --standalone --nproc_per_node 1 train/pretrain_ddp.py 470 --web --compile --block 1024 --batch 24 --accum 4  # a night on one GPU
python evaluate/hellaswag.py checkpoints/pretrain-web/model.pt  # HellaSwag; gpt2 for GPT-2 small
python evaluate/bits.py checkpoints/pretrain-ddp/model.pt checkpoints/pretrain-web/model.pt --web  # bits per character on web pages
python -m pytest tests/test_long.py   # each way's speeds, and a stretched model against the whole sequence
python -m pytest tests/test_hyena.py   # the FFT against the sums, causal, the matrices, the cache
torchrun --standalone --nproc_per_node 1 train/pretrain_ddp.py --steps 36743 --web --compile --block 1024 --batch 24 --accum 4 --hyena  # episode 19's recipe, with Hyena
torchrun --standalone --nproc_per_node 1 train/pretrain_ddp.py --steps 36743 --web --compile --block 1024 --batch 24 --accum 4 --hyena --attention-layers 3 9 --name web-hybrid  # and a hybrid
python -m pytest tests/test_moe.py   # each token's two experts, the sizes, the balancing loss and the bias
python train/pretrain.py --modern --moe 8 --steps 2000  # 8 experts, 2 per token, with the balancing loss (--balance bias or none)
python -m pdb train/pretrain.py --steps 200  # pretraining under pdb, with .pdbrc's aliases for checking a step by hand (docs/pdb.md)
python -m pytest tests/test_linear.py        # linear attention as a table, an RNN and in chunks, with each decay, the cache and a hybrid
python train/pretrain.py --steps 3000 --web --rope --block 1024 --batch 16 --linear --decay token --name race-token   # linear attention, with a decay from each token, on the Mac
```

Two container images on GitHub's registry run the model without Python or a clone of the repository. One is the web app
([docs](https://mvgpt.nenuadrian.com/deploy/)), and the other the completions API
([docs](https://mvgpt.nenuadrian.com/serving/)).

```bash
docker run --rm -p 7860:7860 ghcr.io/nenuadrian/mvgpt/app     # write stories, at http://localhost:7860
docker run --rm -p 8000:8000 ghcr.io/nenuadrian/mvgpt/server  # the API, at http://localhost:8000/v1/completions
```

## Side quests

Some episodes step off the training pipeline to look at one thing, such as the profiler, a longer context, an
agent, Hyena or Mojo. Their scripts are in `side-quests/`, in a folder for each, and nothing in the pipeline imports
them. Each one runs from the repository's top by path, and writes to the same `checkpoints/`, `results/` and
`runs/`. An episode's video and Colab notebook use the code at the episode's tag, where, up to episode 37, the
pipeline's files are at the root.

| Side quest | Episodes | What it does |
|---|---|---|
| [`profiling`](side-quests/profiling) | 6 | The model as a graph in Model Explorer, PyTorch's profiler, and decisions in the code, measured |
| [`long-context`](side-quests/long-context) | 10, 22 | Loss past the window, a pass key by length, and RoPE stretched four ways and fine-tuned |
| [`tokenizer`](side-quests/tokenizer) | 11, 34 | The C++ BPE tokenizer timed against Python's, then measured on web pages, and under ThreadSanitizer |
| [`flash-attention`](side-quests/flash-attention) | 13 | Attention by hand and flash attention, timed and measured by length |
| [`diffusion`](side-quests/diffusion) | 15 | The diffusion model against next-token prediction, by steps and by a judge |
| [`agents`](side-quests/agents) | 20, 21, 24–28 | A calculator, an agent with subagents, a graph database, constrained and speculative decoding, and attention heads looked at and turned off |
| [`optimizers`](side-quests/optimizers) | 23 | AdamW, Lion, Sophia and Muon from scratch, raced at their best learning rates |
| [`hyena`](side-quests/hyena) | 29, 37 | Hyena timed against attention, and measured on loss by position, copying and recall, which episode 37 runs for linear attention too |
| [`trl`](side-quests/trl) | 30 | GRPO with Hugging Face's TRL, next to ours |
| [`moe`](side-quests/moe) | 31 | Which words each expert gets |
| [`mlx`](side-quests/mlx) | 32 | Our GPT in Apple's MLX, raced against PyTorch, and pretrained in it |
| [`sae`](side-quests/sae) | 33 | A sparse autoencoder on the web model's stream, the features, and steering |
| [`mojo`](side-quests/mojo) | 35 | Our GPT's writing as Mojo kernels on a Mac's GPU, raced against PyTorch and MLX |
| [`linear`](side-quests/linear) | 37 | Linear attention timed against attention and Hyena, six small models raced on a Mac, loss past the window, copying and writing |

```bash
python side-quests/profiling/explore.py checkpoints/sft/model.pt --times     # the model as a graph, in Model Explorer
python side-quests/profiling/profiler.py checkpoints/sft/model.pt --device cpu   # where the time goes
python side-quests/profiling/decisions.py checkpoints/sft/model.pt --device cpu  # decisions in the code, measured

python side-quests/long-context/context.py checkpoints/pretrain/model.pt checkpoints/pretrain-rope/model.pt  # past the window
python side-quests/long-context/long.py checkpoints/pretrain-web/model.pt      # loss by position past the window: a sliding window, and four ways to stretch RoPE
python side-quests/long-context/passkey.py checkpoints/pretrain-web/model.pt   # a pass key hidden in filler, by length, for each way
python side-quests/long-context/long_train.py yarn 15                          # fine-tune at 4,096 tokens, stretched with yarn (or pi), for 15 minutes

python side-quests/tokenizer/bpe_measure.py memory --pieces 6   # the tokenizer on web pages: speed, the process's peak and what malloc holds
python side-quests/tokenizer/bpe_measure.py speed      # one thread, the best of three (also: cache, profile, threads, doubling, lengths)
side-quests/tokenizer/tsan.sh python side-quests/tokenizer/bpe_measure.py threads --pieces 2   # the threads under ThreadSanitizer

python side-quests/flash-attention/attention_bench.py --device cpu   # attention by hand and flash attention: time and memory, by length

python side-quests/diffusion/diffusion_bench.py checkpoints/pretrain-rope-bpe-diffusion/model.pt --against checkpoints/pretrain-rope-bpe/model.pt --judge checkpoints/pretrain-ddp/model.pt

python side-quests/agents/tool_data.py      # 50,000 questions for the calculator, and five held-out sets
python side-quests/agents/tool_sft.py 10    # fine-tune the web model to call it, for 10 minutes
python side-quests/agents/tool_eval.py checkpoints/tools/model.pt   # the calls, right and with the calculator off; --shots for a pretrained model
python side-quests/agents/tools.py checkpoints/tools/model.pt "What is 48213 * 907?"
python -m pytest side-quests/agents/test_tools.py   # the calculator, what it refuses, and the loop
python side-quests/agents/agent_data.py     # 60,000 traces for the agent and the subagents
python side-quests/agents/agent_sft.py 30   # fine-tune the web model into all three roles, for 30 minutes
python side-quests/agents/agent_eval.py checkpoints/agent/model.pt   # held-out tasks, and subagents against one context
python side-quests/agents/agent.py checkpoints/agent/model.pt "Add up the numbers in jan.txt and feb.txt."   # in ./sandbox
python side-quests/agents/agent_app.py      # the agent in a chat, at http://127.0.0.1:7861
python -m pytest side-quests/agents/test_agent.py   # the sandbox, the roles, and a subagent's context
python side-quests/agents/graph_data.py ../smollerGraph/data/wikidata.txt   # 30,000 questions answered by smollerGraph's sg serve, and four held-out sets
python side-quests/agents/graph_sft.py 20   # fine-tune the agent to ask it in Cypher, for 20 minutes
python side-quests/agents/graph_eval.py checkpoints/graph/model.pt   # the queries, right and with the graph off
python side-quests/agents/graph.py checkpoints/graph/model.pt "What family is the Red fox in?"
python -m pytest side-quests/agents/test_graph.py   # the answers as text, the quotes, the loop, and the questions
python side-quests/agents/graph_agent_data.py ../smollerGraph/data/wikidata.txt   # the agent's tasks that ask the graph, with episode 21's (run side-quests/agents/agent_data.py first)
python side-quests/agents/graph_agent_sft.py 30   # fine-tune episode 24's model into the agent with a graph role, for 30 minutes
python side-quests/agents/graph_agent_eval.py checkpoints/graph-agent/model.pt   # the new tasks, the graph role alone, and episode 21's tasks
python side-quests/agents/agent.py checkpoints/graph-agent/model.pt "How much heavier is the Okapi than the Baikal Seal?"
python -m pytest side-quests/agents/test_agent.py side-quests/agents/test_graph_agent.py   # the graph role, and each task replayed through the agent
python side-quests/agents/constrain.py checkpoints/graph-agent/model.pt "How much does the Okapi weigh?"   # the query's name a step at a time, copied from the task
python side-quests/agents/agent.py checkpoints/graph-agent/model.pt "Are the Okapi and the Giraffe in the same family?" --names task   # or --names graph --facts ...
python side-quests/agents/constrain_eval.py checkpoints/graph-agent/model.pt ../smollerGraph/data/wikidata.txt   # the graph role three ways, and the agent two
python -m pytest side-quests/agents/test_constrain.py   # the tokens a name allows, the quotes, a name in bytes, and the mask
python side-quests/agents/speculative_bench.py checkpoints/graph-agent/model.pt   # a forward pass's time by the tokens in it, on the GPU and the CPU
python side-quests/agents/speculative.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" --draft lookup   # a pass a line
python side-quests/agents/draft_sft.py 30   # a small draft model, trained on the agent's tasks for 30 minutes
python side-quests/agents/speculative_eval.py checkpoints/graph-agent/model.pt checkpoints/draft/model.pt   # the agent's tasks with each draft
python -m pytest side-quests/agents/test_speculative.py   # greedy decoding's text with each draft, lookup, the trimmed cache
python side-quests/agents/interpret.py checkpoints/graph-agent/model.pt lens "How much does the King Penguin weigh?" " <<cypher MATCH (s:Species {name: '"   # each layer's next token
python side-quests/agents/viewer.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" " <<cypher MATCH (s:Species {name: 'King Penguin'}) RETURN s.weight_g>>"   # attention.html
python side-quests/agents/interpret.py checkpoints/graph-agent/model.pt heads   # the heads that look at the name, and the graph role without them
python -m pytest side-quests/agents/test_interpret.py   # the weights written out, the lens, heads off

python side-quests/optimizers/bakeoff.py adamw 1.2e-3 2.4e-3 4.8e-3   # train the stories model 1,000 steps at each peak learning rate (or lion, sophia, muon)
python side-quests/optimizers/bakeoff.py muon 4.8e-3 --seed 1          # another seed; --steps 2000 for another length
python side-quests/optimizers/bakeoff_report.py                        # each optimizer's sweep, by learning rate
python side-quests/optimizers/bakeoff_report.py --best                 # each at the best rate: the seeds, AdamW's steps, the time and the memory
python -m pytest side-quests/optimizers/test_optimizers.py   # ours against PyTorch's AdamW and Muon, and what each update does

python side-quests/hyena/hyena_bench.py --lengths 256 1024 4096 16384 65536   # a layer of attention and of Hyena, by length
CUDA_VISIBLE_DEVICES=1 side-quests/hyena/hyena_runs.sh   # six small models, half an hour each: attention, Hyena, hybrid at 1,024 and 4,096
python side-quests/hyena/hyena_eval.py checkpoints/small-*-4096/model.pt   # loss by position, copying, pass keys, writing
python side-quests/hyena/flow.py ATTENTION.pt HYENA.pt "Marie Curie was born in Warsaw. Marie Curie was born in" --layer 3 --head 2   # one output, worked
python side-quests/hyena/recall.py --steps 30000 --lrs 1e-3   # multi-query associative recall, by mixer, width and pairs

python side-quests/trl/trl_grpo.py 32 matched    # GRPO with Hugging Face's TRL, with grpo.py's settings, for 32 rollouts
python side-quests/trl/trl_grpo.py 32 defaults   # and with TRL's defaults: no KL penalty, DAPO's loss, one pass, bfloat16

python side-quests/moe/experts.py checkpoints/pretrain-modern-moe8/model.pt   # which words each expert gets, block by block

python -m pytest side-quests/mlx/test_mlx.py   # MLX against PyTorch: the logits, the greedy tokens, the round trip (macOS)
python side-quests/mlx/mlx_bench.py checkpoints/sft/model.pt   # writing and training, MLX against PyTorch, taking turns
python side-quests/mlx/mlx_pretrain.py 1250   # pretraining in MLX, saved as a PyTorch checkpoint in checkpoints/pretrain-mlx

python side-quests/sae/sae.py norms checkpoints/pretrain-web/model.pt   # the stream's length by position: the attention sink
python side-quests/sae/sae.py train checkpoints/pretrain-web/model.pt   # a sparse autoencoder on the stream after block 6, 15 minutes
python side-quests/sae/sae.py evaluate checkpoints/sae/sae.pt   # the model's loss through it, and with the average token
python side-quests/sae/sae.py show checkpoints/sae/sae.pt 1621 1767 5386   # where features fire, and the tokens they raise
python side-quests/sae/sae.py steer checkpoints/sae/sae.pt 5386 "My favourite thing to do at night is" --strength 12

python -m pytest side-quests/mojo/test_mojo.py   # our Mojo kernels against PyTorch: the logits, a token at a time, and the greedy tokens (macOS)
python side-quests/mojo/mojo_model.py checkpoints/sft/model.pt "Once upon a time"   # a story written through our Mojo kernels on the GPU
python side-quests/mojo/mojo_bench.py checkpoints/sft/model.pt   # writing: PyTorch, MLX and our Mojo kernels, taking turns
mojo run side-quests/mojo/launches.mojo   # what starting a kernel on the GPU and waiting for it cost
side-quests/linear/linear_runs.sh   # six small models on the Mac, an hour or so each: attention, linear attention with each decay, a hybrid, Hyena
python side-quests/linear/linear_bench.py layers    # a layer of each kind, forward and backward, by window, and where attention fails on MPS
python side-quests/linear/linear_bench.py writing   # milliseconds a token and the cache, after texts of up to 32,768 tokens
python side-quests/linear/linear_eval.py checkpoints/race-*/model.pt   # loss by position past the window, and copying
python side-quests/hyena/recall.py --mixers attention linear linear-token linear-hybrid --widths 64 --steps 30000 --lrs 1e-3 3e-3   # recall from a state of fixed size
```

## Contributing

Contributions are welcome, including ideas that have little to do with the YouTube series. I credit them
here and in a video, whether or not they end up as an episode. [CONTRIBUTING.md](CONTRIBUTING.md) says how to
set the code up and send a change.

### Contributors

- [Beehtrix](https://github.com/Beehtrix), [pull requests](https://github.com/nenuadrian/mvGPT/pulls?q=is%3Apr+author%3ABeehtrix)
- [Divya Bharti](https://github.com/divya234-hue), [pull requests](https://github.com/nenuadrian/mvGPT/pulls?q=is%3Apr+author%3Adivya234-hue)
- [moaedsamer](https://github.com/moaedsamer), [pull requests](https://github.com/nenuadrian/mvGPT/pulls?q=is%3Apr+author%3Amoaedsamer)
- [Mohamed Bouhamed](https://github.com/mohamedbouhamed), [pull requests](https://github.com/nenuadrian/mvGPT/pulls?q=is%3Apr+author%3Amohamedbouhamed)
- [nenuadrian](https://github.com/nenuadrian), [pull requests](https://github.com/nenuadrian/mvGPT/pulls?q=is%3Apr+author%3Anenuadrian)

## Docs

```bash
pip install -r requirements-docs.txt
mkdocs serve        # http://127.0.0.1:8000
```
