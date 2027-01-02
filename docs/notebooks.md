---
description: "The Colab notebooks of the episodes in order, with their videos and the pages they added."
---

# Notebooks

The episodes in order, with their videos, the pages here that they added and their notebooks. A notebook runs
the commands of that episode on a Colab GPU, with the code as it was at the end of the video, which is the
episode's `epNNN/end` tag. The episodes that ran on the GPU of a Mac are without one, since Colab has no Macs.

| | Episode | Page | Notebook |
|---|---|---|---|
| 1 | [Build a GPT from scratch in PyTorch](https://youtu.be/Vff1s2GzI_o) | [Architecture](architecture.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep001-architecture.ipynb) |
| 2 | [Pretraining a GPT from scratch in PyTorch](https://youtu.be/KA0aVTQ5Wak) | [Pretraining](pretraining.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep002-pretraining.ipynb) |
| 3 | [Fine-tuning a GPT to follow instructions with SFT](https://youtu.be/WUsVr66Bgq0) | [Supervised fine-tuning](sft.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep003-sft.ipynb) |
| 4 | [KV cache from scratch in PyTorch](https://youtu.be/JPlzOZouQxQ) | [The KV cache](kv-cache.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep004-kv-cache.ipynb) |
| 5 | [Deploy a GPT with Hugging Face, Gradio and a browser](https://youtu.be/rn72Y_9dVE0) | [Sharing and serving the model](deploy.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep005-deploy.ipynb) |
| 6 | [Profiling a GPT with PyTorch's profiler](https://youtu.be/7C0USj9KtI0) | [Profiling](profiling.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep006-profiling.ipynb) |
| 7 | [Teaching a GPT from preferences with DPO](https://youtu.be/aQ4WxQfB2S4) | [Preferences, with DPO](dpo.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep007-dpo.ipynb) |
| 8 | [Reinforcement learning for a GPT with PPO](https://youtu.be/8ewa70rUPME) | [Reinforcement learning, with PPO](ppo.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep008-ppo.ipynb) |
| 9 | [LoRA fine-tuning a GPT with 2% of the weights](https://youtu.be/m5THIkAJJFk) | [LoRA](lora.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep009-lora.ipynb) |
| 10 | [Rotary position embeddings (RoPE) from scratch](https://youtu.be/CVeEPW67Gv8) | [Rotary position embeddings](rope.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep010-rope.ipynb) |
| 11 | [A byte-level BPE tokenizer for a GPT in C++](https://youtu.be/_o0mJYWdKQQ) | [A BPE tokenizer, in C++](bpe.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep011-bpe.ipynb) |
| 12 | [Distributed training in PyTorch on 4 GPUs with DDP](https://youtu.be/5-RJVvuGZyE) | [Training on several GPUs](distributed.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep012-distributed.ipynb) |
| 13 | [Flash attention from scratch in PyTorch and Triton](https://youtu.be/HEYzYWquKos) | [Flash attention](flash-attention.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep013-flash-attention.ipynb) |
| 14 | [Batching to serve a GPT to many users at once](https://youtu.be/6XGhd_83uwU) | [Serving many at once](serving.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep014-serving.ipynb) |
| 15 | [A text diffusion GPT that writes all at once](https://youtu.be/LVWHstzgqE4) | [Text diffusion](diffusion.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep015-diffusion.ipynb) |
| 16 | [Reinforcement learning without a critic using GRPO](https://youtu.be/SoFl6r8Qz-0) | [Reinforcement learning, with GRPO](grpo.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep016-grpo.ipynb) |
| 17 | [A modern GPT block with RMSNorm, SwiGLU and QK-norm](https://youtu.be/cPiQO4AilGY) | [A modern transformer block](modern-block.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep017-modern-block.ipynb) |
| 18 | [Grouped-query attention for a smaller KV cache](https://youtu.be/SpKMenz36TM) | [Grouped-query attention](gqa.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep018-gqa.ipynb) |
| 19 | [Pretraining a GPT on the web overnight](https://youtu.be/15vafg1wdpI) | [Pretraining on the web](web.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep019-web.ipynb) |
| 20 | [LLM tool calling from scratch with a calculator](https://youtu.be/UrlqjWEuYH4) | [Tool use: a calculator](tools.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep020-tools.ipynb) |
| 21 | [AI agent from scratch, with subagents](https://youtu.be/9SYXGDioA6g) | [An agent, with subagents](agent.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep021-agent.ipynb) |
| 22 | [Long context LLM by stretching RoPE with YaRN](https://youtu.be/2C2JYv2agzo) | [A longer context](long-context.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep022-long-context.ipynb) |
| 23 | [Muon vs AdamW, Lion and Sophia in a fair race](https://youtu.be/0ysdFCrmdlU) | [Optimizers](optimizers.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep023-optimizers.ipynb) |
| 24 | [Our GPT writes Cypher to ask a graph database](https://youtu.be/NxeRk1Q8LXY) | [A graph database: smollerGraph](graph.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep024-knowledge-graph.ipynb) |
| 25 | [AI agent with a graph database and a calculator](https://youtu.be/MeQ2iTAjobQ) | [The agent asks the graph](graph-agent.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep025-graph-agent.ipynb) |
| 26 | [Structured LLM output with constrained decoding](https://youtu.be/KypK6nrP-nE) | [Constrained decoding](constrained-decoding.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep026-constrained-decoding.ipynb) |
| 27 | [Speculative decoding from scratch](https://youtu.be/gyC0YdAOlio) | [Speculative decoding](speculative-decoding.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep027-speculative-decoding.ipynb) |
| 28 | [Attention heads in our GPT, seen and tested](https://youtu.be/Lq4id0KSNWk) | [Inside the model](attention.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep028-attention.ipynb) |
| 29 | [Hyena, a GPT without attention, measured](https://youtu.be/43X5VL86mXg) | [Hyena: a GPT without attention](hyena.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep029-hyena.ipynb) |
| 30 | [GRPO in Hugging Face TRL on our own small GPT](https://youtu.be/MalYv-Ov9N0) | [GRPO, with Hugging Face's TRL](trl.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep030-trl.ipynb) |
| 31 | [Mixture of experts from scratch in PyTorch](https://youtu.be/TwfM0aXovPo) | [A mixture of experts](moe.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep031-moe.ipynb) |
| 32 | [Our GPT in Apple's MLX vs PyTorch on a Mac](https://youtu.be/jrqU-D3IeL8) | [Our GPT in MLX](mlx.md) | On a Mac |
| 33 | [Sparse autoencoder features inside our GPT](https://youtu.be/34t5PYpZ1W0) | [Features, with a sparse autoencoder](sae.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep033-sae.ipynb) |
| 34 | [Measuring and fixing our C++ BPE tokenizer](https://youtu.be/G525_7elarw) | [The tokenizer, measured and fixed](bpe-measured.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep034-tokenizer.ipynb) |
| 35 | [Our GPT's own GPU kernels in Mojo on a Mac](https://youtu.be/LRUZpmyfrlY) | [Our GPT's kernels in Mojo](mojo.md) | On a Mac |
| 36 | [Checking a GPT's math from inside the training loop with pdb](https://youtu.be/XzoNFsjZM3Q) | [Checking training with pdb](pdb.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep036-pdb.ipynb) |
| 37 | [Linear attention, a GPT that writes as an RNN](https://youtu.be/fAJqednGyHs) | [Linear attention, a GPT that writes as an RNN](linear-attention.md) | [Colab](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep037-linear-attention.ipynb) |
| 38 | [Shaders for AI training with Slang](https://youtu.be/vTTx1_4SU30) |  | On a Mac |
