[![mvGPT: understand language models from the ground up](.github/cover.jpg)](https://mvgpt.nenuadrian.com)

# mvGPT

[![Docs](https://github.com/nenuadrian/mvGPT/actions/workflows/docs.yml/badge.svg)](https://github.com/nenuadrian/mvGPT/actions/workflows/docs.yml)

A minimum viable GPT: a small decoder-only transformer, written from scratch in PyTorch, that you
can read from one end to the other. It has 14.6 million parameters and learns to write children's
stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), in minutes on a
laptop.

It's the code of the YouTube series [Minimum Viable GPT](https://mvgpt.nenuadrian.com), which builds
it on camera, one tagged step at a time (`ep001/step-1`, ...), and then takes it through the
training pipeline of a language model. The docs are at <https://nenuadrian.github.io/mvGPT/>.

<!-- notebooks -->
## Each episode in Colab

A notebook for each episode runs its commands on its code, as the episode left it (its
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
| 9 | [LoRA fine-tuning a GPT with 2% of its weights](https://youtu.be/m5THIkAJJFk) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/mvGPT/blob/main/notebooks/ep009-lora.ipynb) |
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
<!-- /notebooks -->

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python summary.py      # the model as PyTorch sees it: modules, parameters, shapes
python data.py         # download TinyStories, build the vocabulary, store the stories as token ids
python pretrain.py 10  # pretrain for 10 minutes
python sample.py checkpoints/pretrain/model.pt "Once upon a time"
python sft.py 10       # fine-tune on instructions for 10 minutes
python sample.py checkpoints/sft/model.pt "Words: dog, ball, happy. Story:"
python evaluate.py checkpoints/pretrain/model.pt checkpoints/sft/model.pt
tensorboard --logdir runs  # the training runs, at http://localhost:6006
python plot.py runs/*      # read the runs' logs and plot them to results/
python bench.py checkpoints/sft/model.pt --device cpu  # check the KV cache and time it
python hub.py checkpoints/sft/model.pt hf/sft  # save it as a GPT-2 for transformers, and as ONNX
python app.py              # write stories in a web app, at http://127.0.0.1:7860
python explore.py checkpoints/sft/model.pt --times     # the model as a graph, in Model Explorer
python profiler.py checkpoints/sft/model.pt --device cpu   # where the time goes
python decisions.py checkpoints/sft/model.pt --device cpu  # decisions in the code, measured
python preferences.py 2000 200   # pairs of stories, the one that uses more of the words preferred
python dpo.py 10                 # learn from the pairs with DPO for 10 minutes
python ppo.py 10 0.05            # reinforcement learning with PPO, a KL weight of 0.05, for 10 minutes
python lora.py 10                # fine-tune on instructions with LoRA, 2% of the weights, for 10 minutes
python pretrain.py 10 --rope     # pretrain with rotary position embeddings, to checkpoints/pretrain-rope
python context.py checkpoints/pretrain/model.pt checkpoints/pretrain-rope/model.pt  # past the window
python attention_bench.py --device cpu   # attention by hand and flash attention: time and memory, by length
python server.py         # the model as an OpenAI-style completions API, at http://127.0.0.1:8000
python load.py           # a crowd of players against the server: tokens a second, and how long they wait
python diffusion.py mask                         # a held-out story with some of its tokens hidden
python pretrain.py 10 --rope --bpe --diffusion   # a masked diffusion model, to checkpoints/pretrain-rope-bpe-diffusion
python diffusion.py write checkpoints/pretrain-rope-bpe-diffusion/model.pt --ladder 8 16 32 64  # write by unhiding
python diffusion.py fill checkpoints/pretrain-rope-bpe-diffusion/model.pt "Once upon a time, there was a little dog named Max." "Max was never scared of the dark again."
python bits.py checkpoints/pretrain-rope-bpe/model.pt checkpoints/pretrain-rope-bpe-diffusion/model.pt  # bits per character, a bound for diffusion
python diffusion_bench.py checkpoints/pretrain-rope-bpe-diffusion/model.pt --against checkpoints/pretrain-rope-bpe/model.pt --judge checkpoints/pretrain-ddp/model.pt
python pretrain.py 5 --rope --bpe --diffusion --init checkpoints/pretrain-rope-bpe/model.pt  # from a next-token model
python grpo.py 10 0.05           # reinforcement learning with GRPO: 8 stories per instruction, no critic, for 10 minutes
python summary.py --rope --modern   # a modern block: RMSNorm, SwiGLU, QK-norm and no biases
python pretrain.py 10 --rope --modern   # pretrain with it, to checkpoints/pretrain-rope-modern
python -m pytest tests/test_block.py    # check the modern block against PyTorch and the original block
python summary.py --rope --modern --kv-heads 2   # grouped-query attention: 2 heads of keys and values, and the KV cache's size
python -m pytest tests/test_gqa.py      # check it against multi-head attention, and the cache against the whole sequence
python data.py --web 1   # FineWeb-Edu: merges learned on web pages, the held-out pages, and one file of tokens
torchrun --standalone --nproc_per_node 1 pretrain_ddp.py 470 --web --compile --block 1024 --batch 24 --accum 4  # a night on one GPU
python hellaswag.py checkpoints/pretrain-web/model.pt   # HellaSwag; gpt2 for GPT-2 small
python bits.py checkpoints/pretrain-ddp/model.pt checkpoints/pretrain-web/model.pt --web  # bits per character on web pages
python tool_data.py      # 50,000 questions for the calculator, and five held-out sets
python tool_sft.py 10    # fine-tune the web model to call it, for 10 minutes
python tool_eval.py checkpoints/tools/model.pt   # the calls, right and with the calculator off; --shots for a pretrained model
python tools.py checkpoints/tools/model.pt "What is 48213 * 907?"
python -m pytest tests/test_tools.py   # the calculator, what it refuses, and the loop
python agent_data.py     # 60,000 traces for the agent and its subagents
python agent_sft.py 30   # fine-tune the web model into all three roles, for 30 minutes
python agent_eval.py checkpoints/agent/model.pt   # held-out tasks, and subagents against one context
python agent.py checkpoints/agent/model.pt "Add up the numbers in jan.txt and feb.txt."   # in ./sandbox
python agent_app.py      # the agent in a chat, at http://127.0.0.1:7861
python -m pytest tests/test_agent.py   # the sandbox, the roles, and a subagent's context
python long.py checkpoints/pretrain-web/model.pt      # loss by position past the window: a sliding window, and four ways to stretch RoPE
python passkey.py checkpoints/pretrain-web/model.pt   # a pass key hidden in filler, by length, for each way
python long_train.py yarn 15                          # fine-tune at 4,096 tokens, stretched with yarn (or pi), for 15 minutes
python -m pytest tests/test_long.py   # each way's speeds, and a stretched model against the whole sequence
python bakeoff.py adamw 1.2e-3 2.4e-3 4.8e-3   # train the stories model 1,000 steps at each peak learning rate (or lion, sophia, muon)
python bakeoff.py muon 4.8e-3 --seed 1          # another seed; --steps 2000 for another length
python bakeoff_report.py                        # each optimizer's sweep, by learning rate
python bakeoff_report.py --best                 # each at its best: the seeds, AdamW's steps, the time and the memory
python -m pytest tests/test_optimizers.py   # ours against PyTorch's AdamW and Muon, and what each update does
python graph_data.py ../smollerGraph/data/wikidata.txt   # 30,000 questions answered by smollerGraph's sg serve, and four held-out sets
python graph_sft.py 20   # fine-tune the agent to ask it in Cypher, for 20 minutes
python graph_eval.py checkpoints/graph/model.pt   # the queries, right and with the graph off
python graph.py checkpoints/graph/model.pt "What family is the Red fox in?"
python -m pytest tests/test_graph.py   # the answers as text, the quotes, the loop, and the questions
python graph_agent_data.py ../smollerGraph/data/wikidata.txt   # the agent's tasks that ask the graph, with episode 21's (run agent_data.py first)
python graph_agent_sft.py 30   # fine-tune episode 24's model into the agent with a graph role, for 30 minutes
python graph_agent_eval.py checkpoints/graph-agent/model.pt   # the new tasks, the graph role on its own, and episode 21's tasks
python agent.py checkpoints/graph-agent/model.pt "How much heavier is the Okapi than the Baikal Seal?"
python -m pytest tests/test_agent.py tests/test_graph_agent.py   # the graph role, and each task replayed through the agent
python constrain.py checkpoints/graph-agent/model.pt "How much does the Okapi weigh?"   # the query's name a step at a time, copied from the task
python agent.py checkpoints/graph-agent/model.pt "Are the Okapi and the Giraffe in the same family?" --names task   # or --names graph --facts ...
python constrain_eval.py checkpoints/graph-agent/model.pt ../smollerGraph/data/wikidata.txt   # the graph role three ways, and the agent two
python -m pytest tests/test_constrain.py   # the tokens a name allows, the quotes, a name in bytes, and the mask
python speculative_bench.py checkpoints/graph-agent/model.pt   # a forward pass's time by its tokens, on the GPU and the CPU
python speculative.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" --draft lookup   # a pass a line
python draft_sft.py 30   # a small draft model, trained on the agent's tasks for 30 minutes
python speculative_eval.py checkpoints/graph-agent/model.pt checkpoints/draft/model.pt   # the agent's tasks with each draft
python -m pytest tests/test_speculative.py   # greedy decoding's text with each draft, lookup, the trimmed cache
python interpret.py checkpoints/graph-agent/model.pt lens "How much does the King Penguin weigh?" " <<cypher MATCH (s:Species {name: '"   # each layer's next token
python viewer.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" " <<cypher MATCH (s:Species {name: 'King Penguin'}) RETURN s.weight_g>>"   # attention.html
python interpret.py checkpoints/graph-agent/model.pt heads   # the heads that look at the name, and the graph role without them
python -m pytest tests/test_interpret.py   # the weights written out, the lens, heads off
python -m pytest tests/test_hyena.py   # the FFT against the sums, causal, the matrices, the cache
python hyena_bench.py --lengths 256 1024 4096 16384 65536   # a layer of attention and of Hyena, by length
CUDA_VISIBLE_DEVICES=1 ./hyena_runs.sh   # six small models, half an hour each: attention, Hyena, hybrid at 1,024 and 4,096
torchrun --standalone --nproc_per_node 1 pretrain_ddp.py --steps 36743 --web --compile --block 1024 --batch 24 --accum 4 --hyena   # episode 19's recipe, with Hyena
torchrun --standalone --nproc_per_node 1 pretrain_ddp.py --steps 36743 --web --compile --block 1024 --batch 24 --accum 4 --hyena --attention-layers 3 9 --name web-hybrid   # and a hybrid
python hyena_eval.py checkpoints/small-*-4096/model.pt   # loss by position, copying, pass keys, writing
python flow.py ATTENTION.pt HYENA.pt "Marie Curie was born in Warsaw. Marie Curie was born in" --layer 3 --head 2   # one output, worked
python recall.py --steps 30000 --lrs 1e-3   # multi-query associative recall, by mixer, width and pairs
python trl_grpo.py 32 matched    # GRPO with Hugging Face's TRL, with grpo.py's settings, for 32 rollouts
python trl_grpo.py 32 defaults   # and with TRL's defaults: no KL penalty, DAPO's loss, one pass, bfloat16
python -m pytest tests/test_moe.py   # each token's two experts, the sizes, the balancing loss and the bias
python pretrain.py --modern --moe 8 --steps 2000   # 8 experts, 2 per token, with the balancing loss (--balance bias or none)
python experts.py checkpoints/pretrain-modern-moe8/model.pt   # which words each expert gets, block by block
python -m pytest tests/test_mlx.py   # MLX against PyTorch: the logits, the greedy tokens, the round trip (macOS)
python mlx_bench.py checkpoints/sft/model.pt   # writing and training, MLX against PyTorch, taking turns
python mlx_pretrain.py 1250   # pretraining in MLX, saved as a PyTorch checkpoint in checkpoints/pretrain-mlx
python sae.py norms checkpoints/pretrain-web/model.pt   # the stream's length by position: the attention sink
python sae.py train checkpoints/pretrain-web/model.pt   # a sparse autoencoder on the stream after block 6, 15 minutes
python sae.py evaluate checkpoints/sae/sae.pt   # the model's loss through it, and with the average token
python sae.py show checkpoints/sae/sae.pt 1621 1767 5386   # where features fire, and the tokens they raise
python sae.py steer checkpoints/sae/sae.pt 5386 "My favourite thing to do at night is" --strength 12
python bpe_measure.py memory --pieces 6   # the tokenizer on web pages: speed, the process's peak and what malloc holds
python bpe_measure.py speed      # one thread, the best of three (also: cache, profile, threads, doubling, lengths)
./tsan.sh python bpe_measure.py threads --pieces 2   # the threads under ThreadSanitizer
python -m pytest tests/test_mojo.py   # our Mojo kernels against PyTorch: the logits, a token at a time, and the greedy tokens (macOS)
python mojo_model.py checkpoints/sft/model.pt "Once upon a time"   # a story written through our Mojo kernels on the GPU
python mojo_bench.py checkpoints/sft/model.pt   # writing: PyTorch, MLX and our Mojo kernels, taking turns
mojo run launches.mojo   # what starting a kernel on the GPU and waiting for it cost
python -m pdb pretrain.py --steps 200   # pretraining under pdb, with .pdbrc's aliases for checking a step by hand (docs/pdb.md)
```

## Docs

```bash
pip install -r requirements-docs.txt
mkdocs serve        # http://127.0.0.1:8000
```
