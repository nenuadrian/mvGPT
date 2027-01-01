---
description: Set the project up, train a model that writes stories in about ten minutes, and find the page for the part you want to read about.
---

# Getting started

mvGPT is a small decoder-only transformer, written from scratch in PyTorch, that you can read from one end to the other.
It has about 14.6 million parameters and it's trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a dataset of short children's stories, which lets
it learn believable English in minutes on a laptop.

It's the code of a [YouTube series](https://www.youtube.com/playlist?list=PLR-9Y4UPbi8n5DURn9WMeMu3V_EJ7GD-A) that builds
it one tagged step at a time and then takes it through the training pipeline of a language model. The episodes add a page
here each, and the ones that step off the pipeline keep their code in `side-quests/`, which [Side
quests](side-quests.md) lists. Questions and ideas are welcome on [Discord](https://discord.gg/VYERpfXXru).

To talk to the model before installing it, open [the chat](try.md), which runs it in your browser.

## With a coding agent

An agent such as Claude Code or Codex can take you through the setup. Give it the prompt below, and it asks if you want
to try the model, train it or contribute, then follows `skills/mvgpt/SKILL.md`.

```text
Set up mvGPT with me from https://github.com/nenuadrian/mvGPT
and read skills/mvgpt/SKILL.md first.
```

## Run it

```bash
git clone https://github.com/nenuadrian/mvGPT
cd mvGPT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .  # mvgpt as a package, for the scripts and tests, with the C++ tokenizer

python evaluate/summary.py
python mvgpt/data.py
python train/pretrain.py 10
python mvgpt/sample.py checkpoints/pretrain/model.pt "Once upon a time"
python train/sft.py 10
python mvgpt/sample.py checkpoints/sft/model.pt "Words: dog, ball, happy. Story:"
tensorboard --logdir runs
```

`evaluate/summary.py` builds the model and prints it the way PyTorch sees it, with the modules, the parameters by layer,
the shape of the data after each layer, and a few tokens generated before training. `mvgpt/data.py` downloads
TinyStories and tokenizes it, `train/pretrain.py` trains the model for ten minutes, and `mvgpt/sample.py` writes stories
with it. `train/sft.py` then fine-tunes it to write the story an instruction asks for. Both training runs log to
TensorBoard, under `runs/`.

## The model at a glance

| Property | Value |
| --- | --- |
| Parameters | 14,585,856 |
| Vocabulary | 10,000 tokens |
| Context window | 256 tokens |
| Transformer blocks | 6 |
| Attention heads | 6 per block, 64 dimensions each |
| Embedding size | 384 |
| MLP hidden size | 1,536 (4 × 384) |
| Activation | GELU |
| Normalization | LayerNorm before each sublayer (pre-norm) |
| Positions | Learned embeddings |
| Output head | Tied to the token embeddings |

All of these come from one dataclass, `GPTConfig`, in `mvgpt/model.py`. The config fixes the shape of the tensors, which
means that a trained model loads into a GPT built with the config it was trained with. [Architecture](architecture.md)
goes through it layer by layer.

## On the Hugging Face Hub

| Model | What it has |
| --- | --- |
| [mvGPT](https://huggingface.co/nenuadrian/mvGPT) | The model in the format of transformers and for the browser, with a tag per episode that changed it, as [Sharing and serving](deploy.md) describes |
| [mvGPT-checkpoints](https://huggingface.co/nenuadrian/mvGPT-checkpoints) | The checkpoints of the episodes, which the [notebooks](notebooks.md) load |
| [nanoMMO-storyteller](https://huggingface.co/nenuadrian/nanoMMO-storyteller) | The 110M model of web text, trained further to write tales for the MMORPG [nanoMMO](https://nanommo.github.io) |

## Pages by topic

The tabs at the top have the same groups. [Notebooks](notebooks.md) lists the pages in the order the episodes added them,
with their videos.

<!-- pages -->
