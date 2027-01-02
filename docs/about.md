---
template: essay.html
title: About
description: What mvGPT is, why I am building a language model from scratch in PyTorch on YouTube, and how the series is made.
hide:
  - navigation
  - toc
---

# About

mvGPT, a Minimum Viable GPT, is a language model being built from scratch, to understand it end to end. We define a GPT
in PyTorch and take it through the whole pipeline around it, from pretraining and fine-tuning to reinforcement learning,
evaluation and deployment. The focus is on how the blocks of parameters work together, in code you can read line by
line, without the engineering tricks a model needs at scale.

The model starts out small enough to train in about ten minutes on a laptop. It begins by writing short children's
stories, and from there we see how far it goes on a single machine and then on several, with other datasets and newer
ideas from the research along the way.

## Who it's for

It's for engineers and researchers who call language models already and want to know what goes on inside one. Some Python
and PyTorch help. The maths comes in where the code needs it, next to the lines that use it.

## The code

The code is [on GitHub](https://github.com/nenuadrian/mvGPT) under the MIT license, and the trained models are [on
Hugging Face](https://huggingface.co/nenuadrian/mvGPT). The steps of an episode are tags in the repository, which lets you
check out the code at a point in a video and run it yourself. The page of an episode lists the steps, with links to
browse the code at each one and to see what changed since the step before.

Contributions are welcome, and [the guide](https://github.com/nenuadrian/mvGPT/blob/main/CONTRIBUTING.md) says what
helps and how to send a change. After your first merged pull request, you can claim a contributor role on
[Discord](https://discord.gg/VYERpfXXru).

## Where it meets the other series

[nanoMMO](https://nanommo.github.io) is the MMORPG I'm building in another series, and the storyteller there is one of
the models here, trained further on the world of the game. [smollerGraph](https://smollergraph.github.io) is a small graph database
from a third one, which [the agent here asks for facts](graph-agent.md).

## How the series is made

The voice you hear is often generated with AI, and it's designed to sound like me. The wording follows how I speak and I
moderate all of it, with many hours going into the curriculum, which is informed by my experience and research.

The videos are built from code as well. The editor and the terminal you see are drawn from the history of the repository
and from recorded terminal sessions, while the browser pages are real captures.

## Following along

New episodes go up on [YouTube](https://www.youtube.com/playlist?list=PLR-9Y4UPbi8n5DURn9WMeMu3V_EJ7GD-A), and this site
has [a page with all of them](https://mvgpt.nenuadrian.com/episodes/) and an [RSS
feed](https://mvgpt.nenuadrian.com/rss.xml).
