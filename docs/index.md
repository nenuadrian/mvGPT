---
template: home.html
title: mvGPT, a small GPT built from scratch in PyTorch
description: Learn how a language model works, from the ground up, in a small GPT written from scratch in PyTorch and taken from pretraining to reinforcement learning and serving.
hide:
  - navigation
  - toc
# The words in the middle take the colors of the name.
pitch: ["Understand language models", "from the ground up", ", without skipping on debugging, profiling and deployment."]
badges:
  - label: Tests
    image: https://img.shields.io/github/actions/workflow/status/nenuadrian/mvGPT/tests.yml?branch=main&label=tests&labelColor=15181c&style=flat-square
    url: https://github.com/nenuadrian/mvGPT/actions/workflows/tests.yml
  - label: Discord
    image: https://img.shields.io/badge/join%20the%20chat-5865F2?logo=discord&logoColor=white&label=Discord&labelColor=15181c&style=flat-square
    url: https://discord.gg/VYERpfXXru
  - label: The trained models on Hugging Face
    image: https://img.shields.io/badge/trained%20models-FFD21E?logo=huggingface&label=Hugging%20Face&labelColor=15181c&style=flat-square
    url: https://huggingface.co/nenuadrian/mvGPT
  - label: GitHub stars
    image: https://img.shields.io/github/stars/nenuadrian/mvGPT?logo=github&label=stars&labelColor=15181c&color=a8e6ed&style=flat-square
    url: https://github.com/nenuadrian/mvGPT
actions:
  - label: Try it in your browser
    page: try.md
  - label: Get started
    page: getting-started.md
  - label: Watch the series
    url: https://www.youtube.com/playlist?list=PLR-9Y4UPbi8n5DURn9WMeMu3V_EJ7GD-A
# The panel under the buttons, a tab for each way to start, with a line to copy or an address to open.
start:
  - name: Agent
    copy: Set up mvGPT with me from https://github.com/nenuadrian/mvGPT and read skills/mvgpt/SKILL.md first.
    note: A coding agent that gets this helps you try the model, train one or contribute.
    more: { label: What it follows, page: getting-started.md, anchor: with-a-coding-agent }
  - name: Browser
    open: https://mvgpt.nenuadrian.com/try/
    note: The model writes children's stories on your machine, after a download of about 15 MB.
    more: { label: How it runs there, page: deploy.md, anchor: in-the-browser-with-transformersjs }
  - name: Source
    copy: git clone https://github.com/nenuadrian/mvGPT
    note: It trains in minutes on a Mac with Apple silicon or an NVIDIA GPU.
    more: { label: Run it, page: getting-started.md, anchor: run-it }
  - name: Docker
    copy: docker run --rm -p 7860:7860 ghcr.io/nenuadrian/mvgpt/app
    note: The web app, on port 7860 of your machine.
    more: { label: "On a server, with Docker", page: deploy.md, anchor: on-a-server-with-docker }
# The stories the chat opens on, which the two models wrote, unedited.
saved:
  sft:
    text: "A dog makes a new friend at the park."
    story: "Once there was a dog who lived in the park. The dog loved to play on the swings and slide. One day, the dog went to the park. The dog saw a new friend on the slide. The dog wanted to play with the dog. The dog went to the dog and said, \"Hi, dog! Hello! My name is Max.\" The dog was happy to be. They played together and had lots of fun. The dog used his own paws to swing the slide. The dog was happy to talk to the dog. They played on the slide and had a lot of fun together."
    tokens: 123
  big:
    text: "Once upon a time, a little fox"
    story: " named Hoppy lived in a big forest. Hoppy loved to hop around and play with his friends. One day, while he was hopping, he met a big bear named Benny.\nBenny said, \"Hi, Hoppy! I am envious of your hopping moves. Can you teach me how to hop like you?\" Hoppy smiled and said, \"Yes, Benny! I would love to teach you how to hop like me.\"\nHoppy and Benny spent the day hopping and playing together. They had so much fun and became the best of friends. From that day on, they hopped and played together in the big forest every day."
    tokens: 128
# Frames of the episodes, in docs/assets/screens, which scripts/screens.py in the series' repository takes.
screens:
  - { image: king-penguin, episode: ep028-attention, caption: "The attention heads as the model copies King Penguin into a query, above the guess of each layer" }
  - { image: agent-graph, episode: ep025-graph-agent, caption: "The agent asks a graph database for two weights and a calculator for the difference" }
  - { image: model-explorer, episode: ep006-profiling, caption: "The operations of the MLP in Model Explorer, with the erf of GELU picked out" }
  - { image: red-fox, episode: ep024-knowledge-graph, caption: "The path from the red fox up to the mammals, in the graph that the model asks in Cypher" }
  - { image: in-the-browser, episode: ep005-deploy, caption: "A story that the model wrote in a browser tab, 127 tokens in 0.4 seconds" }
  - { image: okapi, episode: ep028-attention, caption: "The same heads on the okapi, whose name the model copies wrong" }
  - { image: samples, episode: ep003-sft, caption: "The stories that a fine-tuning run wrote along the way, in TensorBoard" }
  - { image: subagents, episode: ep021-agent, caption: "The agent hands three files to subagents, and their sum to another" }
  - { image: milliseconds, episode: ep006-profiling, caption: "The time that the operations of the model take, drawn on the graph" }
  - { image: pangolins, episode: ep024-knowledge-graph, caption: "The critically endangered pangolins, found with a Cypher query" }
  - { image: web-app, episode: ep005-deploy, caption: "The web app made with Gradio, with a story about a rabbit, a carrot and sharing" }
  - { image: loss, episode: ep003-sft, caption: "The loss of a fine-tuning run, on the training batches and in validation" }
paths:
  - title: I want to try it
    summary: Ask the model for a story, in your browser or on your machine.
    links:
      - label: Talk to it in your browser
        page: try.md
      - label: Open a notebook in Colab
        page: notebooks.md
      - label: Load it from Hugging Face
        page: deploy.md
        anchor: the-hugging-face-format
      - label: Run the web app
        page: deploy.md
        anchor: a-web-app-with-gradio
  - title: I want to understand it
    summary: Follow a prompt through the layers, and see what they learn.
    links:
      - label: Read the architecture
        page: architecture.md
      - label: Look inside the attention heads
        page: attention.md
      - label: Check a training step by hand
        page: pdb.md
      - label: See how a tokenizer works
        page: bpe.md
  - title: I want to train one
    summary: Take a model from random weights to stories in ten minutes.
    links:
      - label: Get started
        page: getting-started.md
        anchor: run-it
      - label: Pretrain it
        page: pretraining.md
      - label: Teach it to follow instructions
        page: sft.md
      - label: Train on several GPUs
        page: distributed.md
  - title: I want to contribute
    summary: Pick a task, change the code and run the tests that CI runs.
    links:
      - label: How to contribute
        url: https://github.com/nenuadrian/mvGPT/blob/main/CONTRIBUTING.md
      - label: Tasks for a start
        url: https://github.com/nenuadrian/mvGPT/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22
      - label: Add a side quest
        page: side-quests.md
      - label: Ask on Discord
        url: https://discord.gg/VYERpfXXru
diagram: pipeline
# The website puts the newest three in their place (compose.py in nenuadrian/mvgpt-site).
episodes:
  - id: ep036-pdb
    title: Checking a GPT's math from inside the training loop with pdb
  - id: ep035-mojo
    title: Our GPT's own GPU kernels in Mojo on a Mac
  - id: ep034-tokenizer
    title: Measuring and fixing our C++ BPE tokenizer
---

mvGPT is a GPT being built [from scratch in PyTorch](architecture.md), then taken through the training pipeline of a
language model, from [pretraining](pretraining.md) to [reinforcement learning](grpo.md), with the [evaluation and
metrics](tracking.md) that show what it learned. It's deployed for [you to talk to](try.md).
