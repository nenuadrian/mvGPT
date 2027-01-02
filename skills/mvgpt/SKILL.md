---
name: mvgpt
description: Try mvGPT, train a small GPT on your machine, or change the code and send a pull request. Use when someone wants to run, train, fine-tune, learn from or contribute to mvGPT, the minimum viable GPT in PyTorch at github.com/nenuadrian/mvGPT.
---

# mvGPT

mvGPT is a small GPT written from scratch in PyTorch, which learns to write stories for children on a laptop. This guide
takes a person who is new to it to one of three places. If they haven't said which one they want, ask them first.

| They want to | Follow |
|---|---|
| Try the trained model | [Try it](#try-it) |
| Train one, and learn how it works | [Train it](#train-it) |
| Change it | [Contribute](#contribute) |

The links lead to files of the repository. Without a clone, read them at
`https://raw.githubusercontent.com/nenuadrian/mvGPT/main/<path>`. The docs have the commands and stay up to date with
the code, which is why this guide links to them in place of a copy.

## Working with the person

- Ask before you install a package outside of the virtual environment, run something with `sudo`, or write outside of
  the folder you work in.
- Say how long a step takes and what it downloads before you start it. The packages take a few gigabytes, and the
  stories up to 320 MB. A training script takes the minutes you give it, and keeps the machine busy during them.
- Ask before you rent a GPU, download the web data (`--web`) or upload a model.
- Ask before you post on GitHub in their name, which includes a comment, a fork, an issue and a pull request.
- Report what you saw a command print, and give a loss or a speed with the machine it came from.
- Be plain about what it is. The model has 14.6 million parameters and writes short stories. It doesn't answer
  questions.

## Try it

The quickest way is [the model in a browser](https://mvgpt.nenuadrian.com/try/), which downloads about 15 MB and runs on
their machine. The person types a summary, such as "A dog makes a new friend at the park.", presses Write, and gets a
short story.

With Docker running, this serves the app at http://localhost:7860. The image is about 400 MB to download, and the app
then fetches the model.

```bash
docker run --rm -p 7860:7860 ghcr.io/nenuadrian/mvgpt/app
```

The [notebooks](../../notebooks/) run the episodes of the video series on a GPU of Google Colab, without an install.
The table in the [README](../../README.md#each-episode-in-colab) opens them.

## Train it

1. Look at the machine first. An NVIDIA GPU or a Mac with Apple silicon trains the model in minutes, while a CPU takes
   much longer. Without either, offer the notebooks. An Intel Mac can't install the requirements.
2. Clone the repository, and set it up in a virtual environment with the commands of
   [AGENTS.md](../../AGENTS.md#set-up-test-and-check). It takes Python 3.12, 3.13 or 3.14, since ONNX Runtime has no
   build for 3.15 yet.
3. Run `python evaluate/summary.py` and the tests, to know that the setup works before the download.
4. Follow [Run it](../../docs/getting-started.md#run-it) from `python mvgpt/data.py` on. It prepares the data, pretrains for ten
   minutes, writes a story, and then fine-tunes the model on instructions. Keep the names of the folders as they are,
   because the fine-tuning loads the model from `checkpoints/pretrain/`.
5. Show the person the samples and the loss during the run, with [TensorBoard](../../docs/tracking.md) or from the
   output. It worked if the validation loss fell and `mvgpt/sample.py` writes a story in English.

To explain a part, read the page about it in [the docs](../../docs/getting-started.md#pages-by-topic) and the code with the person, in place of an
answer from memory. The code differs from other GPTs in places.

## Contribute

1. Clone the repository, set it up as above, and read [AGENTS.md](../../AGENTS.md) and
   [CONTRIBUTING.md](../../CONTRIBUTING.md), which lists what helps.
2. Ask what they would like to change. An idea of theirs is welcome, whether or not it fits the video series, and a
   large one starts with an issue. Look at [the open issues](https://github.com/nenuadrian/mvGPT/issues) and
   [pull requests](https://github.com/nenuadrian/mvGPT/pulls) for the same idea.
3. Decide with them where it goes. An experiment is a folder in `side-quests/`, and a variant of the model is an option
   that is off by default.
4. Work on a branch from `main`, with one change in it, a test, and the page of the docs that describes it.
5. A claim about loss or speed needs both runs, with and without the change, at the same seed and number of steps.
6. Go through the change with the person. They know it and can answer questions about it before it goes to review.
7. Run the tests, and the strict build of the docs if a page changed. Ask which name and link they would like to be
   credited with.
8. Fork the repository, push the branch to the fork, and show the person the text of the pull request, with the output
   of the tests and the machine. Open it once they agree. It is done when the pull request is open, and a maintainer
   answers there.
