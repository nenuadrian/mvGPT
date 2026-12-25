# Contributing to mvGPT

Thanks for having a look! mvGPT started as the code of a YouTube series in which I (Adrian) build a small
GPT from scratch, and contributions are welcome well outside what the series covers. If you have an idea
for it, such as another architecture or a different way to train the model, I'd like to see it in here.

You'll be credited in the README and in a video, whether or not your change ends up as an episode.

## What helps

- An idea of yours for the model, its training or the way it runs. It doesn't have to suit a video. If it's
  a large one, open an [issue](https://github.com/nenuadrian/mvGPT/issues) first, where we can work out how it
  fits with the rest of the code.
- A side quest, which is an experiment that steps off the training pipeline and has its scripts in a
  folder of `side-quests/`. [Side quests](docs/side-quests.md) lists the ones that are there.
- A bug, or a place where the code and a page of the docs disagree.
- A notebook that no longer runs on Colab. Say which cell stops, and with what error.
- A result from a machine I don't have. The docs give the numbers of my runs with the command behind
  them, and the same command on another GPU or Mac tells us how far they carry over.
- An explanation that lost you. If you had to read a paragraph three times, it needs work, and an issue
  that says where you got stuck is a contribution.

A typo or a small fix can go straight to a pull request.

## Credit

Once your change is in, your name goes on the [list of contributors](README.md#contributors) with what you
did, and I thank you by name in a video of the series. Say in the pull request which name and link you'd
like me to use, or that you prefer to stay anonymous.

## Set it up

```bash
git clone https://github.com/nenuadrian/mvGPT.git
cd mvGPT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest tests
python evaluate/summary.py
```

The tests compare our code with a reference, such as PyTorch's own attention or the same model without
its cache, and skip what your machine can't run.

| Folder | What is in it |
|---|---|
| `mvgpt/` | The model, attention, tokenizers, data and sampling |
| `train/` | Pretraining, and fine-tuning with SFT, LoRA, DPO, PPO and GRPO |
| `evaluate/` | Scripts that measure a model |
| `serve/` | The web app and the completions API |
| `side-quests/` | Experiments that the pipeline doesn't import |
| `docs/` | A page per topic |

## Open the pull request

- Push your branch to your fork and open the pull request against `main`, with one change in it.
- Say how you tested it. The tests don't run on GitHub yet, which is why the output of
  `python -m pytest tests` on your machine helps, along with the machine it ran on.
- A change that claims a better loss or a faster run needs its numbers, with the command, the seed, the
  hardware and the same run without the change.
- `mvgpt/model.py` stays plain PyTorch that a newcomer can follow, even where a cleverer version would be
  shorter.
- The table of notebooks in the README and the page `docs/episodes.md` are written by a script of mine.
  Open an issue for a mistake in those.
- The tags of an episode stay as they were in its video, while your change goes on `main` after them.
- The code is under the [MIT license](LICENSE), and your contribution goes out under it too.
