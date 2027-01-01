# Guide for coding agents

mvGPT is a small GPT written from scratch in PyTorch, with the training pipeline of a language model around it, from
pretraining to reinforcement learning and serving. The code is meant to be read, by people who are learning how a
language model works.

This page has the commands, the rules of the codebase and its known pitfalls. The full guides are in
[docs/](docs/getting-started.md), and [CONTRIBUTING.md](CONTRIBUTING.md) says what helps and how to send a change.
[skills/mvgpt/SKILL.md](skills/mvgpt/SKILL.md) is for helping a person who is new to try the model, train it or
contribute.

## Set up, test and check

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Python 3.12 to 3.14, and 3.12 in the Docker images
pip install -r requirements.txt
pip install -e .                                    # the package mvgpt, with its tokenizer in C++
python evaluate/summary.py                          # the model with its layers and shapes, without training
python -m pytest tests/test_attention.py            # the tests of a file
python -m pytest tests                              # the tests of the pipeline
python -m pytest side-quests/agents                 # the tests of a side quest
pip install -r requirements-docs.txt && mkdocs build --strict   # the docs, which fail on a broken link
```

- The tests take seconds and need neither data nor a trained model. They skip what a machine can't run, such as Triton
  without an NVIDIA GPU.
- `.github/workflows/tests.yml` runs the tests and the strict build of the docs on each pull request, on Linux with a
  CPU. It skips MLX and Mojo, and it can't see a problem that shows on a Mac or an NVIDIA GPU alone. Run the tests
  before the pull request too, and give their output and the machine in it.
- With `TRITON_INTERPRET=1` and `pip install triton`, `tests/test_flash.py` runs on a CPU under Linux.

Training needs data first. The commands run from the root of the repository.

```bash
python mvgpt/data.py                        # downloads up to 320 MB of TinyStories into data/ and tokenizes it
python train/pretrain.py 10                 # pretrains for 10 minutes, into checkpoints/pretrain/
python train/pretrain.py --steps 200 --name try    # 200 steps, into checkpoints/try/
python mvgpt/sample.py checkpoints/pretrain/model.pt "Once upon a time"
```

## Where to start

| Change | Code | Guide |
|---|---|---|
| The model | `mvgpt/model.py`, with attention, Hyena and linear attention in files beside it | [Architecture](docs/architecture.md) |
| The tokenizers | `mvgpt/tokenizer.py`, `bpe/bpe.cpp` | [A BPE tokenizer, in C++](docs/bpe.md) |
| Pretraining | `train/pretrain.py`, and `train/pretrain_ddp.py` for several GPUs | [Pretraining](docs/pretraining.md), [Training on several GPUs](docs/distributed.md) |
| Fine-tuning and reinforcement learning | `train/sft.py`, `lora.py`, `dpo.py`, `ppo.py` and `grpo.py` | [SFT](docs/sft.md), [GRPO](docs/grpo.md) and the pages beside them |
| Measuring a model | `evaluate/` | [Pretraining](docs/pretraining.md) |
| The app and the API | `serve/app.py`, `serve/server.py` | [Sharing and serving](docs/deploy.md), [Serving many at once](docs/serving.md) |
| An experiment | A folder in `side-quests/` | [Side quests](docs/side-quests.md) |

## Architecture

- `mvgpt/model.py` stays plain PyTorch that a newcomer can follow, even where a cleverer version would be shorter.
- A variant of the model is a field of `GPTConfig` whose default keeps the model as it was. A checkpoint saves its
  config and is loaded with `GPTConfig(**config)`, which means that renaming or removing a field breaks saved models.
- The pipeline doesn't import from `side-quests/`. A side quest imports the pipeline, and keeps its tests in its folder.
- A change that adds a technique comes with a test against a reference, such as the implementation in PyTorch, or the
  same model without its cache.
- A claim of a better loss or a faster run comes with the command, the seed, the hardware and the same run without the
  change.

## Known pitfalls

- The first argument of the training scripts is minutes, and that of `train/preferences.py` a number of prompts. In
  `train/pretrain.py` the learning rate follows the time as well, and two runs on machines of different speeds differ.
  Use its `--steps` to compare two versions.
- `train/pretrain.py` writes into `checkpoints/pretrain/`, with some of its options in the name of the folder, and
  replaces the model of an earlier run there. `--linear`, `--web`, `--block` and `--batch` aren't in the name. Give an
  experiment a folder with `--name`.
- The scripts after it load a fixed path. `train/sft.py` and `train/lora.py` start from `checkpoints/pretrain/model.pt`,
  while DPO, PPO and GRPO start from `checkpoints/sft/model.pt`. They don't see a run with another `--name`.
- `train/pretrain.py` reads its options from `sys.argv` and ignores a misspelled one.
- The scripts import the installed package. An import of `mvgpt` that fails means that `pip install -e .` is missing.
- After a change to `bpe/bpe.cpp`, run `python setup.py build_ext --inplace`, or Python keeps the old tokenizer.
- Token ids are stored in 16 bits, which limits a vocabulary to 65,536 tokens.
- The device is picked in the order CUDA, MPS, CPU. Numbers from a Mac and from an NVIDIA GPU differ in the last digits,
  and a test compares with a tolerance.
- `python mvgpt/data.py --web N` downloads N + 1 files of about 2 GB each, where the last one is for validation.
  Training on them takes a night on a rented GPU.
- The container images copy `mvgpt/__init__.py`, `mvgpt/tokenizer.py` and `mvgpt/sampling.py` from the package. An import
  of another module in `serve/app.py` or `serve/server.py` breaks them.
- The line numbers in `.pdbrc` and `docs/pdb.md` are those of the tag of their episode, and the code has moved since.
  Look up the line that the comment describes, and give pdb the number alone (`b 154`) for the script it runs.
- `side-quests/mojo` doesn't compile with Mojo 1.3, which stops `python -m pytest tests side-quests` on a Mac. Run the
  folders of the other side quests by name there.
- An Intel Mac can't install `requirements.txt`, since MAX has no build for it.
- `data/`, `checkpoints/`, `results/` and `runs/` stay out of git.

## Docs

- The page in `docs/` that describes a behavior changes in the same pull request. A new page goes into the navigation in
  `mkdocs.yml`, with a `description` in its front matter for the list of pages on `docs/getting-started.md`.
- The table of notebooks in the README, `docs/notebooks.md` and `notebooks/` are written by a script outside of this
  repository. Open an issue for a mistake in those.
- The website, https://mvgpt.nenuadrian.com, is these docs with the pages of the episodes beside them. The content of
  the home page is the front matter of `docs/index.md`, its layout is `docs/theme/overrides/home.html`, and the look is
  `docs/assets/stylesheets/theme.css`, in a dark and a light palette. Look at a change to them in both, and at the width
  of a phone.
- The chat on the home page and on `docs/try.md` runs the model in the reader's browser, with
  `docs/assets/javascripts/model.js` and the ONNX files on the Hugging Face Hub, and `chat.js` beside it draws it.
- `docs/theme/diagrams.py` draws the diagrams, and a box that links to a page or heading that is gone fails the build.
- Numbers in the docs are measured, and stand beside the command and the machine that gave them.

## Pull requests

- Branch from `main` and keep a pull request to one change.
- Say what changes and why, with the output of the tests and the machine they ran on.
- The tags of the episodes, such as `ep037/end`, stay as they are.
