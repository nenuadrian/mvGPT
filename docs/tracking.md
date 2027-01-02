---
description: "Following the runs in TensorBoard, and reading their logs in Python to plot them with matplotlib."
---

# Watching training

`train/pretrain.py` and `train/sft.py` log each run to [TensorBoard](https://www.tensorflow.org/tensorboard),
through PyTorch's `SummaryWriter`. Each run gets a separate folder under `runs/`, named after the
run and when it started, such as `runs/sft-20261015-101500`. A new run doesn't overwrite the last
one, so runs can be compared side by side.

| Tag | Logged | What it is |
| --- | --- | --- |
| `loss/batch` | every 50 steps | the loss on that step's training batch |
| `loss/train`, `loss/valid` | every 250 steps | the loss averaged over 20 batches of training and held-out data |
| `lr` | every 50 steps | the learning rate (pretraining; fine-tuning keeps it at 2e-4) |
| `tokens_per_s` | every 50 steps | how fast it trains (pretraining) |
| `sample` | every 250 steps | the text the model writes for the run's prompt |

```bash
tensorboard --logdir runs    # http://localhost:6006
```

TensorBoard reads the folder as the runs write to it, so a run can be watched while it trains. The
Scalars tab has a chart per tag, and the Text tab has the samples, by step.

## Reading the logs in Python

The logs are TensorBoard's event files, and TensorBoard's reader, `EventAccumulator`, loads them
in Python. [`mvgpt/plot.py`](https://github.com/nenuadrian/mvGPT/blob/main/mvgpt/plot.py) uses it to print each
tag and the samples, and plots the loss and the learning rate with matplotlib:

```python
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events = EventAccumulator("runs/sft-20261015-101500")
events.Reload()
for point in events.Scalars("loss/valid"):
    print(point.step, point.value)
```

```bash
python mvgpt/plot.py runs/sft-20261015-101500  # writes results/sft-20261015-101500.png
```

Both kinds of loss go on one chart: the training batches are noisy, while the held-out loss is an
average and changes slowly, and the gap between them shows if the model memorises the training data.

## Comparing training runs

Run `python mvgpt/plot.py runs/*` to write one chart per run under `results/`. The script picks the
curves from the tags in each log, not the folder name. It names and skips logs with no recognised
curves. A run doesn't need to have written a text sample yet.

| Run | Tags in the chart |
| --- | --- |
| Pretraining | `loss/batch`, `loss/valid`, `lr` |
| SFT | `loss/batch`, `loss/valid` |
| DPO | `loss/batch`, `held_out/loss`, `held_out/accuracy`, `held_out/margin`, `held_out/words_used` |
| PPO | `rollout/reward`, `rollout/kl`, `held_out/words_used` |
| GRPO | The PPO tags plus `rollout/tied_groups` |

For DPO, accuracy is the share of held-out pairs with a positive preference margin. For PPO and
GRPO, compare the reward on training rollouts with the share of requested words used in stories
for held-out prompts. A group of tied rewards gives GRPO no preference between the stories in it.
