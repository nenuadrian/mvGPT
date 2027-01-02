---
description: "Pretraining stopped in Python's debugger, where a training step is checked by hand from the batch and the loss to the clip, AdamW and autograd, with the aliases in .pdbrc and the traps of pdb at a training loop."
---

# Checking training with pdb

[pdb](https://docs.python.org/3/library/pdb.html) is the debugger that comes with Python. `python -m pdb` runs a
script under it, stopped before the first line, and from the prompt we can stop pretraining anywhere in the loop,
read the variables, and check each piece of a training step by hand against what PyTorch computed. Nothing here
changes the model or the loop: it's a way to see that the maths does what the code says.

```bash
python -m pdb train/pretrain.py --steps 200
(Pdb) b train/pretrain.py:145, step == 0  # a breakpoint at the clip, on the first step
(Pdb) c                                   # run on to it
(Pdb) gradnorm                            # one of .pdbrc's aliases
(Pdb) q
```

`--steps 200` makes the run's progress, which the learning rate follows, count steps instead of minutes (see the
traps below).

## .pdbrc

pdb reads `.pdbrc` from your home folder, then from the folder it starts in, and runs the lines as if typed at the
prompt. mvGPT's, at the root of the repo, defines an alias for each check. An alias is a custom command, and
`;;` joins several commands on one line, as pdb has no multi-line definitions. A line that starts with `!` runs as
Python, which an assignment needs when the name is also a pdb command.

## Where to stop, and what to check

The line numbers are those of `train/pretrain.py` and `mvgpt/model.py` at this episode's tag.

| Breakpoint | Where it stops | Then |
| --- | --- | --- |
| `b train/pretrain.py:145, step == 0` | at the clip, after the first backward pass | `shift`, `initstd`, `gradnorm`, `n`, `gradnorm` |
| `b mvgpt/model.py:208, self.training and self.layer == 0` | in block 0's attention, while training | `attncheck`, `p att[0, 0, 3, :6]` |
| `b mvgpt/model.py:422, self.training` | on the loss line of `GPT.forward` | `n`, to compute it, then `startloss`, `losscheck` |
| `b train/pretrain.py:146, step == 120` | at `optimizer.step()`, past the warmup | `lrcheck`, `adampredict`, `n`, `adamcheck`, `fdcheck` |

`self.training` keeps the model's breakpoints out of the evaluation, which runs in eval mode before the first step.
`disable N` turns breakpoint N off once it has done the job, and `cl` clears them all.

| Alias | Checks | On a Mac, at this tag |
| --- | --- | --- |
| `shift` | The targets are the inputs moved along by one token | `True` |
| `initstd` | The starting weights' spread: 0.02, and `o_proj`'s 0.02 / √12, as it adds into the residual stream | about 0.0200 and 0.00577 |
| `gradnorm` | The whole gradient's length, as `clip_grad_norm_` measures it | about 7.9 before the clip, 1.0000 after |
| `attncheck` | softmax(q kᵀ / √64) v written out, with the later tokens masked, kept as `att`, against `scaled_dot_product_attention` | a difference of a few 1e-7, rows that add up to 1, zeros above the diagonal |
| `startloss` | An untrained model's loss, against ln(10,000), and the probability it gives the right next word | about 9.32 against 9.21, and about 1 in 10,000 |
| `losscheck` | Cross-entropy by hand, minus the log of each right word's probability, averaged, against PyTorch's | a millionth or so apart |
| `lrcheck` | The cosine from `LR` down to `MIN_LR`, by hand, against the loop's `lr` | equal |
| `adampredict`, `adamcheck` | AdamW's update of block 0's `up_proj`, worked out before `optimizer.step()`, against PyTorch's | a few billionths apart, where the step moves a weight by up to about 2e-4 |
| `fdcheck` | Central finite differences, with a nudge of 0.01, on the head's weight with the largest gradient, with dropout off, against autograd | equal to about three digits |

`fdcheck` puts the model in eval mode, and leaves it there: run it last, or `!_ = model.train()` after it.

## Traps

- **pdb's commands win over our names.** `step` at the prompt is pdb's step command, which goes into the next call
  (here, PyTorch's), and `p step` prints the loop's variable. `n`, `c`, `w`, `s`, `u`, `d`, `j`, `l`, `h` and `q`
  are commands too: `w = att[0]` prints the stack, where `!w = att[0]` assigns it.
- **Dropout is on while training.** Running `model(x, y)` again at the prompt gives a different loss each time, as
  each call drops other channels. A check that runs the model twice needs `model.eval()` first (assigned, as in
  `_ = model.eval()`, or pdb prints the whole model).
- **The clock keeps running.** Without `--steps`, `progress()` is the time since the start over the run's minutes,
  and the time spent at the prompt counts: the learning rate falls while we read, and a long enough stop ends the
  run at the next step. With `--steps`, it's the steps taken over the steps asked for.
- **An alias that starts with another alias loses the rest of the line.** pdb replaces the whole line with the inner
  alias, `;;` and all, which is why `attncheck` writes the first command out instead of calling one.
- **What we run at the prompt runs in the program.** It uses the GPU, and the random numbers dropout draws from, so
  the steps after a stop aren't those of a run without one.

## Other ways in

- `breakpoint()` in the code stops there, under pdb, without `-m pdb`. `PYTHONBREAKPOINT=0 python train/pretrain.py` runs
  past them.
- `python -m pdb -c continue train/pretrain.py` runs until something raises, then stops in the frame that raised it, for a
  post-mortem. Ctrl-C under pdb stops the program wherever it is, and `c` carries on.
- `-c` takes any command, as if typed, which runs the checks without a prompt, as the Colab notebook does:
  `python -m pdb -c "b train/pretrain.py:145, step == 0" -c c -c gradnorm -c q train/pretrain.py --steps 200`.
