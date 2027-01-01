---
description: "Attention with its exponential swapped for a feature map, which regroups the sums into a state of fixed size, written as a table, as an RNN and in chunks, with six small models raced on a Mac."
---

# Linear attention, a GPT that writes as an RNN

[Linear attention](https://arxiv.org/abs/2006.16236) (Katharopoulos, Vyas, Pappas and Fleuret, 2020, "Transformers are
RNNs") swaps the exponential in attention for a dot product of two feature maps. The sums over the tokens can then be
regrouped into a state of fixed size, which lets a block train on whole windows as attention does and write a token at a
time as an RNN, from a state whose size doesn't grow with the text. `mvgpt/linear_attention.py` writes it three
ways, adds a decay to the state as in [RetNet](https://arxiv.org/abs/2307.08621) (Sun et al., 2023) or computed from the
token as in [Mamba-2](https://arxiv.org/abs/2405.21060) (Dao and Gu, 2024), and `GPTConfig(mixer="linear", decay=...)`
puts it in the blocks, or in the blocks other than those listed in `attention_layers`, for a hybrid.

## Attention, regrouped

For one head, attention's output for token $t$ is a weighted average of the values, with weights from the exponential
of the query against the keys.

$$
y_t = \frac{\sum_{s \le t} \exp(q_t \cdot k_s / \sqrt{d_k})\, v_s}{\sum_{s \le t} \exp(q_t \cdot k_s / \sqrt{d_k})}
$$

The exponential has to be worked out for all pairs of a query and a key, a table of $T \times T$ scores per head.
Linear attention puts $\phi(q_t) \cdot \phi(k_s)$ in its place, with $\phi(x) = \mathrm{elu}(x) + 1$, which is $x + 1$
above zero and $e^x$ below, above zero as a weight should be. The paper picked it over ReLU because ReLU sets the
gradient to zero for negative inputs. With a plain dot product, $\phi(q_t)$ comes out of the sums.

$$
y_t = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}, \qquad S_t = \sum_{s \le t} \phi(k_s)\, v_s^\top, \qquad
z_t = \sum_{s \le t} \phi(k_s)
$$

$S_t$ is a $64 \times 64$ matrix for a head and $z_t$ is 64 numbers, and a token at a time, $S_t = S_{t-1} +
\phi(k_t)\, v_t^\top$, which is an RNN. A head keeps $64 \times 65 = 4{,}160$ numbers, where attention keeps a key and
a value for each token, 128 numbers, which passes 4,160 at the 33rd token.

`with_ones(v)` puts a 1 after the numbers of a value, since the denominator is the numerator's sum for a value of 1. One
sum then gives both, and `divide` splits them.

## Three forms

- `quadratic(q, k, v, log_decay)` computes the $T \times T$ table as attention does, for the tests and to read.
- `recurrent(q, k, v, log_decay, state)` is the RNN, a token at a time, which the model runs when it writes.
- `chunked(q, k, v, log_decay, state)` is what training runs. Inside a chunk of 64 tokens, the table form, and from
  chunk to chunk, the state. For a head at 16,384 tokens, attention's scores and weighted sum take about 34 billion
  multiply-adds, and the chunks about a quarter of a billion, plus the states at the start of the chunks.

`tests/test_linear.py` checks that the three agree, to within a ten thousandth, with each decay and for 1, 50, 64 and
200 tokens, that the chunks and the RNN end in matching states, and that writing through the cache gives what the
whole sequence gives.

## A decay on the state

RetNet multiplies the state by a number $g$ just under 1 before each token goes in, $S_t = g\, S_{t-1} + \phi(k_t)\,
v_t^\top$, and token $s$ counts $g^{\,t-s}$ at token $t$. `decay="fixed"` gives each head a different $g$, from
RetNet's equation 8, $g_h = 1 - 2^{-5-h}$, from $1 - 1/32$ to $1 - 1/1024$ for our six heads. A token's weight halves
after 22 tokens in the first head and after 710 in the sixth. RetNet's experiments used a different spread, from $1
- 1/32$ to $1 - 1/512$.

`decay="token"` computes $g$ for each head from the token, the form Mamba-2 has, a number between 0 and 1 for a head
that comes from the input.

$$
g_t = \exp\left(-\mathrm{softplus}(w \cdot x_t + \beta)\right)
$$

The bias $\beta$ is set by `reset_gate` to $\mathrm{softplus}(\beta) = -\ln g_h$, which starts the token's $g$ near
RetNet's, spread around it by the gate's small random weights. `reset_gate` runs after the model's initialisation, which
zeroes the biases of its linear layers. A bias of zero would start all the heads at $g = 1/2$.

With $b_t$ the running sum of $\ln g$, the weight on token $s$ at token $t$ is $(\phi(q_t) \cdot \phi(k_s))\,
e^{\,b_t - b_s}$, which covers no decay ($\ln g = 0$), the fixed one and the token's. In `chunked`, the states at the
start of the chunks come from one matrix multiply over the chunks, with the decays from the end of a chunk to the start
of each later one. A Python loop over the chunks took about three times as long at 16,384 tokens on the Mac's GPU.

## In the block

`LinearAttention` projects the tokens to $q$, $k$ and $v$ with one projection of $3C$ channels, then runs Hyena's
short filter, a causal convolution of 3 taps per channel, since the sums don't keep the order of the tokens. $\phi$
goes on $q$ and $k$, and the heads go through `chunked`, or `recurrent` for a single new token with a cache. RoPE is
left out, as it is for Hyena. The cache keeps the state and the last two projections, for the filter, and
`state_bytes` counts them, about 650 KB for six blocks of 384 channels in float32.

## What we measured

On a Mac's GPU (MPS), with one run of each model.

### Six small models

`side-quests/linear/linear_runs.sh` trains six models of 6 blocks of 384 channels, about 23 million parameters, on
FineWeb-Edu's pages for 3,000 steps of 16 windows of 1,024 tokens, 49 million tokens each, from one seed.

| Model | Held-out loss | Minutes | Tokens a second |
|---|---|---|---|
| Attention | 4.631 | 79.3 | 11,674 |
| Hybrid, attention in block 3 | 4.655 | 58.9 | 16,320 |
| Hyena | 4.779 | 55.9 | 17,228 |
| Linear attention, token decay | 4.874 | 58.2 | 16,524 |
| Linear attention, fixed decay | 4.991 | 57.0 | 16,871 |
| Linear attention, no decay | 5.111 | 59.1 | 16,770 |

The fixed decay closes about a quarter of the gap between linear attention and attention, and the decay from the token
about half of it. The hybrid ends 0.02 behind attention, which one run of each doesn't separate from noise.

### Past the window, and copying

`linear_eval.py` predicts held-out pages of 4,096 tokens, four times the window the models trained on, averaged over 64
pages, and repeats 511 random tokens, as episode 29 did.

| Model | Loss, tokens 1 to 1,024 | Tokens 1,025 to 4,096 | The last 256 | Fall in loss on the repeat | Copied |
|---|---|---|---|---|---|
| Attention | 4.646 | 5.436 | 5.67 | 0.44 | 0.1% |
| Hybrid | 4.681 | 4.751 | 4.73 | 1.42 | 1.1% |
| Hyena | 4.840 | 4.911 | 4.93 | 0.13 | 0% |
| Linear attention, token decay | 4.926 | 4.989 | 5.00 | 0.05 | 0% |
| Linear attention, fixed decay | 5.039 | 5.094 | 5.11 | 0.07 | 0% |
| Linear attention, no decay | 5.146 | 5.206 | 5.24 | 0.06 | 0% |

Attention's loss climbs past the window, as RoPE's angles go past those it trained on. Linear attention's stays within
about a tenth of where it was, with or without a decay, since the division by $z$ keeps its output an average, and the
hybrid's stays there too, with RoPE in its block of attention. After 3,000 steps none of the six has learned to copy,
though the hybrid's loss on the repeat falls three times as far as attention's.

### A layer, and writing

`linear_bench.py layers` times a layer of each kind on 65,536 tokens a batch, forward and backward, as the median of
five runs after one to warm up. Its linear attention is the layer with the decay from the token.

| Tokens in a window | Windows | Attention | Hyena | Linear attention |
|---|---|---|---|---|
| 1,024 | 64 | 279.6 ms | 188.3 ms | 226.2 ms |
| 4,096 | 16 | 769.9 ms | 206.6 ms | 225.0 ms |
| 8,192 | 8 | fails | 205.7 ms | 226.6 ms |
| 16,384 | 4 | fails | 211.1 ms | 229.9 ms |

At 8,192 tokens, PyTorch's attention on MPS builds the whole table of scores, $8 \times 6 \times 8{,}192^2 \approx 3.2$
billion numbers for eight windows and six heads, more than MPS indexes in one tensor ($2^{31} - 1$). Linear attention's
time stays within about 2% from 1,024 tokens to 16,384, while the one multiply over the chunks grows with the square of
their number, which at 16,384 tokens comes to about a sixth of the projections' multiply-adds.

`linear_bench.py writing` builds whole models of the race's size, with random weights, and writes 32 tokens through
the cache after a text, for the milliseconds a token and what the cache holds, in MB of $2^{20}$ bytes.

| Text | Attention | Its cache | Hyena | Its cache | Linear attention | Its cache |
|---|---|---|---|---|---|---|
| 1,024 | 3.8 ms | 18.6 MB | 4.3 ms | 9.3 MB | 3.2 ms | 0.6 MB |
| 4,096 | 3.1 ms | 72.6 MB | 5.5 ms | 36.3 MB | 3.2 ms | 0.6 MB |
| 16,384 | 6.4 ms | 288.6 MB | 9.8 ms | 144.3 MB | 3.3 ms | 0.6 MB |
| 32,768 | 11.4 ms | 576.6 MB | 16.8 ms | 288.3 MB | 3.3 ms | 0.6 MB |

A new query of attention is compared with all the keys before it, and Hyena's filter runs over all the tokens
before, which is why both grow with the text. Linear attention keeps 654,336 bytes for the six blocks, the states and
the filter's last two projections, after 1,024 tokens and after 32,768.

### Recall

`side-quests/hyena/recall.py`, from episode 29, trains models of two blocks of 64 channels, with two heads of 32, on
multi-query associative recall ([Zoology](https://arxiv.org/abs/2312.04927), Arora et al., 2023), on windows of 256
tokens with 4 pairs first and up to 64 by the end. A model trains for 30,000 steps of 64 examples, once at a learning
rate of 0.001 and once at 0.003, and the table keeps the run that answered more keys. The hybrid here is linear
attention with the token decay in block 0 and attention in block 1.

| Mixer | 4 pairs | 8 pairs | 16 pairs | 32 pairs | 64 pairs |
|---|---|---|---|---|---|
| Attention | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Hybrid | 100.0% | 100.0% | 99.9% | 99.6% | 95.1% |
| Linear attention, no decay | 99.6% | 98.5% | 94.9% | 77.7% | 26.8% |
| Linear attention, token decay | 99.0% | 98.1% | 92.7% | 72.1% | 17.2% |

Attention misses one key of the 16,384 asked at 32 pairs and two of the 32,768 at 64, which round to 100.0%. A head of
linear attention reads a value back from a state of 32 by 33 numbers with a key of 32 features, and we think that as the
number of keys gets close to 32, the values of other keys start to mix into the answer, which $\phi = \mathrm{elu} + 1$
brings on sooner, since its features are all positive and no two keys are orthogonal. The token decay answers fewer keys
than no decay, which we think comes from the decay lowering the weight of the first pairs in the state before their keys
come up again. At 10,000 steps and a learning rate of 0.001, attention answered 22% of the keys with 4 pairs, because it
hadn't learned the task yet, which is why these runs are 30,000 steps long, as in episode 29.

## Running it

```bash
python -m pytest tests/test_linear.py   # the three forms with each decay, the cache, the hybrid
python train/pretrain.py --steps 3000 --web --rope --block 1024 --batch 16 --linear --decay token --name race-token
side-quests/linear/linear_runs.sh   # the six small models, one after another
python side-quests/linear/linear_bench.py layers    # a layer of each kind, forward and backward, by window
python side-quests/linear/linear_bench.py writing   # ms a token and the cache, after texts up to 32,768 tokens
python side-quests/linear/linear_eval.py checkpoints/race-*/model.pt   # past the window, and copying
python side-quests/hyena/recall.py --mixers attention linear linear-token linear-hybrid --widths 64 --steps 30000 --lrs 1e-3 3e-3
```
