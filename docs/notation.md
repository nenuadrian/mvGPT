---
description: "The symbols in the formulas, with their sizes in the default model, their names in the code, and the letters that mean another thing on another page."
---

# Notation

The formulas in these docs share the symbols below. A page that needs another symbol defines it beside the formula.

## Sizes

| Symbol | Meaning | In `GPTConfig` | Default |
|---|---|---|---|
| $B$ | Windows of tokens in a batch | | |
| $T$ | Tokens in a window | `block_size` at most | 256 |
| $C$ | Channels of a token | `n_embd` | 384 |
| $H$ | Heads of attention in a block | `n_head` | 6 |
| $d_k = C / H$ | Channels of a head | | 64 |
| $G$ | Groups of heads that share keys and values | `n_kv_head` | $H$ |
| $E$ | Experts in a block | `n_expert` | 0, which is one MLP |

The larger models here have heads of 64 channels as well, which makes $\sqrt{d_k} = 8$ the scale of attention in all of
them.

## Tokens and attention

| Symbol | Meaning |
|---|---|
| $t$, $s$ | Positions in a window, where token $t$ sees the tokens $s \le t$ |
| $x_t$ | The token at position $t$, as a number in the vocabulary, or as the channels of it inside a block |
| $q_t$, $k_t$, $v_t$ | The query, the key and the value of token $t$ in one head, of $d_k$ numbers each |
| $Q$, $K$, $V$ | The same for a window, with a row per token |
| $W$ | A matrix of weights, multiplied from the right as in $x W$ |
| $\odot$ | Multiplication number by number |

[Causal attention](architecture.md#causal-self-attention) of one head can be written for a window or for a token, and the
two are the same.

$$
Y = \text{softmax}\left( \frac{Q K^\top}{\sqrt{d_k}} + M \right) V, \qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
y_t = \frac{\sum_{s \le t} \exp(q_t \cdot k_s / \sqrt{d_k})\, v_s}{\sum_{s \le t} \exp(q_t \cdot k_s / \sqrt{d_k})}
$$

## Training

| Symbol | Meaning |
|---|---|
| $\theta$ | The weights of the model |
| $p_\theta(x_{t+1} \mid x_1, \dots, x_t)$ | The probability that the model gives the next token, the softmax of the logits |
| $\pi_\theta$ | The same model as a policy, in reinforcement learning and [DPO](dpo.md) |
| $\pi_\text{ref}$, $\pi_\text{old}$ | The frozen copy it is kept close to, and the policy that wrote a rollout |
| $\mathcal{L}$ | A loss, which training lowers, with $\log$ as the natural logarithm |
| $\hat A$, $\rho$, $\epsilon$ | An advantage, the ratio of the new probability of a token to the old one, and how far the ratio is clipped from 1 |
| $\eta$ | The learning rate |

A loss is in nats per token. Tokenizers cut a text into different numbers of tokens, so models with different tokenizers
are compared by bits per character (`evaluate/bits.py`), the loss summed over the tokens of a text and divided by the number of
characters.

$$
\text{bits per character} = \frac{-\sum_t \ln p_\theta(x_{t+1} \mid x_1, \dots, x_t)}{\ln 2 \cdot \text{characters}}
$$

## Letters with two meanings

The pages keep the letters of the papers they follow, which gives some of them a second meaning.

| Letter | Meanings |
|---|---|
| $V$ | The values of attention, and the estimate of the critic in [PPO](ppo.md) |
| $G$ | The groups of heads in [grouped-query attention](gqa.md), and the answers to a question in [GRPO](grpo.md) |
| $k$ | A key, and how many are kept, as experts, features, tokens or guesses |
| $\theta$ | The weights of the model, and the angles $\theta_i$ of [rotary embeddings](rope.md) |
| $\beta$ | The weight of the KL penalty in PPO and GRPO, how closely [DPO](dpo.md) holds to the reference, and the averages $\beta_1$, $\beta_2$ of [Adam](optimizers.md) |
| $\lambda$ | How far PPO's advantages look ahead, and the weight decay of an optimizer |
| $\epsilon$ | How far PPO clips, and the small number that keeps a division away from 0 |
