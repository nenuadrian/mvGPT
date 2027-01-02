---
description: "What a pass costs by the tokens in it, the guesses of a draft checked in the pass that writes a token, prompt lookup and a small draft model, timed on the tasks of the agent."
---

# Speculative decoding

The [agent](graph-agent.md) writes a token per forward pass. At batch 1 on a GPU, a pass costs about
the same for a few tokens as for one, as with a model this small, most of the time goes into launching the
operations. Speculative
decoding ([Leviathan, Kalman and Matias, 2023](https://arxiv.org/abs/2211.17192); [Chen et al.,
2023](https://arxiv.org/abs/2302.01318)) uses that: a cheap draft guesses the next few tokens, and the
model checks them all in the pass that writes the next one. With greedy decoding, the text is the one the
model writes a token at a time, in fewer passes.

```bash
python -m pytest side-quests/agents/test_speculative.py
python side-quests/agents/speculative.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" --draft lookup
python side-quests/agents/agent.py checkpoints/graph-agent/model.pt "How much heavier is the Okapi than the Lion?" --names task --draft checkpoints/draft/model.pt
```

## What a pass costs

`speculative_bench.py` times a pass of 1 to 16 new tokens after 100 in the KV cache, the median of
40, on the Mac's GPU and the CPU (an Apple M4 Pro, with nothing else running):

| Tokens in the pass | 1 | 2 | 5 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| GPU (MPS), ms | 6.8 | 6.7 | 9.6 | 8.9 | 11.0 |
| CPU, ms | 6.4 | 15.9 | 15.0 | 14.8 | 16.4 |

On the GPU, with a model this small, most of a pass at batch 1 goes into launching the operations,
as [episode 4](kv-cache.md) found, so a few more tokens cost little. On the CPU, one token is about as quick, then two or more take about two
and a half times as long, and about that up to sixteen.

```bash
python side-quests/agents/speculative_bench.py checkpoints/graph-agent/model.pt
```

## Guesses, checked in one pass

`speculative.passes` decodes a pass at a time, greedily unless it's given a temperature. Each pass takes
the model's next token, from the logits of the pass before, and the draft's guesses at the tokens after it, through the model
together. The argmax at each position is the token the model writes after it, so a guess is kept
while it's that token: the first if it's what the model writes after the token it chose, the second if it's what
it writes after the first, and so on. The guesses it didn't keep come off the KV cache
(`KVCache.trim`), and the logits after the last one kept give the next pass a token.

In a formula, $c$ is the text up to the model's token, $g_1, \dots, g_k$ are the guesses after it and $n$ is the number
kept.

$$
n = \max \big\{ m \le k : g_i = \arg\max_x\, p(x \mid c, g_1, \dots, g_{i-1}) \text{ for all } i \le m \big\}
$$

The pass writes $1 + n$ tokens, the token of the model and the guesses kept.

Two drafts:

- **Lookup** (prompt lookup decoding): the tokens that came after the last time the text's last
  three, two or one tokens were written. It costs nothing, and catches what an answer copies from the
  task and from the tools' results. It can't guess what isn't in the text, such as the query's template,
  and a name in quotes starts without the space, so it's a different token from the task's.
- **A draft model** (`draft_sft.py`): a GPT of 4 layers of 384 channels (19.7M parameters, against the
  agent's 110M), with the agent's tokenizer, trained from scratch for 30 minutes on episode 25's
  training set, the prompts and the tools' results masked out of the loss. It keeps a separate KV
  cache, and drops what the model turned down.

```bash
python side-quests/agents/draft_sft.py 30   # needs data/graph-agent/train.jsonl, from graph_agent_data.py
```

In 30 minutes on the Mac: 7,954 steps, 5.54 passes through the 44,996 examples, a held-out loss
of 0.30, and 95.8% agreement with the agent's held-out tokens (81.3% at step 500).

The graph role's query for the King Penguin's weight, 32 tokens, a pass a line
(`speculative.py ... --draft`):

```
lookup: 31 passes, 1 of 16 guesses kept        the draft model: 7 passes, 26 of 28 kept
  [ <]                                            [ <]<cypher
  [<]                                             [ MAT]CH (s:
  [c]                                             [Spec]ies {name
  [yp]her                                         [:] 'King Penguin'
  [ MAT]                                          [}]) RETUR
  ...                                             [N] s.weight_
                                                  [g]>>
```

Lookup finds `cypher` in the prompt's line of tools and nothing else: the query's template isn't in
the prompt, and `King` in quotes is a different token from the task's ` King`. The draft model knows
the template.

## With a temperature

With `--temperature`, the model draws the tokens, and the rule of the two papers gives the text the same
distribution as the model's samples. Take a position where the model draws from p and the draft from q. A guess x is kept with probability
min(1, p(x) / q(x)): always, if the model writes it at least as often as the draft does, and in that proportion if not.
At the first guess turned down, the next token is drawn from max(0, p - q), scaled to add up to 1, which is the part
of p that the kept guesses don't cover. The two add up to p:

- x is guessed and kept with probability q(x) · min(1, p(x) / q(x)) = min(p(x), q(x)).
- A guess is turned down with probability 1 - Σ min(p, q), which is also what max(0, p - q) adds up to. So x comes
  from there with probability max(0, p(x) - q(x)).
- min(p, q) + max(0, p - q) = p.

The draft model draws the guesses at the same temperature. Lookup is sure of a guess, so q is 1 there: the guess is
kept with probability p(x), and x can't be drawn after it's turned down. At temperature 0, p has all of the weight on
the likeliest token, and the rule is the greedy check above.

`test_speculative.py` adds up the distribution of the next token over each guess, and compares it with p, without
drawing a sample. A second test draws 4,000 short texts from a tiny model with each draft, and compares how often each
came with the exact probability.

```bash
python side-quests/agents/speculative.py checkpoints/graph-agent/model.pt "How much does the King Penguin weigh?" --draft lookup --temperature 0.8
```

The agent below decodes greedily, and so do the numbers on this page.

## In the agent

`Agent(..., draft=)` checks the guesses through episode 26's constraint, so a guess that would take a
name off the list is turned down, and writes the kept ones a token at a time: a kept guess that closes
a call runs it, and the guesses after it are dropped. With no draft, the agent makes the passes it
did before.

`speculative_eval.py` runs episode 25's 600 held-out tasks through the agent with names copied from
the task, with no draft, with lookup and with the draft model, k = 4:

```bash
python side-quests/agents/speculative_eval.py checkpoints/graph-agent/model.pt checkpoints/draft/model.pt   # with sg serve running
```

| Draft | Right | Traces as greedy's | Passes a task | Guesses kept | Seconds a task | Faster |
| --- | --- | --- | --- | --- | --- | --- |
| None | 75.5% | 100% | 142.9 | | 1.00 | 1.00× |
| Lookup | 75.5% | 100% | 100.6 | 30.4% | 0.79 | 1.27× |
| The draft model | 75.5% | 100% | 40.3 | 78.7% | 0.69 | 1.46× |

Each trace, the agent's and the subagents' calls, results, answers and lengths, is greedy decoding's.
The draft model takes 3.5 times fewer passes and 1.46 times less time: a pass with four guesses takes
longer than a pass of one token, and the four guesses are four passes of the small model, whose time
at batch 1 goes with the four layers more than with the size.

## What's real, and what's scaled down

Checking a draft's guesses in one pass is how serving systems such as vLLM speed up a model at small
batches, with prompt lookup and small draft models among their drafts. How much faster the rule for a temperature
is hasn't been measured here. The draft guesses one line of tokens, where methods such as
Medusa and EAGLE guess a tree of them, with small heads on the model, and check the tree in one pass.
