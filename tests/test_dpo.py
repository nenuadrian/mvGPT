import copy
import math

import pytest
import torch
from torch.nn import functional as F

from mvgpt.model import GPT, MODERN, GPTConfig
from mvgpt.train.dpo import BETA, dpo_loss, log_probs
from mvgpt.train.sft import make_batch

PAD = 0
# Prompts and stories of different lengths, so the batch needs padding.
PAIRS = [{"prompt": [5, 6, 7], "chosen": [11, 12, 13, 14, 15, 16], "rejected": [21, 22]},
         {"prompt": [8, 9], "chosen": [17, 18, 19], "rejected": [23, 24, 25, 26, 27]}]


def tiny(modern, seed):
    torch.manual_seed(seed)
    config = GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=6, n_embd=48, dropout=0.0, rope=True,
                       **(MODERN if modern else {}))
    return GPT(config).eval()


def story_log_prob(model, prompt, story):
    # The reference: one sequence without padding, where PyTorch's cross-entropy adds up the story's tokens.
    ids = torch.tensor(prompt + story)
    logits, _ = model(ids[None, :-1])
    return -F.cross_entropy(logits[0, len(prompt) - 1 :], ids[len(prompt) :], reduction="sum")


@pytest.mark.parametrize("modern", [False, True])
def test_log_probs_count_the_story_without_the_prompt_and_padding(modern):
    model = tiny(modern, seed=0)
    stories = [(p["prompt"], p[side]) for side in ("chosen", "rejected") for p in PAIRS]
    x, y = make_batch([(prompt + story, len(prompt)) for prompt, story in stories], PAD, "cpu")
    alone = torch.stack([story_log_prob(model, prompt, story) for prompt, story in stories])
    assert (log_probs(model, x, y) - alone).abs().max() < 1e-4


@pytest.mark.parametrize("modern", [False, True])
def test_the_loss_is_the_formula_of_the_paper(modern):
    policy, reference = tiny(modern, seed=0), tiny(modern, seed=1)
    loss, margin = dpo_loss(policy, reference, PAIRS, PAD, "cpu")

    def gain(prompt, story):
        return story_log_prob(policy, prompt, story) - story_log_prob(reference, prompt, story)

    expected = torch.stack([BETA * (gain(p["prompt"], p["chosen"]) - gain(p["prompt"], p["rejected"])) for p in PAIRS])
    assert (margin - expected).abs().max() < 1e-4
    assert abs(loss - torch.log(1 + torch.exp(-expected)).mean()) < 1e-4


@pytest.mark.parametrize("modern", [False, True])
def test_training_starts_at_log_2_and_widens_the_margin(modern):
    policy = tiny(modern, seed=0)
    reference = copy.deepcopy(policy).requires_grad_(False)
    before = copy.deepcopy(reference.state_dict())
    loss, margin = dpo_loss(policy, reference, PAIRS, PAD, "cpu")
    # The policy starts as the reference, which leaves no margin: -log sigmoid(0) = log 2.
    assert margin.abs().max() < 1e-6
    assert abs(loss.item() - math.log(2)) < 1e-6

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=0.0)
    for _ in range(5):
        loss, _ = dpo_loss(policy, reference, PAIRS, PAD, "cpu")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    loss, margin = dpo_loss(policy, reference, PAIRS, PAD, "cpu")
    assert (margin > 0).all() and loss < math.log(2)
    assert all(torch.equal(w, before[name]) for name, w in reference.state_dict().items())
