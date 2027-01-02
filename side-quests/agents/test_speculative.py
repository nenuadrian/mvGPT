import pytest
import torch

from mvgpt.model import GPT, GPTConfig, KVCache
from speculative import Draft, Lookup, generate, keep_chance, left_over, passes, probabilities


def tiny(seed):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32, rope=True)).eval()


@torch.no_grad()
def greedy(model, ids, n):
    # A token at a time, with no cache: the text speculative decoding has to match.
    out = []
    for _ in range(n):
        logits, _ = model(torch.tensor([ids + out]))
        out.append(logits[0, -1].argmax().item())
    return out


def test_the_text_is_greedy_decodings():
    model, ids = tiny(0), [1, 2, 3, 4, 1, 2, 3]
    want = greedy(model, ids, 40)
    # No draft, guesses from the text, a draft that's another model, and the model as the draft.
    for draft in (None, Lookup(), Draft(tiny(1)), Draft(model)):
        assert generate(model, ids, draft, max_new_tokens=40)[0] == want


def test_a_draft_that_is_the_model_keeps_each_guess():
    model = tiny(0)
    for wrote, guessed in passes(model, [1, 2, 3], Draft(model, k=4)):
        assert (guessed, len(wrote)) == (4, 5)
        break
    out, count = generate(model, [1, 2, 3], Draft(model, k=4), max_new_tokens=40)
    assert count == 40 // 5  # five tokens a pass, after the prompt's


def next_token(p, q):
    # The distribution the rule gives the next token, added up over each guess q can make, with no samples.
    guess = torch.arange(len(p))
    kept = q * keep_chance(p, q, guess).nan_to_num()  # a token that q never guesses is 0 / 0 or 1 / 0
    return kept + (1 - kept.sum()) * left_over(p, q)


@pytest.mark.parametrize("temperature", [0, 0.5, 1.0, 2.0])
def test_the_rule_gives_the_models_distribution(temperature):
    torch.manual_seed(0)
    logits, others = torch.randn(20, 50, dtype=torch.float64), torch.randn(20, 50, dtype=torch.float64)
    for p, q in zip(probabilities(logits, temperature), probabilities(others, temperature)):
        assert torch.allclose(next_token(p, q), p, atol=1e-6)
        assert torch.allclose(next_token(p, p), p, atol=1e-6)
        # Lookup, sure of a guess that the model finds likely, or that it finds unlikely.
        for sure in (p.argmax(), p.argmin()):
            assert torch.allclose(next_token(p, probabilities(torch.eye(50)[sure], 0)), p, atol=1e-6)


def test_the_text_has_the_models_distribution():
    # The rule at work: three tokens drawn with the drafts against the exact chance of each of the 64 texts.
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=4, block_size=16, n_layer=1, n_head=2, n_embd=16, rope=True)
    model, other = GPT(config).eval(), GPT(config).eval()
    with torch.no_grad():
        for m in (model, other):
            m.lm_head.weight.mul_(5)  # neither near even odds nor a sure token, which would both hide a mistake
        ids, texts = [1, 2, 3, 1, 2], torch.cartesian_prod(*[torch.arange(4)] * 3)
        logits, _ = model(torch.cat([torch.tensor(ids).expand(64, -1), texts], dim=1), torch.zeros(64, 8, dtype=torch.long))
        exact = probabilities(logits[:, 4:7], 0.8).gather(-1, texts[:, :, None])[:, :, 0].prod(dim=1)
    n = 4000
    for draft in (Lookup(k=2), Draft(other, k=2)):
        seen = torch.zeros(64)
        for _ in range(n):
            a, b, c = generate(model, ids, draft, max_new_tokens=3, temperature=0.8)[0]
            seen[16 * a + 4 * b + c] += 1
        assert (seen / n - exact).abs().sum() / 2 < 0.05


def test_the_guesses_of_a_draft_that_is_the_model_are_all_kept():
    torch.manual_seed(0)
    model = tiny(0)
    _, count = generate(model, [1, 2, 3], Draft(model, k=4), max_new_tokens=100, temperature=1.0)
    assert count == 100 // 5


def test_lookup_guesses_what_came_after():
    assert Lookup(k=3).guess([5, 6, 7, 8, 9, 5, 6]) == [7, 8, 9]
    assert Lookup(k=3).guess([5, 6, 7, 6]) == [7, 6]  # the last token alone, when the longer tails weren't written before
    assert Lookup(k=3).guess([5, 6, 7]) == []


def test_trimming_the_cache():
    model, cache = tiny(0), KVCache(2)
    model(torch.tensor([[1, 2, 3, 4, 5]]), cache=cache)
    cache.trim(2)
    assert len(cache) == 3 and cache.position == 3
    # The logits after the trimmed cache are the ones the first three tokens give.
    assert torch.allclose(model(torch.tensor([[9]]), cache=cache)[0], model(torch.tensor([[1, 2, 3, 9]]))[0][:, -1:],
                          atol=1e-5)
