import pytest
import torch

from mvgpt.model import GPT, GPTConfig


@pytest.mark.parametrize("use_cache", [True, False])
def test_temperature_zero_takes_the_likeliest_token(use_cache):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    prompt = torch.tensor([[1, 2], [3, 4]])
    expected = prompt
    for _ in range(8):
        logits, _ = model(expected[:, -8:])
        token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        expected = torch.cat([expected, token], dim=1)

    actual = model.generate(prompt, 8, temperature=0, use_cache=use_cache)
    assert torch.equal(actual, expected)


def test_negative_temperature_raises():
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    with pytest.raises(ValueError, match="temperature"):
        model.generate(torch.tensor([[1, 2]]), 1, temperature=-0.1)


@pytest.mark.parametrize("p", [0.01, 0.5, 0.9, 1.0])
def test_top_p_matches_transformers(p):
    from transformers import TopPLogitsWarper
    from mvgpt.sampling import filter_top_p

    logits = torch.tensor([[0., 0., 0., 0.], [0., 30., -1., 2.], [2., 1., 1., -float("inf")]])
    expected = TopPLogitsWarper(p)(None, logits.clone())
    assert torch.equal(filter_top_p(logits, p), expected)


def test_sampling_with_the_same_seed():
    torch.manual_seed(42)
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    prompt = torch.tensor([[1, 2]])
    torch.manual_seed(7)
    baseline = model.generate(prompt, 5)
    torch.manual_seed(7)
    assert torch.equal(model.generate(prompt, 5, top_p=1.0), baseline)
    assert torch.equal(model.generate(prompt, 5, top_p=0.001), model.generate(prompt, 5, temperature=0))
