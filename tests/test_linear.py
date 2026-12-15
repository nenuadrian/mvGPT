import pytest
import torch
from torch.nn import functional as F

from mvgpt.linear_attention import LinearAttention, chunked, feature, quadratic, recurrent, retnet_decays, state_bytes
from mvgpt.model import GPT, GPTConfig, KVCache, kv_cache_bytes


def tiny(**kwargs):
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=32, n_layer=3, n_head=4, n_embd=32, dropout=0.0, rope=True,
                       mixer="linear", **kwargs)
    return GPT(config).eval()


def streams(T, decay):
    torch.manual_seed(0)
    q, k, v = feature(torch.randn(2, 3, T, 16)), feature(torch.randn(2, 3, T, 16)), torch.randn(2, 3, T, 16)
    log_decay = {"none": torch.zeros(2, 3, T), "fixed": retnet_decays(3).log()[None, :, None].expand(2, 3, T),
                 "token": -F.softplus(torch.randn(2, 3, T))}[decay]
    return q, k, v, log_decay


@pytest.mark.parametrize("decay", ["none", "fixed", "token"])
@pytest.mark.parametrize("T", [1, 50, 64, 200])
def test_the_rnn_and_the_chunks_give_the_quadratic_form(decay, T):
    q, k, v, log_decay = streams(T, decay)
    expected = quadratic(q, k, v, log_decay)
    by_token, last = recurrent(q, k, v, log_decay)
    by_chunk, state = chunked(q, k, v, log_decay)
    assert (by_token - expected).abs().max() < 1e-4
    assert (by_chunk - expected).abs().max() < 1e-4
    # And both end in the same state, the one the cache keeps: sums of up to 200 tokens, to float32's rounding.
    assert (state - last).abs().max() < 1e-5 * last.abs().max()


def test_without_a_decay_the_weights_are_attention_with_a_kernel_in_place_of_exp():
    q, k, v, log_decay = streams(10, "none")
    # Token t's output is its weights over the tokens up to it, phi(q_t) . phi(k_s), divided by their sum.
    weights = (q @ k.transpose(-2, -1)).tril()
    expected = (weights / weights.sum(-1, keepdim=True)) @ v
    assert (quadratic(q, k, v, log_decay) - expected).abs().max() < 1e-5


def test_an_output_never_depends_on_tokens_after_it():
    torch.manual_seed(0)
    layer = LinearAttention(GPTConfig(n_embd=32, n_head=4, dropout=0.0, mixer="linear", decay="token"), layer=0)
    x = torch.randn(1, 100, 32, requires_grad=True)
    (grad,) = torch.autograd.grad(layer(x)[0, 70].sum(), x)
    assert grad[0, :71].abs().sum(dim=-1).min() > 0
    assert grad[0, 71:].abs().max() == 0


@pytest.mark.parametrize("decay", ["none", "fixed", "token"])
def test_writing_through_the_state_matches_running_the_whole_sequence(decay):
    model = tiny(decay=decay)
    idx = torch.randint(50, (2, 100))
    full, _ = model(idx)
    cache = KVCache(model.config.n_layer)
    steps = [model(idx[:, :70], cache=cache)[0]] + [model(idx[:, t : t + 1], cache=cache)[0] for t in range(70, 100)]
    assert (torch.cat(steps, dim=1) - full).abs().max() < 1e-4


def test_the_state_is_the_same_size_after_10_tokens_as_after_100():
    model = tiny()
    sizes = []
    for T in (10, 100):
        cache = KVCache(model.config.n_layer)
        model(torch.randint(50, (1, T)), cache=cache)
        sizes.append(sum(s["state"].numel() + s["p"].numel() for s in cache.linear))
    assert sizes[0] == sizes[1] == 3 * state_bytes(model.config) // 4
    assert kv_cache_bytes(model.config, 10) == kv_cache_bytes(model.config, 100)


def test_the_token_decay_starts_at_retnets():
    model = tiny(decay="token")
    gate = model.blocks[0].linear.gate
    # With the weights at 0.02 and the bias set, an average token's g is close to RetNet's for each head.
    g = torch.exp(-F.softplus(gate.bias))
    assert (g - retnet_decays(4)).abs().max() < 1e-6


def test_a_hybrid_keeps_attention_in_the_blocks_it_names():
    model = tiny(attention_layers=(1,))
    assert [hasattr(block, "attn") for block in model.blocks] == [False, True, False]
    assert [hasattr(block, "linear") for block in model.blocks] == [True, False, True]


def test_generate_writes_past_the_window_with_the_state():
    model = tiny(decay="fixed")
    out = model.generate(torch.randint(50, (1, 4)), max_new_tokens=60, top_k=5)
    assert out.shape == (1, 64)
