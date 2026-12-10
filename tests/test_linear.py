import pytest
import torch

from linear_attention import feature, quadratic, recurrent


def streams(T):
    torch.manual_seed(0)
    q, k, v = feature(torch.randn(2, 3, T, 16)), feature(torch.randn(2, 3, T, 16)), torch.randn(2, 3, T, 16)
    return q, k, v


@pytest.mark.parametrize("T", [1, 50, 64, 200])
def test_the_rnn_gives_the_quadratic_form(T):
    q, k, v = streams(T)
    by_token, _ = recurrent(q, k, v)
    assert (by_token - quadratic(q, k, v)).abs().max() < 1e-4


def test_the_weights_are_attention_with_a_kernel_in_place_of_exp():
    q, k, v = streams(10)
    # Token t's output is its weights over the tokens up to it, phi(q_t) . phi(k_s), divided by their sum.
    weights = (q @ k.transpose(-2, -1)).tril()
    expected = (weights / weights.sum(-1, keepdim=True)) @ v
    assert (quadratic(q, k, v) - expected).abs().max() < 1e-5
