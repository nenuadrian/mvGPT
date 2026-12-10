"""Linear attention (Katharopoulos et al., 2020, "Transformers are RNNs"): attention's softmax swapped for a feature
map, which lets its sums be regrouped, and a block then keeps a state of fixed size where attention keeps a cache
that grows with each token.

Attention weighs token s, for token t, by exp(q_t . k_s), and divides by the weights' sum. Here the weight is
phi(q_t) . phi(k_s), with phi(x) = elu(x) + 1, which is above 0 as a weight should be, and then

    y_t = sum over s <= t of (phi(q_t) . phi(k_s)) v_s  /  sum over s <= t of phi(q_t) . phi(k_s)
        = phi(q_t) S_t / phi(q_t) z_t,    with S_t = sum over s <= t of phi(k_s) v_s^T, z_t = sum of phi(k_s)

where S_t = S_(t-1) + phi(k_t) v_t^T. That's an RNN, whose state is a 64 x 64 matrix a head however long the text
gets.
"""

import torch
from torch.nn import functional as F


def feature(x):
    # elu(x) + 1: x + 1 above 0, exp(x) below it, so always above 0, and smooth where the two meet.
    return F.elu(x) + 1


def with_ones(v):
    # A 1 after each value's numbers. The denominator is the numerator's sum for a value of 1, so one sum gives both.
    return torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)


def divide(y):
    # The numerator's numbers over the denominator, the last number.
    return y[..., :-1] / y[..., -1:]


def quadratic(q, k, v):
    # The T x T form, computed as attention is: for the tests, and to read. q and k are (B, heads, T, 64), through
    # phi already. Token t's weights are the row t of phi(q) phi(k)^T, up to the diagonal.
    weights = (q @ k.transpose(-2, -1)).tril()
    return divide(weights @ with_ones(v))


def recurrent(q, k, v, state=None):
    # A token at a time, as an RNN: the state takes the token's phi(k) v^T, and its phi(q) reads it.
    B, H, T, d = q.shape
    if state is None:
        state = q.new_zeros(B, H, d, d + 1)
    ys = []
    for t in range(T):
        state = state + k[..., t, :, None] * with_ones(v[..., t, None, :])
        ys.append(q[..., t, None, :] @ state)
    return divide(torch.cat(ys, dim=-2)), state
