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

CHUNK = 64  # tokens a chunk, in the form training runs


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


def chunked(q, k, v, state=None, chunk=CHUNK):
    # What training runs: the quadratic form inside chunks of 64 tokens, and the recurrent one from chunk to chunk.
    # O(T x 64 x d) for the chunks and O(T x d^2) for the states, where attention's scores take O(T^2 x d).
    B, H, T, d = q.shape
    pad = -T % chunk
    if pad:
        # Padded at the end to whole chunks: keys and values of 0 add nothing to the state. The queries of 1 read
        # something finite, which is dropped.
        q = F.pad(q, (0, 0, 0, pad), value=1.0)
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
    n = q.size(-2) // chunk
    q, k, v1 = (x.view(B, H, n, chunk, -1) for x in (q, k, with_ones(v)))
    inside = (q @ k.transpose(-2, -1)).tril() @ v1
    # What each chunk adds to the state: its tokens' phi(k) v^T.
    adds = k.transpose(-2, -1) @ v1  # (B, H, n, d, d + 1)
    # The state as each chunk starts is the sum of the chunks before it.
    begin = adds.cumsum(dim=2) - adds
    if state is not None:
        # A state carried in from tokens before these.
        begin = begin + state[:, :, None]
    # The state after the last chunk, for the cache.
    state = begin[:, :, -1] + adds[:, :, -1]
    # Each token reads the state as its chunk began.
    before = q @ begin
    y = (inside + before).view(B, H, n * chunk, d + 1)[..., :T, :]
    return divide(y), state
