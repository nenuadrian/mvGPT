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
import torch.nn as nn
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


class LinearAttention(nn.Module):
    # Where a block had attention: each token projected to q, k and v, through the short filter Hyena has, then
    # linear attention for each head.
    def __init__(self, config, layer):
        super().__init__()
        C, H = config.n_embd, config.n_head
        self.layer, self.n_head = layer, H
        self.in_proj = nn.Linear(C, 3 * C, bias=config.bias)
        # A filter three tokens long on each channel, as in hyena.py: what tells this token from the two before
        # it, as the sums over the tokens before don't keep their order.
        self.short_conv = nn.Conv1d(3 * C, 3 * C, kernel_size=3, padding=2, groups=3 * C)
        self.o_proj = nn.Linear(C, C, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, cache=None):
        B, T, C = x.shape  # batch, tokens, channels
        p = self.in_proj(x).transpose(1, 2)  # (B, 3C, T): channels first, as the convolution takes them
        before = None if cache is None else cache.linear[self.layer]
        if before is not None:
            # Writing with a cache: the last two tokens' projections, for the short filter.
            p = torch.cat([before["p"], p], dim=-1)
        u = self.short_conv(p)[..., : p.size(-1)][..., -T:]
        q, k, v = (s.reshape(B, self.n_head, C // self.n_head, T).transpose(-2, -1) for s in u.split(C, dim=1))
        q, k = feature(q), feature(k)
        state = None if before is None else before["state"]
        if state is not None and T == 1:
            y, state = recurrent(q, k, v, state)
        else:
            y, state = chunked(q, k, v, state)
        if cache is not None:
            # The state, the same size after 10 tokens as after 10,000, and the short filter's last two tokens.
            cache.linear[self.layer] = {"p": p[..., -2:], "state": state}
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.resid_dropout(self.o_proj(y))


def state_bytes(config, bytes_per_number=4):
    # A linear block's cache: for each head, a d x (d + 1) state, and the short filter's last two projections.
    d = config.n_embd // config.n_head
    return (config.n_head * d * (d + 1) + 2 * 3 * config.n_embd) * bytes_per_number
