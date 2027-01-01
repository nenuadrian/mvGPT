def filter_top_p(logits, top_p):
    """Keep the most likely tokens that together reach top_p, separately for each row."""
    # Start at the least likely end so that we drop at most 1 - top_p of the mass.
    scores, order = logits.sort(dim=-1)
    drop = scores.softmax(dim=-1).cumsum(dim=-1) <= 1 - top_p
    drop[..., -1] = False  # Always leave one token, even after rounding.
    return logits.masked_fill(drop.scatter(-1, order, drop), -float("inf"))
