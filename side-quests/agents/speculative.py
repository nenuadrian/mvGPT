
import torch
from torch.nn import functional as F

# Python puts this side quest's folder on the path, and this adds the repo's root, for mvgpt/model.py, mvgpt/data.py and the rest.

from mvgpt.model import KVCache

# Speculative decoding: a cheap draft guesses the next few tokens, and the model checks them all in one forward pass.
# At batch 1 on a GPU, a pass costs about the same for a few tokens as for one, as with a model this small, most of the
# time goes into launching the operations. The model keeps the guesses up to the first it disagrees with, and writes a
# token there, so the text is the one greedy decoding writes, in fewer passes. With a temperature, it keeps a guess by
# chance, and the text has the distribution of the model's samples.


def probabilities(logits, temperature):
    """The distribution the next token is drawn from. At temperature 0, the likeliest token has all of it."""
    if temperature == 0:
        return F.one_hot(logits.argmax(dim=-1), logits.size(-1)).float()
    return F.softmax(logits.float() / temperature, dim=-1)


def keep_chance(p, q, guess):
    """The chance to keep a guess drawn from q, where the model draws from p. A guess the draft makes more often than
    the model would is kept in that proportion, and any other always."""
    return (p.gather(-1, guess) / q.gather(-1, guess)).clamp(max=1)


def left_over(p, q):
    """What to draw from instead of a guess that wasn't kept: the part of p that the kept guesses don't cover."""
    left = (p - q).clamp(min=0)
    total = left.sum()
    return left / total if total > 0 else p  # rounding can leave nothing when q is p


class Lookup:
    """Guesses from the text so far: what came after the last time the same few tokens were written. An answer copies
    names and numbers from the task and from what the tools gave back, and those it guesses for nothing."""

    def __init__(self, k=4, longest=3):
        self.k, self.longest = k, longest  # how many tokens to guess, and the longest tail to look for

    def draw(self, tokens, temperature=0.0):
        return self.guess(tokens), None  # it's sure of the guesses, at any temperature

    def guess(self, tokens):
        for n in range(self.longest, 0, -1):
            tail = tokens[-n:]
            # The latest earlier place the tail was written, and the tokens after it there.
            for start in range(len(tokens) - n - 1, -1, -1):
                if tokens[start:start + n] == tail:
                    return tokens[start + n:start + n + self.k]
        return []


class Draft:
    """Guesses with a small model of the same tokenizer, with a separate KV cache."""

    def __init__(self, model, k=4):
        self.model, self.k = model, k
        self.cache, self.fed = KVCache(model.config.n_layer), []

    def guess(self, tokens):
        return self.draw(tokens)[0]

    @torch.no_grad()
    def draw(self, tokens, temperature=0.0):
        """The guesses, and the distribution each was drawn from."""
        device = next(self.model.parameters()).device
        # The cache keeps the tokens it was fed that are still the text's, and the rest of the text goes in after them.
        same = 0
        while same < min(len(self.fed), len(tokens)) and self.fed[same] == tokens[same]:
            same += 1
        same = min(same, len(tokens) - 1)  # the last token goes in again, for the logits after it
        self.cache.trim(len(self.fed) - same)
        logits, _ = self.model(torch.tensor([tokens[same:]], device=device), cache=self.cache)
        self.fed = list(tokens)
        out, q = [], []
        for i in range(self.k):
            q.append(probabilities(logits[0, -1], temperature))
            out.append(torch.multinomial(q[-1], 1).item())
            if i < self.k - 1:
                logits, _ = self.model(torch.tensor([out[-1:]], device=device), cache=self.cache)
                self.fed.append(out[-1])
        return out, torch.stack(q)


@torch.no_grad()
def passes(model, ids, draft=None, temperature=0.0):
    """Decoding after ids, a pass at a time. Each pass yields the tokens it wrote, the model's token and the
    guesses it kept, and how many guesses it was given. The caller stops when it has what it needs."""
    device = next(model.parameters()).device
    cache = KVCache(model.config.n_layer)
    logits, _ = model(torch.tensor([ids], device=device), cache=cache)
    after, out = probabilities(logits[0, -1], temperature), []
    while len(ids) + len(out) < model.config.block_size:
        # The model's next token, from the pass before, and the draft's guesses at the tokens after it.
        token = torch.multinomial(after, 1).item()
        room = model.config.block_size - len(ids) - len(out) - 1
        guesses, q = draft.draw(ids + out + [token], temperature) if draft else ([], None)
        guesses = guesses[:room]
        logits, _ = model(torch.tensor([[token] + guesses], device=device), cache=cache)
        # What the model draws from after each of them: the guesses are kept up to the first that chance turns down.
        p, n = probabilities(logits[0], temperature), 0
        if guesses:
            guess = torch.tensor(guesses, device=device)
            q = F.one_hot(guess, p.size(-1)).float() if q is None else q[:room]
            chance = keep_chance(p[:-1], q, guess[:, None])[:, 0]
            kept = (torch.rand_like(chance) < chance).tolist()
            n = (kept + [False]).index(False)
        cache.trim(len(guesses) - n)
        after = left_over(p[n], q[n]) if n < len(guesses) else p[n]
        out += [token] + guesses[:n]
        yield [token] + guesses[:n], len(guesses)


def generate(model, ids, draft=None, max_new_tokens=128, eos_id=None, temperature=0.0):
    """The tokens the model writes after ids, up to the end of the text, and the passes it took."""
    out, count = [], 0
    for wrote, _ in passes(model, ids, draft, temperature):
        count += 1
        if eos_id in wrote:
            return out + wrote[:wrote.index(eos_id)], count
        out += wrote
        if len(out) >= max_new_tokens:
            return out[:max_new_tokens], count
    return out, count


def main():
    import argparse

    from agent import prompt
    from mvgpt.checkpoint import load_checkpoint
    from mvgpt.model import pick_device

    parser = argparse.ArgumentParser(description="Watch a role write up to the first call, a pass at a time, with a "
                                                 "draft's guesses.")
    parser.add_argument("checkpoint")
    parser.add_argument("task")
    parser.add_argument("--role", default="graph")
    parser.add_argument("--draft", default="lookup", help="lookup, a small model's checkpoint, or none")
    parser.add_argument("-k", type=int, default=4, help="tokens to guess in each pass")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 takes the likeliest token each time")
    args = parser.parse_args()

    device = pick_device()
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device)
    draft = None
    if args.draft == "lookup":
        draft = Lookup(args.k)
    elif args.draft != "none":
        draft = Draft(load_checkpoint(args.draft, device)[0].eval(), args.k)
    ids = tokenizer.encode(prompt(args.role, args.task))
    print(f"{prompt(args.role, args.task)}")
    out, guessed, kept = [], 0, 0
    # Each pass on a line: the model's token in brackets, then the guesses it kept, up to the end of the call.
    for count, (wrote, offered) in enumerate(passes(model, ids, draft, args.temperature), start=1):
        guessed, kept = guessed + offered, kept + len(wrote) - 1
        shown = []
        for token in wrote:
            out.append(token)
            shown.append(tokenizer.decode([token]))
            if tokenizer.decode(out).endswith(">>") or token == tokenizer.eot_id:
                break
        print(f"{count:>4}  [{shown[0]}]{''.join(shown[1:])}")
        if tokenizer.decode(out).endswith(">>") or tokenizer.eot_id in out or len(out) > 200:
            break
    print(f"\n{len(out)} tokens in {count} passes, {kept} of {guessed} guesses kept")


if __name__ == "__main__":
    main()
