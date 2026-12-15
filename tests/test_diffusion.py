import math

import torch

from mvgpt.diffusion import add_noise, denoise, diffusion_loss, from_autoregressive
from mvgpt.model import GPT, GPTConfig

MASK = 49  # the last of 50 ids


def tiny(causal):
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0, rope=True,
                       causal=causal)
    return GPT(config).eval()


def test_a_causal_model_cant_see_ahead_and_a_diffusion_model_can():
    x = torch.randint(MASK, (1, 32))
    later = x.clone()
    later[0, 20] = (later[0, 20] + 1) % MASK  # change a token near the end
    for causal in (True, False):
        model = tiny(causal)
        before = (model(x)[0][0, :20] - model(later)[0][0, :20]).abs().max().item()
        # The outputs before token 20 change only when the model can see token 20.
        assert (before == 0) == causal


def test_noise_hides_about_the_rate_and_never_the_first_token():
    torch.manual_seed(0)
    x = torch.randint(MASK, (4, 1000))
    noisy, hidden = add_noise(x, torch.tensor([0.0, 0.1, 0.5, 0.9]), MASK)
    assert not hidden[:, 0].any()
    assert ((noisy == MASK) == hidden).all()
    assert (noisy[~hidden] == x[~hidden]).all()
    rates = hidden[:, 1:].float().mean(1)
    assert (rates - torch.tensor([0.0, 0.1, 0.5, 0.9])).abs().max() < 0.05


def test_an_untrained_model_scores_about_ln_vocab():
    # Before training, every token is about as likely as any other, at any amount of noise.
    torch.manual_seed(0)
    loss = diffusion_loss(tiny(False), torch.randint(MASK, (256, 32)), MASK).item()
    assert abs(loss - math.log(50)) < 0.3


def test_denoising_writes_every_mask_and_keeps_the_rest():
    torch.manual_seed(0)
    canvas = torch.full((3, 32), MASK)
    canvas[:, :5] = torch.randint(MASK, (3, 5))
    ladder = []
    out = denoise(tiny(False), canvas, MASK, steps=9, ladder=ladder)
    assert (out != MASK).all()
    assert (out[:, :5] == canvas[:, :5]).all()
    # 27 tokens in 9 steps: 3 at each.
    assert [sum(t == MASK for t in row) for row in ladder] == list(range(24, -1, -3))


def test_converting_keeps_the_next_token_model_and_adds_a_row(tmp_path):
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=MASK, block_size=32, n_layer=2, n_head=2, n_embd=32, rope=True)
    autoregressive = GPT(config)
    torch.save({"model": autoregressive.state_dict()}, tmp_path / "model.pt")
    model = tiny(False)
    from_autoregressive(model, tmp_path / "model.pt")
    assert torch.equal(model.embed_tokens.weight[:MASK], autoregressive.embed_tokens.weight)
    assert torch.equal(model.blocks[1].mlp.up_proj.weight, autoregressive.blocks[1].mlp.up_proj.weight)
    assert model.lm_head.weight is model.embed_tokens.weight
