import math
import sys

import torch

from mvgpt.model import MODERN, GPT, GPTConfig, kv_cache_bytes

torch.manual_seed(1337)
# --rope: rotary position embeddings. --modern: the modern block, with RMSNorm, SwiGLU, QK-norm and no biases.
# --kv-heads N: grouped-query attention, with N heads of keys and values.
kv_heads = int(sys.argv[sys.argv.index("--kv-heads") + 1]) if "--kv-heads" in sys.argv else None
config = GPTConfig(rope="--rope" in sys.argv, n_kv_head=kv_heads, **(MODERN if "--modern" in sys.argv else {}))
model = GPT(config)
print(model)

# lm_head isn't listed: it shares embed_tokens' weight, which PyTorch counts once.
counts = {}
for name, p in model.named_parameters():
    layer = name.split(".")[-2]
    counts[layer] = counts.get(layer, 0) + p.numel()
print()
for layer, n in counts.items():
    print(f"{layer:<16}{n:>12,}")
print(f"{'total':<16}{model.num_params():>12,}")
# What the KV cache keeps as the model writes, from the config: per token, and for a full window.
print(f"{'kv cache':<16}{kv_cache_bytes(config, 1):>12,} bytes a token, "
      f"{kv_cache_bytes(config, config.block_size) / 1e6:.2f} MB for {config.block_size} tokens")

model.eval()
x = torch.randint(config.vocab_size, (2, 4))
y = torch.randint(config.vocab_size, (2, 4))
# With rotary embeddings, there's no table of positions to watch.
positions = [] if config.rope else ["embed_positions"]
watch = ["embed_tokens", *positions, *(f"blocks.{i}" for i in range(config.n_layer)), "norm", "lm_head"]
hooks = [
    model.get_submodule(name).register_forward_hook(
        lambda module, inputs, output, name=name: print(f"{name:<16}{tuple(output.shape)}")
    )
    for name in watch
]
print()
print(f"{'tokens':<16}{tuple(x.shape)}")
logits, loss = model(x, y)
for hook in hooks:
    hook.remove()
# Before training, each of the 10,000 tokens is about as likely as any other.
print(f"loss {loss.item():.2f}, ln({config.vocab_size:,}) = {math.log(config.vocab_size):.2f}")

# "Once upon a time" as token ids: there's no tokenizer yet.
prompt = torch.tensor([[60, 61, 7, 47]])
out = model.generate(prompt, max_new_tokens=12)
print()
print(out[0].tolist())
