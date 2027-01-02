import http.client
import json
import queue
import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mvgpt.serve.server import LONGEST, Request, Server, handler, serve, write

PAD, EOS = 0, 1
VOCABULARY, CONTEXT = 50, 64


def requests(prompts):
    # A top k of 1 always picks the likeliest token, so what's written doesn't depend on chance.
    return [Request(ids, max_tokens=12, temperature=1.0, top_k=1) for ids in prompts]


def tiny():
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=VOCABULARY, n_positions=CONTEXT, n_embd=32, n_layer=2, n_head=2)
    return GPT2LMHeadModel(config).eval()


def test_batch_writes_what_each_request_writes_alone():
    model = tiny()
    # Prompts of different lengths, so the batch pads some of them.
    prompts = [torch.randint(2, 50, (n,)).tolist() for n in (3, 9, 5)]
    alone = []
    for r in requests(prompts):
        write(model, [r], PAD, EOS)
        alone.append(r.tokens)
    batch = requests(prompts)
    write(model, batch, PAD, EOS)
    assert [r.tokens for r in batch] == alone


class Letters:
    """Stands in for a tokenizer: a token per letter, written back as numbers."""

    pad_token_id, eos_token_id = PAD, EOS
    backend_tokenizer = SimpleNamespace(model=None)

    def __call__(self, text):
        return SimpleNamespace(input_ids=[2 + ord(letter) % (VOCABULARY - 2) for letter in text])

    def decode(self, ids):
        return " ".join(map(str, ids))


@pytest.fixture
def ask():
    waiting, tokenizer = queue.Queue(), Letters()
    threading.Thread(target=serve, args=(tiny(), tokenizer, waiting, 16, 0.005), daemon=True).start()
    server = Server(("127.0.0.1", 0), handler(tokenizer, CONTEXT, VOCABULARY, waiting))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(body):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request("POST", "/v1/completions", body if isinstance(body, str) else json.dumps(body))
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    yield send
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("body", [
    "not JSON", "[" * 50_000, [], {}, {"prompt": ["ab"]}, {"prompt": ""}, {"prompt": "a" * CONTEXT},
    {"prompt": "ab", "temperature": -1}, {"prompt": "ab", "temperature": "hot"},
    {"prompt": "ab", "temperature": float("nan")}, {"prompt": "ab", "top_k": 0}, {"prompt": "ab", "top_k": None},
    {"prompt": "ab", "top_p": 0}, {"prompt": "ab", "top_p": 1.1}, {"prompt": "ab", "top_p": True},
    {"prompt": "ab", "max_tokens": 0}, {"prompt": "ab", "max_tokens": 1.5},
])
def test_answers_400_and_carries_on(ask, body):
    status, answer = ask(body)
    assert status == 400 and answer["error"]["message"]
    status, answer = ask({"prompt": "ab", "max_tokens": 3})
    assert status == 200 and answer["usage"]["completion_tokens"] <= 3


def test_refuses_a_request_that_is_too_large(ask):
    assert ask("a" * (LONGEST + 1))[0] == 413


def test_temperature_0_takes_the_likeliest_token(ask):
    likeliest = ask({"prompt": "ab", "max_tokens": 12, "temperature": 1, "top_k": 1})[1]["choices"]
    for temperature in (0, 1e-40):
        assert ask({"prompt": "ab", "max_tokens": 12, "temperature": temperature})[1]["choices"] == likeliest


def test_a_top_k_above_the_vocabulary_keeps_all_of_it(ask):
    assert ask({"prompt": "ab", "max_tokens": 3, "top_k": 10 * VOCABULARY})[0] == 200


def test_the_thread_outlives_an_error_in_the_model():
    model, waiting = tiny(), queue.Queue()
    threading.Thread(target=serve, args=(model, Letters(), waiting, 1, 0), daemon=True).start()
    # A token outside the vocabulary, which parse can't make.
    bad = Request([VOCABULARY], max_tokens=1, temperature=1.0, top_k=1)
    good = Request([2, 3], max_tokens=1, temperature=1.0, top_k=1)
    for r in (bad, good):
        waiting.put(r)
        assert r.done.wait(10)
    assert bad.failed and not good.failed


def test_each_request_keeps_a_separate_top_p(monkeypatch):
    model = tiny()
    draws = []

    def choose(probs, n):
        draws.append(probs)
        return probs.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", choose)
    batch = [Request([2, 3], 1, 1.0, 30, top_p=p) for p in (0.1, 0.9, 1.0)]
    for request in batch:
        write(model, [request], PAD, EOS)
        request.tokens.clear()
    write(model, batch, PAD, EOS)
    torch.testing.assert_close(draws[-1], torch.cat(draws[:-1]))
    a, b, c = (row.count_nonzero() for row in draws[-1])
    assert a < b < c
