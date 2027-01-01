import argparse
import json
import os
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mvgpt.sampling import filter_top_p
from mvgpt.tokenizer import detokenize

REPO = os.environ.get("MVGPT_REPO", "nenuadrian/mvGPT")
REVISION = os.environ.get("MVGPT_REVISION", "ep003-sft")
LONGEST = 64 * 1024  # bytes of a request, far more than a context window of text


# eq=False: two requests asking for the same thing are still two requests.
@dataclass(eq=False)
class Request:
    ids: list
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float = 1.0
    # Filled in by the model's thread, which sets done when they're ready.
    tokens: list = field(default_factory=list)
    finish_reason: str = "length"
    failed: bool = False
    done: threading.Event = field(default_factory=threading.Event)


@torch.no_grad()
def write(model, batch, pad_id, eos_id):
    # Left padding: every prompt ends in the last column, so each row's next token goes after it.
    width = max(len(r.ids) for r in batch)
    x = torch.tensor([[pad_id] * (width - len(r.ids)) + r.ids for r in batch])
    # 1 for a token, 0 for padding, which attention leaves out.
    mask = torch.tensor([[0] * (width - len(r.ids)) + [1] * len(r.ids) for r in batch])
    temperature = torch.tensor([[r.temperature] for r in batch])
    top_k = torch.tensor([[r.top_k] for r in batch])
    top_p = torch.tensor([[r.top_p] for r in batch]) if any(r.top_p < 1 for r in batch) else None
    past, writing = None, list(batch)
    for _ in range(max(r.max_tokens for r in batch)):
        # A row's positions count its tokens, not the padding in front of them.
        positions = (mask.cumsum(1) - 1).clamp(min=0)[:, -x.size(1):]
        out = model(x, attention_mask=mask, position_ids=positions, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1] / temperature
        # Each row keeps its top k: its k-th largest logit, among the largest k of the batch.
        kth = torch.topk(logits, int(top_k.max())).values.gather(1, top_k - 1)
        logits[logits < kth] = -float("inf")
        if top_p is not None:
            logits = filter_top_p(logits, top_p)
        x = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        mask = torch.cat([mask, torch.ones_like(x)], dim=1)
        for r, token in zip(batch, x[:, 0].tolist()):
            if r not in writing:
                continue  # finished: its row still runs with the others, and what it writes is dropped
            if token == eos_id:
                r.finish_reason = "stop"
                writing.remove(r)
            else:
                r.tokens.append(token)
                if len(r.tokens) == r.max_tokens:
                    writing.remove(r)
        if not writing:
            return


def serve(model, tokenizer, requests, max_batch, wait):
    # The model's thread: it takes the first request, gives others `wait` seconds to join it, up to
    # max_batch, and writes them together. Without the wait, the first of a crowd would go alone.
    while True:
        batch = [requests.get()]
        deadline = time.monotonic() + wait
        while len(batch) < max_batch:
            try:
                batch.append(requests.get(timeout=max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                break
        try:
            write(model, batch, tokenizer.pad_token_id, tokenizer.eos_token_id)
        except Exception:
            # Without this, an error would end the thread, and all later requests would wait for good.
            traceback.print_exc()
            for r in batch:
                r.failed = True
        for r in batch:
            r.done.set()


def decode(tokenizer, ids):
    # Our word-level tokenizer is saved as WordPiece, whose decode puts spaces around punctuation.
    if type(tokenizer.backend_tokenizer.model).__name__ == "WordPiece":
        return detokenize(tokenizer.convert_ids_to_tokens(ids))
    return tokenizer.decode(ids)


def parse(data, tokenizer, context, vocabulary):
    # Checks a request before it joins a batch, where a bad value would fail the others too.
    body = json.loads(data)
    if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
        raise ValueError("prompt has to be a string")
    max_tokens, temperature, top_k = body.get("max_tokens", 100), body.get("temperature", 0.8), body.get("top_k", 50)
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens has to be a whole number from 1")
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("temperature has to be a number from 0 to 2")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k has to be a whole number from 1")
    top_p = body.get("top_p", 1.0)
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("top_p has to be greater than 0 and at most 1")
    if temperature < 0.01:
        # We can't divide by 0. The likeliest token alone is what the temperature comes down to there.
        temperature, top_k = 1.0, 1
    ids = tokenizer(body["prompt"]).input_ids
    # The prompt and what's written after it have to fit in the context window.
    room = context - len(ids)
    if not ids or room < 1:
        raise ValueError(f"the prompt is {len(ids)} tokens, and has to be from 1 to {context - 1}")
    return Request(ids, min(max_tokens, room), temperature, min(top_k, vocabulary), top_p=top_p)


class Server(ThreadingHTTPServer):
    # Connections waiting for the server to accept them. With the default, 5, a crowd gets turned away.
    request_queue_size = 128


def handler(tokenizer, context, vocabulary, requests):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": {"message": "not found"}})
            self.reply(200, {"model": f"{REPO}@{REVISION}"})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self.reply(404, {"error": {"message": "not found"}})
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > LONGEST:
                return self.reply(413, {"error": {"message": f"a request has up to {LONGEST} bytes"}})
            try:
                r = parse(self.rfile.read(int(length)), tokenizer, context, vocabulary)
            except (ValueError, RecursionError) as error:
                return self.reply(400, {"error": {"message": str(error)}})
            # This thread waits while the model's thread writes.
            requests.put(r)
            r.done.wait()
            if r.failed:
                return self.reply(500, {"error": {"message": "the model failed on this batch"}})
            self.reply(200, {
                "id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()),
                "model": f"{REPO}@{REVISION}",
                "choices": [{"index": 0, "text": decode(tokenizer, r.tokens), "finish_reason": r.finish_reason}],
                "usage": {"prompt_tokens": len(r.ids), "completion_tokens": len(r.tokens),
                          "total_tokens": len(r.ids) + len(r.tokens)},
            })

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass  # a line per request is too many under load

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve the model from the Hub as an OpenAI-style completions API.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=16, help="the most requests written at once")
    parser.add_argument("--wait", type=float, default=5, help="how long a batch waits to fill, in milliseconds")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REVISION).eval()
    # Requests wait here for the model, which runs on a separate thread.
    requests = queue.Queue()
    threading.Thread(target=serve, args=(model, tokenizer, requests, args.batch, args.wait / 1000), daemon=True).start()
    # In Docker, the server has to listen on all interfaces for a published port to reach it.
    host = os.environ.get("HOST", "127.0.0.1")
    config = model.config
    server = Server((host, args.port), handler(tokenizer, config.max_position_embeddings, config.vocab_size, requests))
    print(f"serving {REPO}@{REVISION} on http://{host}:{args.port}, up to {args.batch} requests at once", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
