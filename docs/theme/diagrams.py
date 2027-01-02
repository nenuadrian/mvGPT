"""SVG diagrams for the docs.

DIAGRAMS has boxes in columns from left to right, each a link to a page. Lines turn on vertical tracks in
the gap before a column, one track per target box, so lines that share a track have the same target.

FLOWS has what the parts send each other over time, from top to bottom, with a lane for each part. A step is a
row of messages between lanes and of work in a lane, and the parts of it have the number of the step in data-step.

The SVG has classes and no colors. theme.css styles it, and diagrams.js reads data-id, data-group, data-a and
data-b. This came from smollerGraph's docs/theme/diagrams.py."""

from html import escape

W, H = 150, 52  # Size of a box.
PAD, LABEL = 10, 26  # Margin of a group around the boxes, and the height of the label.
R = 0  # Corner radius of the lines.

# The home page's diagram, the pipeline from the text to the ways to use the model.
PIPELINE = {
    "label": "mvGPT's pipeline, from the text to a model in use",
    "columns": ["Text", "Tokens", "Model", "Pretraining", "Fine-tuning", "Writing", "In use"],
    "gaps": [48, 60, 56, 56, 56, 60],
    "height": 452,
    "nodes": [
        {"id": "stories", "col": 0, "y": 188, "title": "TinyStories", "sub": "children's stories", "page": "pretraining.md#the-data"},
        {"id": "pages", "col": 0, "y": 308, "title": "FineWeb-Edu", "sub": "pages of the web", "page": "web.md"},
        {"id": "words", "col": 1, "y": 188, "title": "Words", "sub": "a list of 10,000", "page": "pretraining.md#the-tokenizer"},
        {"id": "bpe", "col": 1, "y": 308, "title": "Byte pairs", "sub": "BPE, in C++", "page": "bpe.md"},
        {"id": "gpt", "col": 2, "y": 104, "title": "The GPT", "sub": "mvgpt/model.py", "page": "architecture.md", "group": "model"},
        {"id": "rope", "col": 2, "y": 176, "title": "Rotary positions", "sub": "in place of a table", "page": "rope.md", "group": "model"},
        {"id": "block", "col": 2, "y": 248, "title": "Modern block", "sub": "RMSNorm, SwiGLU", "page": "modern-block.md", "group": "model"},
        {"id": "gqa", "col": 2, "y": 320, "title": "Grouped queries", "sub": "a smaller cache", "page": "gqa.md", "group": "model"},
        {"id": "moe", "col": 2, "y": 392, "title": "Experts", "sub": "with a router", "page": "moe.md", "group": "model"},
        {"id": "laptop", "col": 3, "y": 176, "title": "On a laptop", "sub": "ten minutes", "page": "pretraining.md", "group": "pretrain"},
        {"id": "gpus", "col": 3, "y": 248, "title": "On four GPUs", "sub": "91M parameters", "page": "distributed.md", "group": "pretrain"},
        {"id": "web", "col": 3, "y": 320, "title": "On the web", "sub": "a night on one GPU", "page": "web.md", "group": "pretrain"},
        {"id": "sft", "col": 4, "y": 104, "title": "SFT", "sub": "instructions", "page": "sft.md", "group": "tune"},
        {"id": "lora", "col": 4, "y": 176, "title": "LoRA", "sub": "2% of the weights", "page": "lora.md", "group": "tune"},
        {"id": "dpo", "col": 4, "y": 248, "title": "DPO", "sub": "pairs of answers", "page": "dpo.md", "group": "tune"},
        {"id": "ppo", "col": 4, "y": 320, "title": "PPO", "sub": "a reward and a critic", "page": "ppo.md", "group": "tune"},
        {"id": "grpo", "col": 4, "y": 392, "title": "GRPO", "sub": "a group of stories", "page": "grpo.md", "group": "tune"},
        {"id": "sampling", "col": 5, "y": 140, "title": "Sampling", "sub": "temperature, top k", "page": "pretraining.md#sampling", "group": "write"},
        {"id": "cache", "col": 5, "y": 212, "title": "KV cache", "sub": "a token at a time", "page": "kv-cache.md", "group": "write"},
        {"id": "guess", "col": 5, "y": 284, "title": "Speculative", "sub": "a draft, checked", "page": "speculative-decoding.md", "group": "write"},
        {"id": "mask", "col": 5, "y": 356, "title": "Constrained", "sub": "a mask on the logits", "page": "constrained-decoding.md", "group": "write"},
        {"id": "browser", "col": 6, "y": 140, "title": "Your browser", "sub": "talk to it", "page": "try.md"},
        {"id": "app", "col": 6, "y": 212, "title": "A web app", "sub": "Gradio, in Docker", "page": "deploy.md"},
        {"id": "api", "col": 6, "y": 284, "title": "An API", "sub": "many at once", "page": "serving.md"},
        {"id": "agent", "col": 6, "y": 356, "title": "An agent", "sub": "tools and subagents", "page": "agent.md"},
    ],
    "groups": [
        {"id": "model", "title": "The model", "page": "architecture.md"},
        {"id": "pretrain", "title": "Pretraining", "page": "pretraining.md"},
        {"id": "tune", "title": "Fine-tuning", "page": "sft.md"},
        {"id": "write", "title": "Writing", "page": "pretraining.md#sampling"},
    ],
    # The column a track is before, and how far before it.
    "tracks": {"tokens": (1, 24), "model": (2, 34), "use": (6, 24)},
    "edges": [
        {"a": "stories", "b": "words"},
        {"a": "stories", "b": "bpe", "track": "tokens"},
        {"a": "pages", "b": "bpe"},
        {"a": "words", "b": "model", "track": "model"},
        {"a": "bpe", "b": "model", "track": "model"},
        {"a": "model", "b": "pretrain"},
        {"a": "pretrain", "b": "tune"},
        {"a": "tune", "b": "write"},
        {"a": "write", "b": "browser", "track": "use"},
        {"a": "write", "b": "app", "track": "use"},
        {"a": "write", "b": "api", "track": "use"},
        {"a": "write", "b": "agent", "track": "use"},
    ],
}

# architecture.md's diagram, a prompt on the way to the next token.
MODEL = {
    "label": "How a prompt becomes the next token",
    "columns": ["Prompt", "Embeddings", "Attention", "MLP", "Output"],
    "gaps": [56, 72, 60, 72],
    "height": 440,
    "nodes": [
        {"id": "prompt", "col": 0, "y": 140, "title": "Prompt", "sub": "Once upon a time", "page": "architecture.md#generation"},
        {"id": "tokenizer", "col": 0, "y": 218, "title": "Tokenizer", "sub": "T ids, T ≤ 256", "page": "pretraining.md#the-tokenizer"},
        {"id": "tokens", "col": 1, "y": 100, "title": "embed_tokens", "sub": "T → T × 384", "page": "architecture.md#weight-tying-and-initialisation"},
        {"id": "positions", "col": 1, "y": 178, "title": "embed_positions", "sub": "T → T × 384", "page": "architecture.md#how-data-flows-through-it"},
        {"id": "sum", "col": 1, "y": 256, "title": "Sum of the two", "sub": "T × 384", "page": "architecture.md#how-data-flows-through-it"},
        {"id": "anorm", "col": 2, "y": 88, "title": "attn_norm", "sub": "T × 384", "page": "architecture.md#the-block", "group": "block"},
        {"id": "qkv", "col": 2, "y": 164, "title": "q, k and v_proj", "sub": "6 heads × T × 64", "page": "architecture.md#causal-self-attention", "group": "block"},
        {"id": "scores", "col": 2, "y": 240, "title": "Attention", "sub": "softmax(QKᵀ / √64) V", "page": "architecture.md#causal-self-attention", "group": "block"},
        {"id": "merge", "col": 2, "y": 316, "title": "o_proj", "sub": "T × 384", "page": "architecture.md#causal-self-attention", "group": "block"},
        {"id": "add1", "col": 2, "y": 392, "title": "Add", "sub": "to the block's input", "page": "architecture.md#the-block", "group": "block"},
        {"id": "mnorm", "col": 3, "y": 88, "title": "mlp_norm", "sub": "T × 384", "page": "architecture.md#the-block", "group": "block"},
        {"id": "up", "col": 3, "y": 164, "title": "up_proj", "sub": "T × 1,536", "page": "architecture.md#mlp-and-gelu", "group": "block"},
        {"id": "gelu", "col": 3, "y": 240, "title": "GELU", "sub": "T × 1,536", "page": "architecture.md#mlp-and-gelu", "group": "block"},
        {"id": "down", "col": 3, "y": 316, "title": "down_proj", "sub": "T × 384", "page": "architecture.md#mlp-and-gelu", "group": "block"},
        {"id": "add2", "col": 3, "y": 392, "title": "Add", "sub": "to the MLP's input", "page": "architecture.md#the-block", "group": "block"},
        {"id": "norm", "col": 4, "y": 126, "title": "norm", "sub": "T × 384", "page": "architecture.md#how-data-flows-through-it"},
        {"id": "head", "col": 4, "y": 202, "title": "lm_head", "sub": "T × 10,000", "page": "architecture.md#weight-tying-and-initialisation"},
        {"id": "softmax", "col": 4, "y": 278, "title": "softmax", "sub": "at the last position", "page": "architecture.md#generation"},
        {"id": "next", "col": 4, "y": 354, "title": "The next token", "sub": "sampled", "page": "pretraining.md#sampling"},
    ],
    "groups": [{"id": "block", "label": "Block, six times", "title": "The transformer block, six times", "page": "architecture.md#the-block"}],
    "tracks": {"embed": (1, 28), "block": (2, 40), "mlp": (3, 30), "out": (4, 32)},
    "edges": [
        {"a": "prompt", "b": "tokenizer", "down": True},
        {"a": "tokenizer", "b": "tokens", "track": "embed"},
        {"a": "tokenizer", "b": "positions", "track": "embed"},
        {"a": "positions", "b": "sum", "down": True},
        {"a": "tokens", "b": "positions", "down": True},
        {"a": "sum", "b": "anorm", "track": "block"},
        {"a": "anorm", "b": "qkv", "down": True},
        {"a": "qkv", "b": "scores", "down": True},
        {"a": "scores", "b": "merge", "down": True},
        {"a": "merge", "b": "add1", "down": True},
        {"a": "add1", "b": "mnorm", "track": "mlp"},
        {"a": "mnorm", "b": "up", "down": True},
        {"a": "up", "b": "gelu", "down": True},
        {"a": "gelu", "b": "down", "down": True},
        {"a": "down", "b": "add2", "down": True},
        {"a": "add2", "b": "norm", "track": "out"},
        {"a": "norm", "b": "head", "down": True},
        {"a": "head", "b": "softmax", "down": True},
        {"a": "softmax", "b": "next", "down": True},
    ],
}


def _heads():
    """gqa.md's diagram, six query heads with six, two and one key and value heads."""
    nodes, groups, edges = [], [], []
    # The rows are closer inside a group of three, which leaves room between the two groups.
    rows = [72 + 60 * q + (20 if q > 2 else 0) for q in range(6)]
    for i, shared in enumerate((6, 2, 1)):
        each = 6 // shared
        for q in range(6):
            kv = f"k{i}{q // each}"
            nodes.append({"id": f"q{i}{q}", "col": 2 * i, "y": rows[q], "title": f"Query {q}", "sub": "64 channels", "page": "gqa.md", "group": f"g{i}{q // each}" if each > 1 else None})
            if q % each == 0:
                nodes.append({"id": kv, "col": 2 * i + 1, "y": (rows[q] + rows[q + each - 1]) / 2, "title": f"Key, value {q // each}", "sub": "64 channels each", "page": "gqa.md"})
                if each > 1:
                    groups.append({"id": f"g{i}{q // each}", "title": "Query heads that share a key and value head", "page": "gqa.md"})
                edges.append({"a": f"g{i}{q // each}" if each > 1 else f"q{i}{q}", "b": kv})
    return {
        "label": "Multi-head, grouped-query and multi-query attention with six query heads",
        "columns": ["Multi-head", "", "Grouped", "", "Multi-query", ""],
        "gaps": [40, 64, 50, 64, 50],
        "height": rows[-1] + 44,
        "nodes": nodes,
        "groups": groups,
        "tracks": {},
        "edges": edges,
    }


DIAGRAMS = {"pipeline": PIPELINE, "model": MODEL, "heads": _heads()}

# "spread" is the distance between lanes.
FLOWS = {
    "training": {
        "label": "A step of pretraining",
        "spread": 220,
        "lanes": [
            {"id": "disk", "title": "Data", "sub": "mvgpt/data.py", "page": "pretraining.md#the-data"},
            {"id": "batch", "title": "get_batch", "sub": "train/pretrain.py", "page": "pretraining.md#the-training-loop"},
            {"id": "model", "title": "The GPT", "sub": "mvgpt/model.py", "page": "architecture.md"},
            {"id": "adamw", "title": "AdamW", "sub": "PyTorch's, or ours", "page": "optimizers.md"},
        ],
        "steps": [
            [{"at": "disk", "title": "Writes train.bin", "sub": "token ids, as uint16"}],
            [{"from": "disk", "to": "batch", "title": "Read", "sub": "through np.memmap"}],
            [{"from": "batch", "to": "model", "title": "Batch", "sub": "48 windows of 256 tokens"}],
            [{"at": "model", "title": "Forward", "sub": "the logits and the loss"}],
            [{"at": "model", "title": "Backward", "sub": "gradients, clipped at 1"}],
            [{"from": "model", "to": "adamw", "title": "Gradients", "sub": "one for each weight"}],
            [{"from": "adamw", "to": "model", "title": "Step", "sub": "warmup, then cosine"}],
            [{"at": "model", "title": "Every 250 steps", "sub": "loss, sample, checkpoint"}],
        ],
    },
    "agent": {
        "label": "The agent adds up two files",
        "spread": 220,
        "lanes": [
            {"id": "agent", "title": "Agent", "sub": "the model, as agent", "page": "agent.md#one-model-three-roles"},
            {"id": "files", "title": "Files subagent", "sub": "in a fresh context", "page": "agent.md#one-model-three-roles"},
            {"id": "sandbox", "title": "Sandbox", "sub": "one folder", "page": "agent.md#limits-in-the-program"},
            {"id": "calc", "title": "Calculator", "sub": "arithmetic alone", "page": "tools.md"},
        ],
        "steps": [
            [{"from": "agent", "to": "files", "title": "ask files", "sub": "the numbers in jan.txt"}],
            [{"from": "files", "to": "sandbox", "title": "read", "sub": "jan.txt"}],
            [{"from": "sandbox", "to": "files", "title": "120, 45, 300", "sub": "the text of the file"}],
            [{"from": "files", "to": "calc", "title": "calc", "sub": "120 + 45 + 300"}],
            [{"from": "calc", "to": "files", "title": "465", "sub": "the result"}],
            [{"from": "files", "to": "agent", "title": "465", "sub": "the answer alone"}],
            [{"at": "agent", "title": "Asks for the rest", "sub": "feb.txt, then the sum"}],
        ],
    },
    "serving": {
        "label": "Requests written together as a batch",
        "spread": 220,
        "lanes": [
            {"id": "players", "title": "Players", "sub": "up to 64 at once", "page": "serving.md#measured-one-at-a-time"},
            {"id": "threads", "title": "Threads", "sub": "one per connection", "page": "serving.md#how-its-built"},
            {"id": "queue", "title": "Queue", "sub": "in serve/server.py", "page": "serving.md#how-its-built"},
            {"id": "model", "title": "Model thread", "sub": "one, for the model", "page": "serving.md#batching"},
        ],
        "steps": [
            [{"from": "players", "to": "threads", "title": "POST /v1/completions", "sub": "a prompt each"}],
            [{"at": "threads", "title": "parse", "sub": "or a 400 with the reason"}],
            [{"from": "threads", "to": "queue", "title": "Request", "sub": "and the thread waits"}],
            [{"from": "queue", "to": "model", "title": "Batch", "sub": "5 ms to join, up to 16"}],
            [{"at": "model", "title": "Writes them all", "sub": "a token per row a step"}],
            [{"from": "model", "to": "threads", "title": "Events", "sub": "each request is done"}],
            [{"from": "threads", "to": "players", "title": "The story", "sub": "as JSON"}],
        ],
    },
}


def _layout(d):
    """Returns the x of the columns, (x, y, w, h) per box and group, and the x of the tracks."""
    xs = [0]
    for gap in d["gaps"]:
        xs.append(xs[-1] + W + gap)
    box = {n["id"]: (xs[n["col"]], n["y"] - H / 2, W, H) for n in d["nodes"]}
    for g in d["groups"]:
        inside = [box[n["id"]] for n in d["nodes"] if n.get("group") == g["id"]]
        x0 = min(b[0] for b in inside) - PAD
        x1 = max(b[0] + b[2] for b in inside) + PAD
        y0 = min(b[1] for b in inside) - (LABEL if g.get("label") else PAD)
        y1 = max(b[1] + b[3] for b in inside) + PAD
        box[g["id"]] = (x0, y0, x1 - x0, y1 - y0)
    tracks = {name: xs[col] - back for name, (col, back) in d["tracks"].items()}
    return xs, box, tracks


def _route(e, box, tracks, groups):
    """Corner points of a line from box a to box b."""
    a, b = box[e["a"]], box[e["b"]]
    if e.get("down"):
        x = (a[0] + a[2] / 2) if a[2] <= b[2] else (b[0] + b[2] / 2)
        return [(x, a[1] + a[3]), (x, b[1])]
    ya, yb = a[1] + a[3] / 2, b[1] + b[3] / 2
    if "track" not in e:
        # Horizontal line at the height of the box, since a group's side spans a range.
        y = yb if e["a"] in groups and e["b"] not in groups else ya
        return [(a[0] + a[2], y), (b[0], y)]
    start = (a[0] + a[2], ya)
    x = tracks[e["track"]]
    return [start, (x, ya), (x, yb), (b[0], yb)]


def _num(v):
    return f"{v:g}"


def _path(pts):
    """SVG path with rounded corners. The radius is limited by the shorter segment."""
    clean = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    d = f"M{_num(clean[0][0])},{_num(clean[0][1])}"
    for i in range(1, len(clean) - 1):
        p0, p1, p2 = clean[i - 1], clean[i], clean[i + 1]
        l1 = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
        l2 = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
        r = min(R, l1 / 2, l2 / 2)
        a = (p1[0] - (p1[0] - p0[0]) / l1 * r, p1[1] - (p1[1] - p0[1]) / l1 * r)
        b = (p1[0] + (p2[0] - p1[0]) / l2 * r, p1[1] + (p2[1] - p1[1]) / l2 * r)
        d += f" L{_num(a[0])},{_num(a[1])} Q{_num(p1[0])},{_num(p1[1])} {_num(b[0])},{_num(b[1])}"
    return d + f" L{_num(clean[-1][0])},{_num(clean[-1][1])}"


def _box(b, name=""):
    x, y, w, h = (_num(v) for v in b)
    kind = f' class="{name}"' if name else ""
    return f'<rect{kind} x="{x}" y="{y}" width="{w}" height="{h}"/>'


def _href(thing, link):
    return thing["url"] if "url" in thing else link(thing["page"])


def svg(name, link):
    """Renders a diagram. link maps a page such as ui.md#in-a-browser to a URL.

    Uses xlink:href, because Material's instant navigation assigns to href, which is read-only on
    SVG links and throws."""
    d = DIAGRAMS[name]
    xs, box, tracks = _layout(d)
    groups = {g["id"] for g in d["groups"]}
    lines = [(e, _route(e, box, tracks, groups)) for e in d["edges"]]
    left = min(-24, *(b[0] - 12 for b in box.values()))
    right = max(xs[-1] + W + 24, *(x + 12 for _, pts in lines for x, _ in pts))
    out = [
        f'<svg class="graph" viewBox="{_num(left)} 0 {_num(right - left)} {d["height"]}" '
        f'role="group" aria-label="{escape(d["label"])}">'
    ]
    for i, column in enumerate(d["columns"]):
        out.append(f'<text class="col" x="{_num(xs[i] + W / 2)}" y="18" text-anchor="middle">{escape(column)}</text>')
    for g in d["groups"]:
        b = box[g["id"]]
        label = f'<text x="{_num(b[0] + 12)}" y="{_num(b[1] + 17)}">{escape(g["label"])}</text>' if g.get("label") else ""
        out.append(
            f'<a class="group" xlink:href="{escape(_href(g, link))}" data-id="{g["id"]}" aria-label="{escape(g["title"])}">'
            f"{_box(b)}{label}</a>"
        )
    out.append('<g class="edges">')
    for e, pts in lines:
        out.append(f'<path class="edge" d="{_path(pts)}" data-a="{e["a"]}" data-b="{e["b"]}"/>')
    out.append("</g>")
    ports = dict.fromkeys(p for _, pts in lines for p in (pts[0], pts[-1]))
    out.append('<g class="ports">' + "".join(f'<circle cx="{_num(x)}" cy="{_num(y)}" r="3.2"/>' for x, y in ports) + "</g>")
    for n in d["nodes"]:
        b = box[n["id"]]
        group = f' data-group="{n["group"]}"' if n.get("group") else ""
        out.append(
            f'<a class="node" xlink:href="{escape(_href(n, link))}" data-id="{n["id"]}"{group} '
            f'aria-label="{escape(n["title"])}, {escape(n["sub"])}">'
            f"{_box(b, 'face')}"
            f'<text class="title" x="{_num(b[0] + 14)}" y="{_num(n["y"] - 2)}">{escape(n["title"])}</text>'
            f'<text class="sub" x="{_num(b[0] + 14)}" y="{_num(n["y"] + 14)}">{escape(n["sub"])}</text></a>'
        )
    out.append("</svg>")
    return "".join(out)


WORK, TALL = 184, 44  # Size of a box for work in a lane.
HEAD = 30  # Middle of the boxes on top of the lanes.


def _rows(d):
    """The height of each step's middle, and of the end of the lanes."""
    y, ys = HEAD + H / 2 + 16, []
    for step in d["steps"]:
        half = 30 if any("at" in part for part in step) else 27
        ys.append(y + half)
        y += 2 * half
    return ys, y + 6


def flow(name, link):
    """Renders a flow, with the classes of svg() and those of the lanes, steps and arrows."""
    d = FLOWS[name]
    side = (WORK if any("at" in part for step in d["steps"] for part in step) else W) / 2
    x = {lane["id"]: side + i * d["spread"] for i, lane in enumerate(d["lanes"])}
    ys, end = _rows(d)
    margin = 14
    width = max(x.values()) + side + 2 * margin
    out = [
        f'<svg class="graph flow" viewBox="{-margin} 0 {_num(width)} {_num(end + 4)}" role="group" aria-label="{escape(d["label"])}">',
        '<g class="lives">' + "".join(f'<path class="life" d="M{_num(at)},{HEAD + H / 2:g} V{_num(end)}"/>' for at in x.values()) + "</g>",
        '<g class="edges">',
    ]
    for i, (step, y) in enumerate(zip(d["steps"], ys), 1):
        for part in step:
            if "from" in part:
                a, b = x[part["from"]], x[part["to"]]
                way = 1 if b > a else -1
                out.append(f'<path class="edge" d="M{_num(a)},{_num(y)} H{_num(b - 9 * way)}" data-step="{i}" data-a="{part["from"]}" data-b="{part["to"]}"/>')
    out.append("</g>")
    for i, (step, y) in enumerate(zip(d["steps"], ys), 1):
        counts = {}
        out.append(f'<g class="step" data-step="{i}">')
        for part in step:
            title, sub = escape(part["title"]), escape(part["sub"])
            if "at" in part:
                left, top = x[part["at"]] - WORK / 2, y - TALL / 2
                out.append(
                    f'<g class="work" data-at="{part["at"]}">'
                    f"{_box((left, top, WORK, TALL), 'face')}"
                    f'<text class="title" x="{_num(left + 18)}" y="{_num(y - 3)}">{title}</text>'
                    f'<text class="sub" x="{_num(left + 18)}" y="{_num(y + 13)}">{sub}</text></g>'
                )
                counts[left] = None
                continue
            a, b = x[part["from"]], x[part["to"]]
            way = 1 if b > a else -1
            # Centered on the gap beside the sender, off the lanes that a long line crosses.
            middle = a + way * d["spread"] / 2
            out.append(
                f'<polygon class="tip" points="{_num(b - way)},{_num(y)} {_num(b - 11 * way)},{_num(y - 5)} {_num(b - 11 * way)},{_num(y + 5)}"/>'
                f'<text class="title" x="{_num(middle)}" y="{_num(y - 7)}" text-anchor="middle">{title}</text>'
                f'<text class="sub" x="{_num(middle)}" y="{_num(y + 16)}" text-anchor="middle">{sub}</text>'
            )
            counts[a] = None
        for at in counts:
            out.append(f'<circle class="count" cx="{_num(at)}" cy="{_num(y)}" r="9.5"/><text class="number" x="{_num(at)}" y="{_num(y + 3.8)}" text-anchor="middle">{i}</text>')
        out.append("</g>")
    for lane in d["lanes"]:
        b = (x[lane["id"]] - W / 2, HEAD - H / 2, W, H)
        out.append(
            f'<a class="node" xlink:href="{escape(_href(lane, link))}" data-id="{lane["id"]}" aria-label="{escape(lane["title"])}, {escape(lane["sub"])}">'
            f"{_box(b, 'face')}"
            f'<text class="title" x="{_num(b[0] + 14)}" y="{HEAD - 2}">{escape(lane["title"])}</text>'
            f'<text class="sub" x="{_num(b[0] + 14)}" y="{HEAD + 14}">{escape(lane["sub"])}</text></a>'
        )
    out.append("</svg>")
    return "".join(out)


def steps(name):
    """The steps of a flow as (where, title, sub) per part, for the list shown on phones."""
    d = FLOWS[name]
    title = {lane["id"]: lane["title"] for lane in d["lanes"]}
    return [
        [(title[part["at"]] if "at" in part else f'{title[part["from"]]} to {title[part["to"]]}', part["title"], part["sub"]) for part in step]
        for step in d["steps"]
    ]


def columns(name, link):
    """Boxes by column, for the list shown on phones."""
    d = DIAGRAMS[name]
    listed = []
    for i, column in enumerate(d["columns"]):
        items = [{"title": n["title"], "sub": n["sub"], "href": _href(n, link)} for n in d["nodes"] if n["col"] == i]
        if column or not listed:
            listed.append({"name": column, "items": items})
        else:  # A column without a name goes with the one before it.
            listed[-1]["items"] += items
    return listed


def html(name, link):
    """HTML for the docs, the SVG plus the list for phones."""
    if name in FLOWS:
        rows = "".join(
            "<li>" + "".join(f"<span><b>{escape(title)}</b>, {escape(sub)}<small>{escape(where)}</small></span>" for where, title, sub in step) + "</li>"
            for step in steps(name)
        )
        return (
            f'<div class="docs-diagram" data-diagram="{name}"><div class="docs-diagram-scroll" data-search-exclude>{flow(name, link)}</div>'
            f'<ol class="docs-diagram-list docs-diagram-steps" data-search-exclude>{rows}</ol></div>'
        )
    items = "".join(
        f'<li><span class="docs-diagram-col">{escape(c["name"])}</span><span class="docs-diagram-chips">'
        + "".join(f'<a href="{escape(i["href"])}">{escape(i["title"])}<small>{escape(i["sub"])}</small></a>' for i in c["items"])
        + "</span></li>"
        for c in columns(name, link)
    )
    return (
        f'<div class="docs-diagram" data-diagram="{name}"><div class="docs-diagram-scroll" data-search-exclude>{svg(name, link)}</div>'
        f'<ol class="docs-diagram-list" data-search-exclude>{items}</ol></div>'
    )
