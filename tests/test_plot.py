import sys

import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from mvgpt.plot import main


def test_plot_training_runs(tmp_path, monkeypatch, capsys):
    runs = {
        "pretrain": ["loss/batch", "loss/valid", "lr"],
        "sft": ["loss/batch", "loss/valid"],
        "unknown": ["other"],
        "dpo": ["loss/batch", "held_out/loss", "held_out/accuracy", "held_out/margin", "held_out/words_used"],
        "ppo": ["rollout/reward", "rollout/kl", "held_out/words_used"],
        "grpo": ["rollout/reward", "rollout/kl", "rollout/tied_groups", "held_out/words_used"],
    }
    for name, tags in runs.items():
        with SummaryWriter(str(tmp_path / name)) as writer:
            for tag in tags:
                writer.add_scalar(tag, 0.5, 1)
            if name != "unknown":
                writer.add_text("sample", "Once upon a time", 1)

    out = tmp_path / "results"
    folders = [str(tmp_path / name) for name in runs]
    monkeypatch.setattr(sys, "argv", ["plot.py", *folders, "--out", str(out)])
    charts = []
    save = plt.Figure.savefig

    def record_chart(fig, *args, **kwargs):
        charts.append([ax.get_title() for ax in fig.axes])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", record_chart)
    main()

    assert charts == [
        ["loss", "learning rate"],
        ["loss"],
        ["loss", "held-out accuracy", "held-out margin", "held-out words used"],
        ["rollout reward", "rollout KL", "held-out words used"],
        ["rollout reward", "rollout KL", "tied groups", "held-out words used"],
    ]

    assert "Skipping unknown" in capsys.readouterr().out
    assert {p.stem for p in out.glob("*.png")} == set(runs) - {"unknown"}
    for path in out.glob("*.png"):
        assert plt.imread(path).size > 0
