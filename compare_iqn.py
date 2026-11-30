"""Select an IQN policy on control seeds, then score its three final checkpoints."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from train import QNetwork, device, evaluate


SEEDS = (1, 2, 3)
VARIANTS = ("n5", "lanes")
INTERVALS = ((0., 1.), (0., .25), (.75, 1.))
ROOT = Path("runs/iqn")
RAINBOW_N10 = Path("runs/rainbow-n10-lanes")


def load_model(folder, selected_device, algorithm="iqn"):
    model = QNetwork()
    model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True))
    if model.algorithm != algorithm:
        raise ValueError(f"Expected {algorithm} in {folder}")
    return model.to(selected_device).eval()


def write_csv(name, columns, data):
    with (Path("docs") / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(data)


def training_curves():
    methods = [(Path("runs/nature-baseline"), "Nature DQN"), (Path("runs/rainbow-tuning/lr625"), "Rainbow")]
    methods.extend((ROOT / variant, f"IQN ({variant})") for variant in VARIANTS)
    methods.append((RAINBOW_N10, "Rainbow (10-step, lanes)"))
    steps = np.arange(10000, 100001, 10000)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    records = []
    for folder, label in methods:
        curves = []
        for seed in SEEDS:
            values = np.loadtxt(folder / f"s{seed}/training.csv", delimiter=",", skiprows=1, ndmin=2)
            if not np.array_equal(values[:, 0], steps):
                raise ValueError(f"Incomplete training run in {folder}/s{seed}")
            curves.append(values[:, 1])
            records.extend((label, seed, int(step), score, wins) for step, score, wins in values)
        mean = np.mean(curves, axis=0)
        sd = np.std(curves, axis=0, ddof=1)
        line, = ax.plot(steps, mean, marker="o", markersize=3, label=label)
        ax.fill_between(steps, mean - sd, mean + sd, color=line.get_color(), alpha=.12)
    ax.set(xlabel="Training environment steps", ylabel="Mean return on 50 control episodes",
           title="Training seeds 1, 2, 3 · mean ± 1 SD")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig("docs/iqn-comparison.png", dpi=160)
    plt.close(fig)
    write_csv("iqn-curves.csv", ("agent", "training_seed", "steps", "mean_return", "win_rate"), records)


def configure_interval(model, low, high):
    if model.algorithm == "iqn":
        model.policy_interval.copy_(model.policy_interval.new_tensor([low, high]))
    elif (low, high) == (0., 1.):
        if hasattr(model, "categorical_interval"):
            del model.categorical_interval
    else:
        model.register_buffer("categorical_interval", model.rainbow_support.new_tensor([low, high]))


def compare_family(algorithm, folders, selected_device):
    control = []
    for variant, folder in folders.items():
        for seed in SEEDS:
            model = load_model(folder / f"s{seed}", selected_device, algorithm)
            for low, high in INTERVALS:
                configure_interval(model, low, high)
                for views in (False, True):
                    model.set_lane_views(views)
                    scores = evaluate(model, range(100000, 100050))
                    control.append((variant, seed, low, high, views, scores.mean(), int((scores == 100).sum())))
    fields = ("variant", "training_seed", "quantile_low", "quantile_high", "lane_views", "mean_return", "wins")
    write_csv(f"{algorithm}-control.csv", fields, control)
    candidates = [(v, low, high, views) for v in folders for low, high in INTERVALS for views in (False, True)]

    def control_mean(candidate):
        return np.mean([score for v, _, lo, hi, views, score, _ in control if (v, lo, hi, views) == candidate])

    variant, low, high, views = max(candidates, key=control_mean)
    print(f"Control selection: {algorithm} {variant}, interval [{low}, {high}], lane views={views}", flush=True)
    held_out = []
    for seed in SEEDS:
        model = load_model(folders[variant] / f"s{seed}", selected_device, algorithm)
        configure_interval(model, low, high)
        model.set_lane_views(views)
        folder = Path("runs") / algorithm / "selected" / f"s{seed}"
        folder.mkdir(exist_ok=True, parents=True)
        torch.save(model.state_dict(), folder / "checkpoint.pt")
        scores = evaluate(model, range(200000, 200500))
        row = (variant, seed, low, high, views, scores.mean(), int((scores == 100).sum()))
        held_out.append(row)
        print(row, flush=True)
    write_csv(f"{algorithm}-validation.csv", fields, held_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=device, default="auto")
    torch.set_num_threads(1)
    selected_device = parser.parse_args().device
    training_curves()
    compare_family("iqn", {v: ROOT / v for v in VARIANTS}, selected_device)
    compare_family("rainbow", {"baseline": Path("runs/rainbow-tuning/lr625"), "n10-lanes": RAINBOW_N10},
                   selected_device)
