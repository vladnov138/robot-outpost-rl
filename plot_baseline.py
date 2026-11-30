import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_historical_baseline(steps):
    seeds = (7, 8, 9, 10, 11)
    by_seed = {seed: [] for seed in seeds}
    with Path("benchmark.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            seed = int(row["training_seed"])
            if row["encoder"] == "Nature CNN" and seed in by_seed:
                by_seed[seed].append((int(row["steps"]), float(row["validation_mean_survival"])))
    runs = [np.asarray(sorted(by_seed[seed]), dtype=float).reshape(-1, 2) for seed in seeds]
    if any(not np.array_equal(run[:, 0], steps) for run in runs):
        raise SystemExit("benchmark.csv must contain ten Nature CNN results for each seed 7–11.")
    values = np.stack([run[:, 1] for run in runs])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(steps, mean, color="#344f90", label=f"Nature CNN DQN · {mean[-1]:.2f} at 100k")
    ax.fill_between(steps, mean - std, mean + std, color="#344f90", alpha=.15, label="±1 SD")
    ax.set(title="Original baseline · training seeds 7–11",
           xlabel="Training environment steps", ylabel="Mean return on 50 control episodes",
           ylim=(0, 100))
    ax.grid(alpha=.2)
    ax.legend(loc="upper left")
    fig.savefig("baseline.png", dpi=160)
    plt.close(fig)
    print("baseline.png")


if __name__ == "__main__":
    root = Path("runs")
    rainbow = root / "rainbow-tuning"
    steps = np.arange(10_000, 100_001, 10_000)
    plot_historical_baseline(steps)
    methods = [
        (root / "nature-baseline", "Nature CNN DQN baseline", "#344f90"),
        (rainbow / "lr625", "Rainbow DQN", "#af5129"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for folder, label, color in methods:
        runs = [np.loadtxt(folder / f"s{seed}" / "training.csv",
                           delimiter=",", skiprows=1, ndmin=2) for seed in (1, 2, 3)]
        if any(not np.array_equal(run[:, 0], steps) for run in runs):
            raise SystemExit(f"All three runs in {folder} must reach 100,000 steps.")
        values = np.stack([run[:, 1] for run in runs])
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1)
        ax.plot(steps, mean, "-o", color=color, linewidth=2, markersize=4,
                label=f"{label} · {mean[-1]:.2f} at 100k")
        ax.fill_between(steps, mean - std, mean + std, alpha=0.15, color=color)
    ax.set(title="Training seeds 1, 2, 3 · mean ± 1 SD",
           xlabel="Training environment steps", ylabel="Mean return on 50 control episodes",
           ylim=(20, 60), xlim=(9_000, 101_000))
    ax.set_xticks(steps, labels=[f"{step // 1000}k" for step in steps])
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    comparison = rainbow / "baseline-vs-rainbow.png"
    fig.savefig(comparison, dpi=160)
    plt.close(fig)
    print(comparison)
