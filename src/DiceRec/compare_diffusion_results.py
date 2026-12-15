import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PLOTTED_METRICS = (
    ("NDCG", "NDCG"),
    ("POS_at_1", "POS@1"),
    ("POS_at_5", "POS@5"),
    ("POS_at_10", "POS@10"),
)


def load_result(path, label):
    with Path(path).open("rb") as result_file:
        result = pickle.load(result_file)

    if not isinstance(result, dict):
        raise ValueError(f"{path} does not contain a result dictionary")
    for key in ("mean_by_bin", "std_by_bin"):
        if key not in result or not isinstance(result[key], dict):
            raise ValueError(f"{path} is missing the '{key}' result data")

    for metric, _ in PLOTTED_METRICS:
        if metric not in result["mean_by_bin"] or metric not in result["std_by_bin"]:
            raise ValueError(f"{path} is missing per-bin values for {metric}")
        means = np.asarray(result["mean_by_bin"][metric], dtype=float)
        stds = np.asarray(result["std_by_bin"][metric], dtype=float)
        if means.ndim != 1 or stds.shape != means.shape:
            raise ValueError(f"{path} has invalid per-bin values for {metric}")

    return {
        "label": label,
        "result": result,
        "path": path,
    }


def create_comparison_plot(ddpm, ddim, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, (metric, title) in zip(axes.flat, PLOTTED_METRICS):
        for run in (ddpm, ddim):
            means = np.asarray(run["result"]["mean_by_bin"][metric], dtype=float)
            stds = np.asarray(run["result"]["std_by_bin"][metric], dtype=float)
            percentages = np.linspace(0, 100, num=means.size)
            ax.plot(percentages, means, marker="o", label=run["label"])
            ax.fill_between(
                percentages,
                np.clip(means - stds, 0, 1),
                np.clip(means + stds, 0, 1),
                alpha=0.15,
            )

        ax.set_title(title)
        ax.set_xlabel("Items removed (%)")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Guided diffusion quality comparison")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-bin quality metrics and reverse-step counts for "
            "DDPM and DDIM evaluation result pickle files."
        )
    )
    parser.add_argument("--ddpm", required=True, help="DDPM result pickle")
    parser.add_argument("--ddim", required=True, help="DDIM result pickle")
    parser.add_argument(
        "--output",
        default="results/diffusion_sweeps/diffusion_comparison.png",
        help="Output PNG path",
    )
    args = parser.parse_args()

    ddpm = load_result(args.ddpm, "DDPM")
    ddim = load_result(args.ddim, "DDIM")
    create_comparison_plot(ddpm, ddim, args.output)


if __name__ == "__main__":
    main()
