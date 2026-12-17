"""Generate the four additional report figures from existing CSV results.

Run directly from the project root:
    python -m src.visualizations

main.py also calls generate_extra_figures after its experiments finish.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {
    "BackpropNN": "Backpropagation NN",
    "LogisticRegression": "Logistic regression",
    "DecisionTree": "Decision tree",
    "GaussianBayes": "Gaussian Bayes",
    "FisherLDA": "Fisher LDA",
}
STYLE = {
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#26374b",
    "text.color": "#23364a",
    "axes.edgecolor": "#9aabba",
    "figure.facecolor": "white",
}
BLUE, TEAL, GRAY = "#2875a9", "#168677", "#9aa9b7"


def model_name(name):
    return MODEL_NAMES.get(name, name)


def save_figure(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def grouped_bars(data, columns, labels, title, ylabel, path):
    """Plot two percentages side by side for each model."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    x = np.arange(len(data))
    width = 0.33

    for i, (column, label, color) in enumerate(zip(columns, labels, [GRAY, TEAL])):
        values = data[column].to_numpy() * 100
        bars = ax.bar(x + (i - 0.5) * width, values, width,
                      label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values],
                     padding=4, fontsize=10)

    ax.set_xticks(x, [model_name(n) for n in data.model])
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=15)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", ncol=2,
              bbox_to_anchor=(0.5, -0.22))
    save_figure(fig, path)


def plot_order_consistency(data, path):
    """Compare order consistency before and after swap augmentation."""
    comparison = data.pivot(index="model", columns="order_swapping",
                            values="order_consistency").reset_index()
    comparison = comparison.rename(columns={False: "before", True: "after"})
    grouped_bars(comparison, ["before", "after"],
                 ["Without swapping", "With swapping"],
                 "Order consistency before and after swapping",
                 "Order consistency", path)


def plot_split_comparison(data, path):
    """Compare random battle splitting with unseen-Pokemon evaluation."""
    grouped_bars(data, ["random_battle_split", "split_by_pokemon"],
                 ["Random battle split", "Pokémon-grouped CV"],
                 "Accuracy under two evaluation protocols", "Accuracy", path)


def plot_hyperparameter_tuning(data, path):
    """Show validation accuracy for each tested KNN and NN setting."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, key, title, xlabel in zip(
        axes, ["KNN", "NN"],
        ["K-nearest neighbors", "Backpropagation neural network"],
        ["Number of neighbors (k)", "Hidden neurons"]
    ):
        subset = data[data.model == key].sort_values("value")
        x = np.arange(len(subset))
        y = subset.val_accuracy.to_numpy() * 100
        best = int(y.argmax())

        ax.plot(x, y, "o-", color=BLUE, linewidth=2)
        ax.scatter(x[best], y[best], s=130, color=TEAL, zorder=4,
                   edgecolor="white", linewidth=1.5)
        
        if best == 0:
            alignment = "left"
        elif best == len(x) - 1:
            alignment = "right"
        else:
            alignment = "center"
        ax.annotate(f"Best: {subset.value.iloc[best]} ({y[best]:.2f}%)",
                    (x[best], y[best]), xytext=(0, 16),
                    textcoords="offset points", ha=alignment,
                    color=TEAL, weight="bold")
        ax.set_xticks(x, subset.value)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(min(y) - 1.2, max(y) + 2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Validation accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Hyperparameter tuning", fontsize=15, weight="bold")
    save_figure(fig, path)


def plot_fold_accuracy(data, path):
    """Show accuracy per fold, including runs with a custom fold count."""
    columns = sorted(
        [c for c in data.columns if c.startswith("fold") and c[4:].isdigit()],
        key=lambda c: int(c[4:])
    )
    numbers = [int(c[4:]) for c in columns]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    colors = [TEAL, "#ca8328", "#a35a8d", "#7d91a9",
              "#5865ae", BLUE, "#934e35"]
    
    for i, (_, row) in enumerate(data.iterrows()):
        values = row[columns].to_numpy(dtype=float) * 100
        ax.plot(numbers, values, marker="o", label=model_name(row.model), linewidth=2, color=colors[i % len(colors)])
        
    ax.set_xticks(numbers)
    ax.set_xlabel("Pokémon-grouped fold")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    low = data[columns].min().min() * 100
    high = data[columns].max().max() * 100
    ax.set_ylim(max(0, low - 3), min(100, high + 3))
    ax.grid(alpha=0.22)
    ax.set_title(f"Model accuracy across {len(columns)} cross-validation folds",
                 pad=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save_figure(fig, path)


def generate_extra_figures(tables_dir=ROOT / "results" / "tables",
                           figures_dir=ROOT / "results" / "figures"):
    """Read the four experiment tables and save their corresponding PNGs."""
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("position_bias.csv", "order_swap_consistency.png", plot_order_consistency),
        ("split_comparison.csv", "split_accuracy_comparison.png", plot_split_comparison),
        ("tuning.csv", "hyperparameter_tuning.png", plot_hyperparameter_tuning),
        ("model_comparison.csv", "fold_accuracy.png", plot_fold_accuracy),
    ]
    with plt.rc_context(STYLE):
        for csv_file, png_file, plot in tasks:
            plot(pd.read_csv(tables_dir / csv_file), figures_dir / png_file)
            print(f"  Saved {png_file}")


if __name__ == "__main__":
    generate_extra_figures()
