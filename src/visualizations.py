# Make the four extra report figures from the CSV results
# To run by itself from the project folder:  python -m src.visualizations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")    # save figures without opening a window
import matplotlib.pyplot as plt
from .data_loader import ROOT


# Two bars next to each other for each model, shown as percentages
def plot_two_bars(models, values1, values2, label1, label2, title, ylabel, path):
    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(8.5, 4.8))
    bars1 = plt.bar(x - width / 2, values1 * 100, width, color="gray", label=label1)
    bars2 = plt.bar(x + width / 2, values2 * 100, width, color="teal", label=label2)
    plt.bar_label(bars1, fmt="%.2f%%", padding=3)
    plt.bar_label(bars2, fmt="%.2f%%", padding=3)
    plt.xticks(x, models)
    plt.ylim(0, 115)    # leave room for the numbers
    plt.ylabel(ylabel + " (%)")
    plt.title(title)
    plt.legend(loc="lower center", ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# Order consistency with and without swapping
def plot_order_consistency(table, path):
    before = table[table["order_swapping"] == False]
    after = table[table["order_swapping"] == True]
    plot_two_bars(before["model"], before["order_consistency"].to_numpy(),
                  after["order_consistency"].to_numpy(),
                  "Without swapping", "With swapping",
                  "Order consistency before and after swapping",
                  "Order consistency", path)


# Random battle split compared with the split by Pokemon
def plot_split_comparison(table, path):
    plot_two_bars(table["model"], table["random_battle_split"].to_numpy(),
                  table["split_by_pokemon"].to_numpy(),
                  "Random battle split", "Split by Pokemon",
                  "Accuracy with two kinds of splits", "Accuracy", path)


# Validation accuracy for every k and every number of hidden nodes
def plot_tuning(table, path):
    plt.figure(figsize=(11, 4.5))
    plots = [("KNN", "K-nearest neighbors", "Number of neighbors (k)"),
             ("NN", "Neural network", "Number of hidden nodes")]

    for i in range(2):
        model, title, xlabel = plots[i]
        part = table[table["model"] == model].sort_values("value")
        x = np.arange(len(part))
        acc = part["val_accuracy"].to_numpy() * 100
        best = np.argmax(acc)

        plt.subplot(1, 2, i + 1)
        plt.plot(x, acc, "o-")
        plt.plot(x[best], acc[best], "o", color="teal", markersize=12)
        plt.xticks(x, part["value"])
        plt.title(f"{title} (best = {part['value'].iloc[best]}, {acc[best]:.2f}%)")
        plt.xlabel(xlabel)
        plt.ylabel("Validation accuracy (%)")
        plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# One line per model showing the accuracy of every fold
def plot_fold_accuracy(table, path):
    columns = []
    i = 1
    while "fold" + str(i) in table.columns:
        columns.append("fold" + str(i))
        i += 1
    fold_numbers = np.arange(1, len(columns) + 1)

    plt.figure(figsize=(10, 5))
    for row in range(len(table)):
        acc = table[columns].iloc[row].to_numpy(dtype=float) * 100
        plt.plot(fold_numbers, acc, marker="o", label=table["model"].iloc[row])
    plt.xticks(fold_numbers)
    plt.xlabel("Fold")
    plt.ylabel("Accuracy (%)")
    plt.title(f"Model accuracy across {len(columns)} folds")
    plt.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def generate_extra_figures(tables_dir, figures_dir):
    os.makedirs(figures_dir, exist_ok=True)

    table = pd.read_csv(os.path.join(tables_dir, "position_bias.csv"))
    plot_order_consistency(table, os.path.join(figures_dir, "order_swap_consistency.png"))

    table = pd.read_csv(os.path.join(tables_dir, "split_comparison.csv"))
    plot_split_comparison(table, os.path.join(figures_dir, "split_accuracy_comparison.png"))

    table = pd.read_csv(os.path.join(tables_dir, "tuning.csv"))
    plot_tuning(table, os.path.join(figures_dir, "hyperparameter_tuning.png"))

    table = pd.read_csv(os.path.join(tables_dir, "model_comparison.csv"))
    plot_fold_accuracy(table, os.path.join(figures_dir, "fold_accuracy.png"))
    print("  Saved 4 extra figures")


if __name__ == "__main__":
    generate_extra_figures(os.path.join(ROOT, "results", "tables"),
                           os.path.join(ROOT, "results", "figures"))
