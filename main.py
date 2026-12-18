# Run the whole project:   python main.py
# Quick test run:          python main.py --quick
# Results are saved in results/tables (CSV) and results/figures (PNG)
import argparse
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")    # save figures without opening a window
import matplotlib.pyplot as plt

from src.data_loader import load_data, ROOT
from src.features import BASE, feature_names
from src.type_chart import matchup_matrix
from src.split import pokemon_folds
from src.evaluate import cross_validate, summarize, random_split_eval, tune
from src.ablation import run_ablation
from src.visualizations import generate_extra_figures

TABLES = os.path.join(ROOT, "results", "tables")
FIGS = os.path.join(ROOT, "results", "figures")


# Draw the confusion matrices side by side
def save_confusions(results, names, path):
    plt.figure(figsize=(4.2 * len(names), 4))
    for n in range(len(names)):
        cm = results[names[n]]["cm"]
        plt.subplot(1, len(names), n + 1)
        plt.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                if cm[i, j] > cm.max() / 2:
                    color = "white"    # white text on dark squares
                else:
                    color = "black"
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
        plt.xticks([0, 1], ["pred: 1st loses", "pred: 1st wins"])
        plt.yticks([0, 1], ["true: 1st loses", "true: 1st wins"])
        plt.title(names[n])
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    # Settings that can be typed on the command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="raw", choices=["raw", "diff"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-svm", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.quick:
        args.epochs = 8
        args.folds = 3

    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    start_time = time.time()

    # Load the data
    pokemon, a, b, y = load_data()
    n_pokemon = len(pokemon)
    print(n_pokemon, "Pokemon,", len(y), "battles")

    # How often does the first Pokemon win? (0.5 would mean no bias)
    win_rate = float(np.mean(y))
    print(f"The first-listed Pokemon wins {win_rate:.4f} of battles")
    summary = pd.DataFrame([{"n_pokemon": n_pokemon, "n_battles": len(y),
                             "first_pokemon_win_rate": win_rate}])
    summary.to_csv(os.path.join(TABLES, "data_summary.csv"), index=False)

    stats = pokemon[BASE].to_numpy(dtype=float)
    M = matchup_matrix(pokemon["Type 1"], pokemon["Type 2"])
    data = (stats, M, a, b, y, args.mode)    # everything needed to build features
    folds = pokemon_folds(n_pokemon, args.folds, seed=args.seed)
    names, groups = feature_names(args.mode)
    print(f"Feature mode={args.mode}, {len(names)} features, {args.folds}-fold CV")

    # Step 1: tuning
    print("\n[1/5] Tuning k (KNN) and hidden nodes (NN)")
    best_k, knn_acc, best_Nh, nn_acc = tune(data, folds, n_pokemon, args.epochs, args.seed)
    print("  best k =", best_k)
    print("  best number of hidden nodes =", best_Nh)

    rows = []
    for k in knn_acc:
        rows.append({"model": "KNN", "param": "k", "value": k, "val_accuracy": knn_acc[k]})
    for Nh in nn_acc:
        rows.append({"model": "NN", "param": "hidden", "value": Nh, "val_accuracy": nn_acc[Nh]})
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "tuning.csv"), index=False)

    settings = {"k": best_k, "Nh": best_Nh, "epochs": args.epochs, "seed": args.seed}
    model_names = ["BackpropNN", "KNN", "GaussianBayes", "FisherLDA",
                   "LogisticRegression", "DecisionTree"]
    if not args.no_svm:
        model_names.append("SVM (RBF)")

    # Step 2: main comparison
    print("\n[2/5] Main comparison (test Pokemon never seen in training)")
    results = cross_validate(model_names, data, folds, n_pokemon, settings)
    table = summarize(results)
    table.to_csv(os.path.join(TABLES, "model_comparison.csv"), index=False)
    columns = ["model", "accuracy_mean", "accuracy_std", "order_consistency"]
    print(table[columns].round(4).to_string(index=False))

    save_confusions(results, ["BackpropNN", "KNN"],
                    os.path.join(FIGS, "confusion_matrices.png"))
    for name in ["BackpropNN", "KNN"]:
        print("\nConfusion matrix summed over folds:", name)
        print(results[name]["cm"])

    # Bar chart of the accuracy of every model
    plt.figure(figsize=(8, 4))
    plt.bar(table["model"], table["accuracy_mean"], yerr=table["accuracy_std"], capsize=4)
    plt.ylim(max(0.4, table["accuracy_mean"].min() - 0.05), 1.0)
    plt.ylabel("accuracy on unseen Pokemon")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "model_comparison.png"), dpi=150)
    plt.close()

    # Training curve of the neural network (from the first fold)
    history = results["BackpropNN"]["network"]["history"]
    plt.figure(figsize=(5, 3.5))
    plt.plot(range(1, len(history) + 1), history)
    plt.xlabel("epoch")
    plt.ylabel("training squared error (per battle)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "nn_training_curve.png"), dpi=150)
    plt.close()

    # Step 3: does order swapping remove the first-position bias?
    print("\n[3/5] First-position bias: with vs without order swapping")
    bias_models = ["BackpropNN", "KNN", "LogisticRegression"]
    rows = []
    for swap in [False, True]:
        r = cross_validate(bias_models, data, folds, n_pokemon, settings,
                           swap=swap, verbose=False)
        for name in bias_models:
            rows.append({"order_swapping": swap,
                         "model": name,
                         "accuracy": np.mean(r[name]["acc"]),
                         "order_consistency": np.mean(r[name]["consistency"]),
                         "predicted_first_wins": np.mean(r[name]["first_rate"])})
    bias = pd.DataFrame(rows)
    bias.to_csv(os.path.join(TABLES, "position_bias.csv"), index=False)
    print(bias.round(4).to_string(index=False))

    # Step 4: split by Pokemon vs random split
    print("\n[4/5] Split by Pokemon vs random battle split")
    random_results = random_split_eval(bias_models, data, settings, seed=args.seed)
    rows = []
    for name in bias_models:
        rows.append({"model": name,
                     "random_battle_split": random_results[name],
                     "split_by_pokemon": float(np.mean(results[name]["acc"]))})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(TABLES, "split_comparison.csv"), index=False)
    print(comparison.round(4).to_string(index=False))

    # Step 5: ablation
    print("\n[5/5] Feature ablation (remove one feature group at a time)")
    ablation = run_ablation(["BackpropNN", "LogisticRegression"], data, folds,
                            n_pokemon, settings)
    ablation.to_csv(os.path.join(TABLES, "ablation.csv"), index=False)

    drops = ablation.pivot(index="removed", columns="model", values="drop_vs_full")
    print("\nAccuracy DROP when the group is removed (bigger = more important):")
    print(drops.round(4).sort_values("BackpropNN", ascending=False).to_string())

    nn_rows = ablation[(ablation["model"] == "BackpropNN")
                       & (ablation["removed"] != "(none - full model)")]
    nn_rows = nn_rows.sort_values("drop_vs_full")
    plt.figure(figsize=(6, 4))
    plt.barh(nn_rows["removed"], nn_rows["drop_vs_full"])
    plt.xlabel("accuracy drop when removed (BackpropNN)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "ablation.png"), dpi=150)
    plt.close()

    print("\nGenerating additional figures")
    generate_extra_figures(TABLES, FIGS)

    minutes = (time.time() - start_time) / 60
    print(f"\nDone in {minutes:.1f} min. See results/tables and results/figures.")


if __name__ == "__main__":
    main()
