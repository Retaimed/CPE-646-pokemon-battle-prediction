"""Run the whole project:  python main.py   (add --quick for a fast smoke test)

Outputs go to results/tables/*.csv and results/figures/*.png
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_data, first_position_win_rate, ROOT
from src.features import FeatureBuilder
from src.split import pokemon_folds
from src.evaluate import cross_validate, summarize, random_split_eval, tune
from src.ablation import run_ablation
from src.baselines import baseline_factories
from src.models.knn import KNN
from src.models.backprop_nn import BackpropNN
from src.models.gaussian_bayes import GaussianBayes
from src.models.fisher_lda import FisherLDA

TABLES = os.path.join(ROOT, "results", "tables")
FIGS = os.path.join(ROOT, "results", "figures")


def save_confusions(res, names, path):
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        cm = res[n]["cm"]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred: 1st loses", "pred: 1st wins"])
        ax.set_yticklabels(["true: 1st loses", "true: 1st wins"])
        ax.set_title(n)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="raw", choices=["raw", "diff"],
                    help="raw: stats of both Pokemon; diff: stat differences")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="small/fast run for testing")
    ap.add_argument("--no-svm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.folds = 8, 3

    os.makedirs(TABLES, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    t_start = time.time()

    # ---------------------------------------------------------------- data
    pokemon, a, b, y = load_data()
    n_pokemon = len(pokemon)
    print(f"{n_pokemon} Pokemon, {len(y)} battles")
    rate = first_position_win_rate(y)
    print(f"First-position check: the first-listed Pokemon wins {rate:.4f} of battles")
    pd.DataFrame([dict(n_pokemon=n_pokemon, n_battles=len(y), first_pokemon_win_rate=rate)]
                 ).to_csv(os.path.join(TABLES, "data_summary.csv"), index=False)

    fb = FeatureBuilder(pokemon, mode=args.mode)
    folds = pokemon_folds(n_pokemon, args.folds, seed=args.seed)
    print(f"Feature mode={args.mode}, {len(fb.names)} features; "
          f"{args.folds}-fold CV grouped by Pokemon")

    # ------------------------------------------------------------ tuning
    print("\n[1/5] Tuning k (KNN) and hidden units (NN) on a validation set of Pokemon")
    nn_kw = dict(epochs=args.epochs, seed=args.seed)
    best_k, knn_acc, best_h, nn_acc = tune(fb, a, b, y, folds, n_pokemon, nn_kwargs=nn_kw)
    print("  KNN val acc by k:", {k: round(v, 4) for k, v in knn_acc.items()}, "-> k =", best_k)
    print("  NN  val acc by hidden units:", {k: round(v, 4) for k, v in nn_acc.items()}, "-> h =", best_h)
    pd.DataFrame([dict(model="KNN", param="k", value=k, val_accuracy=v) for k, v in knn_acc.items()] +
                 [dict(model="NN", param="hidden", value=k, val_accuracy=v) for k, v in nn_acc.items()]
                 ).to_csv(os.path.join(TABLES, "tuning.csv"), index=False)

    factories = {
        "BackpropNN": lambda: BackpropNN(hidden=(best_h,), **nn_kw),
        "KNN": lambda: KNN(k=best_k),
        "GaussianBayes": lambda: GaussianBayes(),
        "FisherLDA": lambda: FisherLDA(),
        **baseline_factories(include_svm=not args.no_svm),
    }

    # ------------------------------------------------- main comparison
    print("\n[2/5] Main comparison (test Pokemon never seen in training)")
    res = cross_validate(factories, fb, a, b, y, folds, n_pokemon, swap=True)
    table = summarize(res)
    table.to_csv(os.path.join(TABLES, "model_comparison.csv"), index=False)
    print("\n", table[["model", "accuracy_mean", "accuracy_std", "order_consistency"]].round(4).to_string(index=False))
    save_confusions(res, ["BackpropNN", "KNN"], os.path.join(FIGS, "confusion_matrices.png"))
    for n in ["BackpropNN", "KNN"]:
        print(f"\nConfusion matrix summed over folds: {n}\n{res[n]['cm']}")

    plt.figure(figsize=(8, 4))
    plt.bar(table["model"], table["accuracy_mean"], yerr=table["accuracy_std"], capsize=4)
    plt.ylim(max(0.4, table["accuracy_mean"].min() - 0.05), 1.0)
    plt.ylabel("accuracy on unseen Pokemon"); plt.xticks(rotation=25, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "model_comparison.png"), dpi=150); plt.close()

    nn0 = res["BackpropNN"]["model0"]
    plt.figure(figsize=(5, 3.5))
    plt.plot(range(1, len(nn0.history) + 1), nn0.history)
    plt.xlabel("epoch"); plt.ylabel("training squared error (per battle)")
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "nn_training_curve.png"), dpi=150); plt.close()

    # -------------------------------------------- first-position bias
    print("\n[3/5] First-position bias: with vs without order swapping")
    bias_models = {k: factories[k] for k in ["BackpropNN", "KNN", "LogisticRegression"]}
    rows = []
    for swap in (False, True):
        r = cross_validate(bias_models, fb, a, b, y, folds, n_pokemon, swap=swap, verbose=False)
        for n, v in r.items():
            rows.append(dict(order_swapping=swap, model=n, accuracy=np.mean(v["acc"]),
                             order_consistency=np.mean(v["consistency"]),
                             predicted_first_wins=np.mean(v["first_rate"])))
    bias = pd.DataFrame(rows)
    bias.to_csv(os.path.join(TABLES, "position_bias.csv"), index=False)
    print(bias.round(4).to_string(index=False))

    # --------------------------------- pokemon split vs random split
    print("\n[4/5] Split by Pokemon vs ordinary random battle split")
    rand = random_split_eval(bias_models, fb, a, b, y, seed=args.seed)
    cmp_rows = [dict(model=n, random_battle_split=rand[n],
                     split_by_pokemon=float(table.loc[table.model == n, "accuracy_mean"].iloc[0]))
                for n in bias_models]
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(os.path.join(TABLES, "split_comparison.csv"), index=False)
    print(cmp_df.round(4).to_string(index=False))

    # ---------------------------------------------------- ablation
    print("\n[5/5] Feature ablation (remove one feature group at a time)")
    abl_models = {k: factories[k] for k in ["BackpropNN", "LogisticRegression"]}
    abl = run_ablation(abl_models, fb, a, b, y, folds, n_pokemon)
    abl.to_csv(os.path.join(TABLES, "ablation.csv"), index=False)
    piv = abl.pivot(index="removed", columns="model", values="drop_vs_full")
    print("\nAccuracy DROP when the group is removed (bigger = more important):")
    print(piv.round(4).sort_values("BackpropNN", ascending=False).to_string())
    sub = abl[(abl.model == "BackpropNN") & (abl.removed != "(none - full model)")].sort_values("drop_vs_full")
    plt.figure(figsize=(6, 4))
    plt.barh(sub["removed"], sub["drop_vs_full"])
    plt.xlabel("accuracy drop when removed (BackpropNN)")
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, "ablation.png"), dpi=150); plt.close()

    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. See results/tables and results/figures.")


if __name__ == "__main__":
    main()
