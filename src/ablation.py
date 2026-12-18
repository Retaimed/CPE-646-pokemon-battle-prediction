# Feature ablation: remove one feature group at a time and measure accuracy again
import numpy as np
import pandas as pd
from .features import GROUPS
from .evaluate import cross_validate


def run_ablation(model_names, data, folds, n_pokemon, settings):
    rows = []
    full_accuracy = {}    # accuracy with all the features

    # None means "remove nothing", and it has to run first
    for group in [None] + GROUPS:
        if group is None:
            label = "(none - full model)"
        else:
            label = group
        print("ablation: removing", label, flush=True)

        results = cross_validate(model_names, data, folds, n_pokemon, settings,
                                 drop_group=group, verbose=False)
        for name in model_names:
            acc = float(np.mean(results[name]["acc"]))
            if group is None:
                full_accuracy[name] = acc
            rows.append({"removed": label,
                         "model": name,
                         "accuracy": acc,
                         "accuracy_std": float(np.std(results[name]["acc"])),
                         "drop_vs_full": full_accuracy[name] - acc})

    return pd.DataFrame(rows)
