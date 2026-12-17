"""Feature ablation: remove one feature group at a time and re-measure accuracy."""
import numpy as np
import pandas as pd
from .features import GROUPS
from .evaluate import cross_validate


def run_ablation(factories, fb, a, b, y, folds, n_pokemon, swap=True):
    rows, full = [], {}

    for g in [None] + GROUPS:
        label = "(none - full model)" if g is None else g
        print(f"ablation: removing {label}", flush=True)
        res = cross_validate(factories, fb, a, b, y, folds, n_pokemon, swap=swap,
                             drop_group=g, verbose=False)
        
        for name, r in res.items():
            acc = float(np.mean(r["acc"]))
            
            if g is None:
                full[name] = acc
            rows.append(dict(removed=label, model=name, accuracy=acc,
                             accuracy_std=float(np.std(r["acc"])),
                             drop_vs_full=full[name] - acc))
    return pd.DataFrame(rows)
