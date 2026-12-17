"""Evaluation: accuracy, confusion matrices, grouped cross-validation, tuning."""
import time
import numpy as np
import pandas as pd
from .features import Standardizer, augment_swap
from .split import split_battles, validation_split, random_battle_split
from .models.knn import KNN
from .models.backprop_nn import BackpropNN


def accuracy(y, p):
    return float(np.mean(y == p))


def confusion_matrix(y, p):
    """Rows = true class (0 = first loses, 1 = first wins), columns = predicted."""
    cm = np.zeros((2, 2), int)

    for t in (0, 1):
        for q in (0, 1):
            cm[t, q] = int(np.sum((y == t) & (p == q)))

    return cm


def prepare(fb, a, b, y, train_idx, test_idx, swap=True, drop_group=None):
    """Build standardised train/test matrices. Test is also provided with the
    two Pokemon swapped, to measure order consistency."""
    a_tr, b_tr, y_tr = a[train_idx], b[train_idx], y[train_idx]

    if swap:
        a_tr, b_tr, y_tr = augment_swap(a_tr, b_tr, y_tr)

    keep = fb.keep_columns(drop_group)
    Xtr = fb.build(a_tr, b_tr)[:, keep]
    Xte = fb.build(a[test_idx], b[test_idx])[:, keep]
    Xsw = fb.build(b[test_idx], a[test_idx])[:, keep]
    sc = Standardizer().fit(Xtr)

    return dict(Xtr=sc.transform(Xtr), ytr=y_tr, Xte=sc.transform(Xte), yte=y[test_idx], Xsw=sc.transform(Xsw))


def cross_validate(factories, fb, a, b, y, folds, n_pokemon, swap=True,
                   drop_group=None, verbose=True):
    """Pokemon-grouped k-fold CV: each fold's Pokemon are unseen during training."""
    res = {n: dict(acc=[], cm=np.zeros((2, 2), int), consistency=[], first_rate=[],
                   model0=None) for n in factories}
    
    for i, test_p in enumerate(folds):
        tr, te = split_battles(a, b, test_p, n_pokemon)
        d = prepare(fb, a, b, y, tr, te, swap, drop_group)

        for name, make in factories.items():
            t0 = time.time()
            m = make().fit(d["Xtr"], d["ytr"])
            p, p_sw = m.predict(d["Xte"]), m.predict(d["Xsw"])
            r = res[name]
            r["acc"].append(accuracy(d["yte"], p))
            r["cm"] += confusion_matrix(d["yte"], p)
            r["consistency"].append(float(np.mean(p == 1 - p_sw)))
            r["first_rate"].append(float(np.mean(p)))

            if i == 0:
                r["model0"] = m
            if verbose:
                print(f"  fold {i+1}/{len(folds)} {name:<20s} acc={r['acc'][-1]:.4f} "
                      f"(train={len(d['ytr'])}, test={len(te)}, {time.time()-t0:.1f}s)", flush=True)
                
    return res


def summarize(res):
    rows = []

    for name, r in res.items():
        rows.append(dict(model=name, accuracy_mean=np.mean(r["acc"]), accuracy_std=np.std(r["acc"]),
                         order_consistency=np.mean(r["consistency"]),
                         predicted_first_wins=np.mean(r["first_rate"]),
                         **{f"fold{i+1}": v for i, v in enumerate(r["acc"])}))
        
    return pd.DataFrame(rows)


def random_split_eval(factories, fb, a, b, y, seed=0):
    """Ordinary random battle split (Pokemon appear in both train and test)."""
    tr, te = random_battle_split(len(y), 0.2, seed)
    d = prepare(fb, a, b, y, tr, te, swap=True)

    return {n: accuracy(d["yte"], make().fit(d["Xtr"], d["ytr"]).predict(d["Xte"]))
            for n, make in factories.items()}


def tune(fb, a, b, y, folds, n_pokemon, ks=(1, 3, 5, 7, 9, 15, 25, 41),
         hidden_options=(4, 8, 16, 32, 64), nn_kwargs=None):
    """Pick k for KNN and hidden-layer size for the NN on a validation set of
    Pokemon carved out of fold 0's TRAINING Pokemon (the test Pokemon stay untouched)."""
    nn_kwargs = nn_kwargs or {}
    tr, va = validation_split(a, b, folds[0], n_pokemon)
    d = prepare(fb, a, b, y, tr, va, swap=True)
    knn_acc = KNN().fit(d["Xtr"], d["ytr"]).accuracy_for_ks(d["Xte"], d["yte"], list(ks))
    best_k = max(knn_acc, key=knn_acc.get)
    nn_acc = {}

    for h in hidden_options:
        m = BackpropNN(hidden=(h,), **nn_kwargs).fit(d["Xtr"], d["ytr"])
        nn_acc[h] = accuracy(d["yte"], m.predict(d["Xte"]))
    best_h = max(nn_acc, key=nn_acc.get)

    return best_k, knn_acc, best_h, nn_acc
