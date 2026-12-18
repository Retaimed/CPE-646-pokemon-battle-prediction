# Evaluation: accuracy, confusion matrix, cross-validation and tuning
import time
import numpy as np
import pandas as pd
from .features import build_features, keep_columns, get_mean_std, standardize, augment_swap
from .split import split_battles, validation_split, random_battle_split
from .models.knn import predict_knn, knn_accuracy_for_ks
from .models.backprop_nn import train_backprop_nn, predict_backprop_nn
from .models.gaussian_bayes import train_gaussian_bayes, predict_gaussian_bayes
from .models.fisher_lda import train_fisher_lda, predict_fisher_lda
from .baselines import train_logistic_regression, train_decision_tree, train_svm


def accuracy(y, predicted):
    return float(np.mean(y == predicted))


# Rows = true class (0 = first loses, 1 = first wins), columns = predicted class
def confusion_matrix(y, predicted):
    cm = np.zeros((2, 2), dtype=int)
    for true_class in [0, 1]:
        for predicted_class in [0, 1]:
            count = np.sum((y == true_class) & (predicted == predicted_class))
            cm[true_class, predicted_class] = count
    return cm


# Train the model with this name, then classify the normal and swapped test sets
def train_and_predict(name, X, y, X_test, X_swap, settings):
    network = None    # only the neural network returns something to plot

    if name == "BackpropNN":
        network = train_backprop_nn(X, y, Nh=settings["Nh"], epochs=settings["epochs"],
                                    seed=settings["seed"])
        predicted = predict_backprop_nn(network, X_test)
        swapped = predict_backprop_nn(network, X_swap)
    elif name == "KNN":
        predicted = predict_knn(X, y, X_test, settings["k"])
        swapped = predict_knn(X, y, X_swap, settings["k"])
    elif name == "GaussianBayes":
        classes = train_gaussian_bayes(X, y)
        predicted = predict_gaussian_bayes(classes, X_test)
        swapped = predict_gaussian_bayes(classes, X_swap)
    elif name == "FisherLDA":
        w, threshold = train_fisher_lda(X, y)
        predicted = predict_fisher_lda(w, threshold, X_test)
        swapped = predict_fisher_lda(w, threshold, X_swap)
    else:
        # the three scikit-learn models all work the same way
        if name == "LogisticRegression":
            model = train_logistic_regression(X, y)
        elif name == "DecisionTree":
            model = train_decision_tree(X, y)
        elif name == "SVM (RBF)":
            model = train_svm(X, y)
        else:
            raise ValueError("Unknown model: " + name)
        predicted = model.predict(X_test)
        swapped = model.predict(X_swap)

    return predicted, swapped, network


# Make the standardized training and test matrices
# X_swap is the test set with the two Pokemon switched
def prepare(data, train_idx, test_idx, swap=True, drop_group=None):
    stats, M, a, b, y, mode = data

    a_train = a[train_idx]
    b_train = b[train_idx]
    y_train = y[train_idx]
    if swap:
        a_train, b_train, y_train = augment_swap(a_train, b_train, y_train)

    keep = keep_columns(mode, drop_group)
    X_train = build_features(stats, M, a_train, b_train, mode)[:, keep]
    X_test = build_features(stats, M, a[test_idx], b[test_idx], mode)[:, keep]
    X_swap = build_features(stats, M, b[test_idx], a[test_idx], mode)[:, keep]

    # standardize everything with the TRAINING mean and std
    mu_x, std_x = get_mean_std(X_train)
    X_train = standardize(X_train, mu_x, std_x)
    X_test = standardize(X_test, mu_x, std_x)
    X_swap = standardize(X_swap, mu_x, std_x)
    return X_train, y_train, X_test, y[test_idx], X_swap


# Cross-validation where each fold's Pokemon are never seen in training
def cross_validate(model_names, data, folds, n_pokemon, settings, swap=True,
                   drop_group=None, verbose=True):
    a = data[2]
    b = data[3]

    results = {}
    for name in model_names:
        results[name] = {"acc": [], "cm": np.zeros((2, 2), dtype=int),
                         "consistency": [], "first_rate": [], "network": None}

    for i in range(len(folds)):
        train_idx, test_idx = split_battles(a, b, folds[i], n_pokemon)
        X_train, y_train, X_test, y_test, X_swap = prepare(data, train_idx, test_idx,
                                                           swap, drop_group)
        for name in model_names:
            start = time.time()
            predicted, swapped, network = train_and_predict(name, X_train, y_train,
                                                            X_test, X_swap, settings)
            r = results[name]
            r["acc"].append(accuracy(y_test, predicted))
            r["cm"] += confusion_matrix(y_test, predicted)
            # consistent = the answer flips when the two Pokemon are switched
            r["consistency"].append(float(np.mean(predicted == 1 - swapped)))
            r["first_rate"].append(float(np.mean(predicted)))
            if i == 0:
                r["network"] = network    # saved for the training curve
            if verbose:
                print(f"  fold {i+1}/{len(folds)} {name:<20s} acc={r['acc'][-1]:.4f} "
                      f"(train={len(y_train)}, test={len(y_test)}, "
                      f"{time.time()-start:.1f}s)", flush=True)

    return results


# Make a table with one row per model
def summarize(results):
    rows = []
    for name in results:
        r = results[name]
        row = {"model": name,
               "accuracy_mean": np.mean(r["acc"]),
               "accuracy_std": np.std(r["acc"]),
               "order_consistency": np.mean(r["consistency"]),
               "predicted_first_wins": np.mean(r["first_rate"])}
        for i in range(len(r["acc"])):
            row["fold" + str(i + 1)] = r["acc"][i]
        rows.append(row)
    return pd.DataFrame(rows)


# Ordinary random battle split (Pokemon show up in both train and test)
def random_split_eval(model_names, data, settings, seed=0):
    y = data[4]
    train_idx, test_idx = random_battle_split(len(y), 0.2, seed)
    X_train, y_train, X_test, y_test, X_swap = prepare(data, train_idx, test_idx)

    results = {}
    for name in model_names:
        predicted, swapped, network = train_and_predict(name, X_train, y_train,
                                                        X_test, X_swap, settings)
        results[name] = accuracy(y_test, predicted)
    return results


# Pick k for KNN and the number of hidden nodes for the neural network,
# using validation Pokemon taken from fold 0's training Pokemon
def tune(data, folds, n_pokemon, epochs, seed):
    a = data[2]
    b = data[3]
    train_idx, val_idx = validation_split(a, b, folds[0], n_pokemon)
    X_train, y_train, X_val, y_val, X_swap = prepare(data, train_idx, val_idx)

    knn_acc = knn_accuracy_for_ks(X_train, y_train, X_val, y_val,
                                  [1, 3, 5, 7, 9, 15, 25, 41])
    best_k = max(knn_acc, key=knn_acc.get)    # k with the highest accuracy

    nn_acc = {}
    for Nh in [4, 8, 16, 32, 64]:
        network = train_backprop_nn(X_train, y_train, Nh=Nh, epochs=epochs, seed=seed)
        nn_acc[Nh] = accuracy(y_val, predict_backprop_nn(network, X_val))
    best_Nh = max(nn_acc, key=nn_acc.get)

    return best_k, knn_acc, best_Nh, nn_acc
