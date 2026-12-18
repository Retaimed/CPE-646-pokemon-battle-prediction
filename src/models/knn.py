# K-nearest neighbors (Euclidean distance, majority vote)
import numpy as np


# For every test sample, find the labels of its kmax nearest training samples
# (nearest first). The work is done in chunks so we do not run out of memory
def neighbor_labels(X_train, y_train, X_test, kmax, chunk=512):
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int8)
    train_sq = np.sum(X_train ** 2, axis=1)
    labels = np.zeros((len(X_test), kmax), dtype=np.int8)

    for start in range(0, len(X_test), chunk):
        x = X_test[start:start + chunk]

        # squared distance: ||x - t||^2 = ||x||^2 + ||t||^2 - 2 x.t
        x_sq = np.sum(x ** 2, axis=1).reshape(-1, 1)
        d2 = x_sq + train_sq - 2.0 * (x @ X_train.T)

        # pick the kmax smallest distances, then sort just those
        idx = np.argpartition(d2, kmax - 1, axis=1)[:, :kmax]
        order = np.argsort(np.take_along_axis(d2, idx, axis=1), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        labels[start:start + len(x)] = y_train[idx]

    return labels


# Majority vote of the k neighbors (use an odd k so there are no ties)
def predict_knn(X_train, y_train, X_test, k=5):
    labels = neighbor_labels(X_train, y_train, X_test, k)
    return (labels.mean(axis=1) > 0.5).astype(int)


# Accuracy for several values of k, searching for neighbors only once
def knn_accuracy_for_ks(X_train, y_train, X_test, y_test, ks):
    labels = neighbor_labels(X_train, y_train, X_test, max(ks))
    results = {}
    for k in ks:
        predicted = (labels[:, :k].mean(axis=1) > 0.5).astype(int)
        results[k] = float(np.mean(predicted == y_test))
    return results
