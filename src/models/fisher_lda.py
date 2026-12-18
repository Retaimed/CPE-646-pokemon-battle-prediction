# Fisher linear discriminant for two classes
import numpy as np


def train_fisher_lda(X, y, reg=1e-6):
    X0 = X[y == 0]
    X1 = X[y == 1]
    m0 = np.mean(X0, axis=0)
    m1 = np.mean(X1, axis=0)

    # within-class scatter matrix
    Sw = (X0 - m0).T @ (X0 - m0) + (X1 - m1).T @ (X1 - m1)

    # projection direction w = Sw^-1 (m1 - m0), made length 1
    w = np.linalg.solve(Sw + reg * np.eye(X.shape[1]), m1 - m0)
    w = w / np.linalg.norm(w)

    # threshold is halfway between the two projected class means
    threshold = 0.5 * np.mean(X0 @ w) + 0.5 * np.mean(X1 @ w)
    return w, threshold


def predict_fisher_lda(w, threshold, X):
    return (X @ w - threshold > 0).astype(int)
