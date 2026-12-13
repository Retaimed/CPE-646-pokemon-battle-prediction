"""K-nearest neighbours (Euclidean distance, majority vote), from scratch."""
import numpy as np


class KNN:
    def __init__(self, k=5, chunk=512):
        self.k, self.chunk = k, chunk

    def fit(self, X, y):
        self.X = np.asarray(X, np.float32)
        self.y = np.asarray(y, np.int8)
        self.sq = (self.X ** 2).sum(1)
        return self

    def neighbor_labels(self, X, kmax):
        """Labels of the kmax nearest training points, sorted nearest first."""
        X = np.asarray(X, np.float32)
        out = np.empty((len(X), kmax), np.int8)
        for s in range(0, len(X), self.chunk):
            xb = X[s:s + self.chunk]
            d2 = (xb ** 2).sum(1)[:, None] + self.sq[None, :] - 2.0 * (xb @ self.X.T)
            idx = np.argpartition(d2, kmax - 1, axis=1)[:, :kmax]
            order = np.argsort(np.take_along_axis(d2, idx, 1), axis=1)
            idx = np.take_along_axis(idx, order, 1)
            out[s:s + len(xb)] = self.y[idx]
        return out

    def predict_proba(self, X):
        return self.neighbor_labels(X, self.k).mean(1)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)   # use odd k to avoid ties

    def accuracy_for_ks(self, X, y, ks):
        """Validation accuracy for several k at once (one neighbour search)."""
        nl = self.neighbor_labels(X, max(ks))
        return {k: float(((nl[:, :k].mean(1) > 0.5).astype(int) == y).mean()) for k in ks}
