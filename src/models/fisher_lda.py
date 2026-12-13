"""Fisher linear discriminant for two classes."""
import numpy as np


class FisherLDA:
    def __init__(self, reg=1e-6):
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, float)
        X0, X1 = X[y == 0], X[y == 1]
        m0, m1 = X0.mean(0), X1.mean(0)
        Sw = (X0 - m0).T @ (X0 - m0) + (X1 - m1).T @ (X1 - m1)   # within-class scatter
        self.w = np.linalg.solve(Sw + self.reg * np.eye(X.shape[1]), m1 - m0)
        self.w /= np.linalg.norm(self.w)
        self.threshold = 0.5 * (X0 @ self.w).mean() + 0.5 * (X1 @ self.w).mean()
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.w - self.threshold

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
