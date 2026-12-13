"""Gaussian Bayes classifier with maximum-likelihood (full covariance) estimates."""
import numpy as np


class GaussianBayes:
    def __init__(self, reg=1e-6):
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.params = []
        for c in (0, 1):
            Xc = X[y == c]
            mu = Xc.mean(0)
            d = Xc - mu
            cov = d.T @ d / len(Xc) + self.reg * np.eye(X.shape[1])   # MLE (divide by N)
            _, logdet = np.linalg.slogdet(cov)
            self.params.append((mu, np.linalg.inv(cov), logdet, np.log(len(Xc) / len(X))))
        return self

    def _log_scores(self, X):
        X = np.asarray(X, float)
        s = []
        for mu, inv, logdet, logprior in self.params:
            d = X - mu
            s.append(-0.5 * np.einsum("ij,jk,ik->i", d, inv, d) - 0.5 * logdet + logprior)
        return np.column_stack(s)

    def predict_proba(self, X):
        s = self._log_scores(X)
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        return (p / p.sum(1, keepdims=True))[:, 1]

    def predict(self, X):
        return self._log_scores(X).argmax(1)
