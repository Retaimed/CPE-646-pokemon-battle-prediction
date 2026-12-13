"""Back-propagation neural network written from scratch in NumPy.

Follows Rumelhart, Hinton & Williams (1986, Nature 323:533-536):
  * logistic units                         y = 1 / (1 + exp(-x))        eq. (2)
  * squared error                          E = 1/2 * sum (y - d)^2      eq. (3)
  * output delta                           dE/dx = (y - d) y (1 - y)    eq. (5)
  * hidden deltas via the chain rule       dE/dy_i = sum_j dE/dx_j w_ij eq. (7)
  * gradient descent with momentum         dw(t) = -eps dE/dw + a dw(t-1) eq. (9)
Differences from the paper: weights are updated on mini-batches rather than
after a full sweep, and an optional cross-entropy loss is provided.
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class BackpropNN:
    def __init__(self, hidden=(32,), lr=0.5, momentum=0.9, epochs=40,
                 batch_size=128, loss="mse", seed=0):
        self.hidden = tuple(hidden)
        self.lr, self.momentum = lr, momentum
        self.epochs, self.batch_size = epochs, batch_size
        self.loss, self.seed = loss, seed
        self.history = []          # mean squared error per epoch

    def _init_weights(self, n_in):
        rng = np.random.default_rng(self.seed)
        sizes = [n_in, *self.hidden, 1]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            lim = np.sqrt(6.0 / (sizes[i] + sizes[i + 1]))   # small random weights
            self.W.append(rng.uniform(-lim, lim, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))

    def _forward(self, X):
        acts = [X]
        for W, b in zip(self.W, self.b):
            acts.append(_sigmoid(acts[-1] @ W + b))
        return acts

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).reshape(-1, 1)
        n = len(X)
        rng = np.random.default_rng(self.seed + 1)
        self._init_weights(X.shape[1])
        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        L = len(self.W)
        self.history = []

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            sq_err = 0.0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb, yb = X[idx], y[idx]
                m = len(idx)
                acts = self._forward(xb)
                out = acts[-1]
                sq_err += 0.5 * np.sum((out - yb) ** 2)

                # backward pass
                delta = (out - yb) * out * (1 - out) if self.loss == "mse" else (out - yb)
                for l in reversed(range(L)):
                    gW = acts[l].T @ delta / m
                    gb = delta.mean(0)
                    if l > 0:    # propagate before this layer's weights change
                        delta_prev = (delta @ self.W[l].T) * acts[l] * (1 - acts[l])
                    vW[l] = self.momentum * vW[l] - self.lr * gW
                    vb[l] = self.momentum * vb[l] - self.lr * gb
                    self.W[l] += vW[l]
                    self.b[l] += vb[l]
                    if l > 0:
                        delta = delta_prev
            self.history.append(sq_err / n)
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, float))[-1].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
