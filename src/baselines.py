"""scikit-learn baselines used only for comparison with our own models."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


class SubsampledSVM:
    """RBF SVM trained on at most max_samples rows (SVMs scale poorly with n)."""

    def __init__(self, max_samples=10000, seed=0):
        self.max_samples, self.seed = max_samples, seed
        self.clf = SVC(kernel="rbf", C=1.0, gamma="scale")

    def fit(self, X, y):
        if len(X) > self.max_samples:
            idx = np.random.default_rng(self.seed).choice(len(X), self.max_samples, replace=False)
            X, y = X[idx], y[idx]
            
        self.clf.fit(X, y)
        return self

    def predict(self, X):
        return self.clf.predict(X)


def baseline_factories(include_svm=True):
    f = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=2000),
        "DecisionTree": lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=0),
    }
    if include_svm:
        f["SVM (RBF)"] = lambda: SubsampledSVM()
    return f
