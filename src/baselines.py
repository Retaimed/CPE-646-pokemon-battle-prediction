# scikit-learn models, only used to compare against our own models
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


def train_logistic_regression(X, y):
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)
    return model


def train_decision_tree(X, y):
    model = DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=0)
    model.fit(X, y)
    return model


# SVMs are very slow on big data, so train on at most max_samples rows
def train_svm(X, y, max_samples=10000, seed=0):
    if len(X) > max_samples:
        random_number = np.random.default_rng(seed)
        idx = random_number.choice(len(X), max_samples, replace=False)
        X = X[idx]
        y = y[idx]
    model = SVC(kernel="rbf", C=1.0, gamma="scale")
    model.fit(X, y)
    return model
