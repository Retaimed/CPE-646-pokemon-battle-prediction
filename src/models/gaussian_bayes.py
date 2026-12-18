# Gaussian Bayes classifier with maximum likelihood estimates (full covariance)
import numpy as np


# For each class find the mean, covariance and prior
def train_gaussian_bayes(X, y, reg=1e-6):
    classes = []
    for c in [0, 1]:
        Xc = X[y == c]
        mu = np.mean(Xc, axis=0)
        diff = Xc - mu
        # MLE covariance divides by N. reg keeps the matrix invertible
        cov = diff.T @ diff / len(Xc) + reg * np.eye(X.shape[1])
        sign, logdet = np.linalg.slogdet(cov)
        log_prior = np.log(len(Xc) / len(X))
        classes.append((mu, np.linalg.inv(cov), logdet, log_prior))
    return classes


# Pick the class with the largest discriminant function g(x)
def predict_gaussian_bayes(classes, X):
    scores = []
    for mu, cov_inv, logdet, log_prior in classes:
        diff = X - mu
        distance = np.sum((diff @ cov_inv) * diff, axis=1)    # one value per row
        g = -0.5 * distance - 0.5 * logdet + log_prior
        scores.append(g)
    return np.argmax(np.column_stack(scores), axis=1)
