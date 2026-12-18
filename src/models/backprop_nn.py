# Backpropagation neural network with one hidden layer, written with NumPy
# Follows Rumelhart, Hinton & Williams (1986, Nature 323:533-536):
#   logistic units                  y = 1 / (1 + exp(-x))          eq. (2)
#   squared error                   E = 1/2 * sum (y - d)^2        eq. (3)
#   output delta                    dE/dx = (y - d) y (1 - y)      eq. (5)
#   hidden delta (chain rule)       dE/dy_i = sum_j dE/dx_j w_ij   eq. (7)
#   gradient descent with momentum  dw(t) = -eps dE/dw + a dw(t-1) eq. (9)
# Different from the paper: we update the weights on mini-batches, and
# cross-entropy loss can be used instead of squared error
import numpy as np


# Activation function (sigmoid)
def f(net):
    net = np.clip(net, -30, 30)    # stops exp() from overflowing
    return 1.0 / (1.0 + np.exp(-net))


# Forward pass: returns hidden node output y and output node output z
def forward(network, X):
    y = f(X @ network["w_ih"] + network["b_h"])
    z = f(y @ network["w_ho"] + network["b_o"])
    return y, z


def train_backprop_nn(X, T, Nh=32, eta=0.5, momentum=0.9, epochs=40,
                      batch_size=128, loss="mse", seed=0):
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float).reshape(-1, 1)    # one target per row
    n = X.shape[0]    # number of training samples
    Ni = X.shape[1]   # number of input nodes
    No = 1            # number of output nodes

    # Initialize the weights with small random numbers, and the biases with zero
    random_number = np.random.default_rng(seed)
    limit_h = np.sqrt(6.0 / (Ni + Nh))
    limit_o = np.sqrt(6.0 / (Nh + No))
    network = {}
    network["w_ih"] = random_number.uniform(-limit_h, limit_h, (Ni, Nh))
    network["w_ho"] = random_number.uniform(-limit_o, limit_o, (Nh, No))
    network["b_h"] = np.zeros(Nh)
    network["b_o"] = np.zeros(No)

    # The last change of each weight, used for momentum
    change = {}
    for key in network:
        change[key] = np.zeros_like(network[key])

    random_number = np.random.default_rng(seed + 1)    # used to shuffle the data
    history = []    # training error of every epoch

    for epoch in range(epochs):
        order = random_number.permutation(n)
        sq_err = 0.0

        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            x = X[idx]
            t = T[idx]
            m = len(idx)    # size of this mini-batch

            y, z = forward(network, x)
            sq_err += 0.5 * np.sum((z - t) ** 2)

            # Sensitivity of the output node
            if loss == "mse":
                delta_k = (z - t) * z * (1 - z)
            else:
                delta_k = z - t

            # Sensitivity of the hidden nodes (computed BEFORE w_ho changes)
            delta_j = (delta_k @ network["w_ho"].T) * y * (1 - y)

            # Average gradient over the mini-batch
            gradient = {}
            gradient["w_ho"] = y.T @ delta_k / m
            gradient["b_o"] = delta_k.mean(axis=0)
            gradient["w_ih"] = x.T @ delta_j / m
            gradient["b_h"] = delta_j.mean(axis=0)

            # Update the weights with momentum
            for key in network:
                change[key] = momentum * change[key] - eta * gradient[key]
                network[key] = network[key] + change[key]

        history.append(sq_err / n)

    network["history"] = history
    return network


# Class 1 if the output is at least 0.5
def predict_backprop_nn(network, X):
    y, z = forward(network, X)
    return (z.ravel() >= 0.5).astype(int)
