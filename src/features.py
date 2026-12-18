# Feature construction, standardization and order swapping
import numpy as np

STATS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
BASE = STATS + ["Legendary"]
GROUPS = BASE + ["TypeMatchup"]    # the feature groups we remove in the ablation study


# Name of every column, and the group that each column belongs to
def feature_names(mode):
    names = []
    groups = []
    for s in BASE:
        if mode == "raw":
            names += ["first_" + s, "second_" + s]
            groups += [s, s]
        else:
            names.append("diff_" + s)
            groups.append(s)
    names += ["first_vs_second_type", "second_vs_first_type"]
    groups += ["TypeMatchup", "TypeMatchup"]
    return names, np.array(groups)


# Build the data matrix X, one row per battle
#   mode "raw":  stats of both Pokemon + the two type multipliers
#   mode "diff": stats(first) - stats(second) + the two type multipliers
def build_features(stats, M, a, b, mode):
    A = stats[a]    # stats of the first Pokemon
    B = stats[b]    # stats of the second Pokemon
    type_columns = np.column_stack([M[a, b], M[b, a]])

    if mode == "raw":
        both = np.zeros((len(a), 2 * A.shape[1]))
        both[:, 0::2] = A    # columns 0, 2, 4, ... are the first Pokemon
        both[:, 1::2] = B    # columns 1, 3, 5, ... are the second Pokemon
        return np.hstack([both, type_columns])
    else:
        return np.hstack([A - B, type_columns])


# Column numbers to keep when one feature group is removed
def keep_columns(mode, drop_group=None):
    names, groups = feature_names(mode)
    if drop_group is None:
        return np.arange(len(names))
    return np.where(groups != drop_group)[0]


# x_standardized = (x - mean)/std
# The mean and std come from the training data only
def get_mean_std(X):
    mu_x = np.mean(X, axis=0)
    std_x = np.std(X, axis=0)
    std_x[std_x == 0] = 1.0    # do not divide by zero
    return mu_x, std_x


def standardize(X, mu_x, std_x):
    return (X - mu_x) / std_x


# Order swapping: add every battle again with the two Pokemon switched
# (and the label flipped), so the model cannot just favor one position
def augment_swap(a, b, y):
    new_a = np.concatenate([a, b])
    new_b = np.concatenate([b, a])
    new_y = np.concatenate([y, 1 - y])
    return new_a, new_b, new_y
