"""Feature construction, standardisation and order-swap augmentation."""
import numpy as np
from .type_chart import matchup_matrix

STATS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
BASE = STATS + ["Legendary"]
GROUPS = STATS + ["Legendary", "TypeMatchup"]   # units for the ablation study


class FeatureBuilder:
    """Turns (first, second) Pokemon index pairs into a feature matrix.

    mode="raw":  [stats of first, stats of second, first-vs-second type
                  multiplier, second-vs-first type multiplier]
    mode="diff": [stats(first) - stats(second), the two type multipliers]
    """

    def __init__(self, pokemon, mode="raw"):
        assert mode in ("raw", "diff")
        self.mode = mode
        self.stats = pokemon[BASE].to_numpy(float)
        self.M = matchup_matrix(pokemon["Type 1"], pokemon["Type 2"])
        self.names, self.col_group = [], []
        for s in BASE:
            if mode == "raw":
                self.names += [f"first_{s}", f"second_{s}"]
                self.col_group += [s, s]
            else:
                self.names.append(f"diff_{s}")
                self.col_group.append(s)
        self.names += ["first_vs_second_type", "second_vs_first_type"]
        self.col_group += ["TypeMatchup", "TypeMatchup"]
        self.col_group = np.array(self.col_group)

    def build(self, a, b):
        A, B = self.stats[a], self.stats[b]
        type_cols = np.column_stack([self.M[a, b], self.M[b, a]])
        if self.mode == "raw":
            inter = np.empty((len(a), 2 * A.shape[1]))
            inter[:, 0::2], inter[:, 1::2] = A, B
            return np.hstack([inter, type_cols])
        return np.hstack([A - B, type_cols])

    def keep_columns(self, drop_group=None):
        """Column indices to keep when one feature group is removed."""
        if drop_group is None:
            return np.arange(len(self.names))
        return np.where(self.col_group != drop_group)[0]


class Standardizer:
    """Zero-mean / unit-variance scaling, fitted on training data only."""

    def fit(self, X):
        self.mean = X.mean(0)
        self.std = X.std(0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


def augment_swap(a, b, y):
    """Order swapping: add every battle again with the two Pokemon exchanged
    (and the label flipped), so the model cannot learn a position bias."""
    return (np.concatenate([a, b]), np.concatenate([b, a]),
            np.concatenate([y, 1 - y]))
