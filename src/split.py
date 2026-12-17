"""Splits by POKEMON (not by battle) so test Pokemon are never seen in training."""
import numpy as np


def pokemon_folds(n_pokemon, n_folds=5, seed=0):
    """Partition the Pokemon indices into n_folds disjoint groups."""
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n_pokemon), n_folds)


def split_battles(a, b, test_pokemon, n_pokemon, exclude_pokemon=None):
    """train = battles where NEITHER Pokemon is held out (or excluded)
       test  = battles where BOTH Pokemon are held-out Pokemon
    Battles mixing a seen and an unseen Pokemon are dropped."""
    held = np.zeros(n_pokemon, bool)
    held[test_pokemon] = True
    bad = np.zeros(n_pokemon, bool)
    
    if exclude_pokemon is not None:
        bad[exclude_pokemon] = True
    train = ~held[a] & ~held[b] & ~bad[a] & ~bad[b]
    test = held[a] & held[b]
    return np.where(train)[0], np.where(test)[0]


def validation_split(a, b, test_pokemon, n_pokemon, val_frac=0.2, seed=1):
    """Carve a validation set of Pokemon out of the non-test Pokemon, for tuning."""
    rest = np.setdiff1d(np.arange(n_pokemon), test_pokemon)
    rng = np.random.default_rng(seed)
    rest = rng.permutation(rest)
    val_p = rest[: int(len(rest) * val_frac)]
    return split_battles(a, b, val_p, n_pokemon, exclude_pokemon=test_pokemon)


def random_battle_split(n_battles, test_frac=0.2, seed=0):
    """Ordinary battle-level split (the leaky one) for comparison."""
    perm = np.random.default_rng(seed).permutation(n_battles)
    n_test = int(n_battles * test_frac)
    return perm[n_test:], perm[:n_test]
