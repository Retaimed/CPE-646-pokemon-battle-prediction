# Split by POKEMON (not by battle) so test Pokemon are never seen in training
import numpy as np


# Divide the Pokemon into n_folds groups
def pokemon_folds(n_pokemon, n_folds=5, seed=0):
    random_number = np.random.default_rng(seed)
    shuffled = random_number.permutation(n_pokemon)
    return np.array_split(shuffled, n_folds)


# train = battles where NEITHER Pokemon is held out (or excluded)
# test  = battles where BOTH Pokemon are held out
# Battles with one seen and one unseen Pokemon are not used
def split_battles(a, b, test_pokemon, n_pokemon, exclude_pokemon=None):
    held = np.zeros(n_pokemon, dtype=bool)
    held[test_pokemon] = True

    bad = np.zeros(n_pokemon, dtype=bool)
    if exclude_pokemon is not None:
        bad[exclude_pokemon] = True

    train = ~held[a] & ~held[b] & ~bad[a] & ~bad[b]
    test = held[a] & held[b]
    return np.where(train)[0], np.where(test)[0]


# Take a validation set of Pokemon out of the non-test Pokemon, for tuning
def validation_split(a, b, test_pokemon, n_pokemon, val_frac=0.2, seed=1):
    rest = np.setdiff1d(np.arange(n_pokemon), test_pokemon)
    random_number = np.random.default_rng(seed)
    rest = random_number.permutation(rest)
    n_val = int(len(rest) * val_frac)
    val_pokemon = rest[:n_val]
    return split_battles(a, b, val_pokemon, n_pokemon, exclude_pokemon=test_pokemon)


# Ordinary random split of the battles (only used for comparison)
def random_battle_split(n_battles, test_frac=0.2, seed=0):
    random_number = np.random.default_rng(seed)
    shuffled = random_number.permutation(n_battles)
    n_test = int(n_battles * test_frac)
    return shuffled[n_test:], shuffled[:n_test]
