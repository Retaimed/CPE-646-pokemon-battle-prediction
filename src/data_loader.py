"""Load and clean the Kaggle Pokemon Challenge data."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def load_data(data_dir=DATA_DIR):
    """Return (pokemon_df, a, b, y).

    pokemon_df : one row per Pokemon, sorted by ID, Type 2 NaN -> "None"
    a, b       : row indices (0..799) of the first / second Pokemon in each battle
    y          : 1 if the FIRST Pokemon won, else 0
    """
    pokemon = pd.read_csv(os.path.join(data_dir, "pokemon.csv"))
    combats = pd.read_csv(os.path.join(data_dir, "combats.csv"))

    pokemon = pokemon.rename(columns={"#": "ID"})
    pokemon["Type 2"] = pokemon["Type 2"].fillna("None")
    pokemon["Legendary"] = (
        pokemon["Legendary"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    )
    pokemon = pokemon.sort_values("ID").reset_index(drop=True)

    id_to_row = {pid: i for i, pid in enumerate(pokemon["ID"])}
    a = combats["First_pokemon"].map(id_to_row).to_numpy()
    b = combats["Second_pokemon"].map(id_to_row).to_numpy()
    y = (combats["Winner"] == combats["First_pokemon"]).astype(int).to_numpy()
    return pokemon, a, b, y


def first_position_win_rate(y):
    """Fraction of battles won by the Pokemon listed first (0.5 = no bias)."""
    return float(np.mean(y))
