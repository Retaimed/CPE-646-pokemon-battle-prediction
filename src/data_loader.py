# Load and clean the Kaggle Pokemon Challenge data
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


# Returns:
#   pokemon = table with one row per Pokemon, sorted by ID
#   a, b    = row numbers of the first and second Pokemon in each battle
#   y       = 1 if the FIRST Pokemon won, else 0
def load_data(data_dir=DATA_DIR):
    pokemon = pd.read_csv(os.path.join(data_dir, "pokemon.csv"))
    combats = pd.read_csv(os.path.join(data_dir, "combats.csv"))

    # Clean the data
    pokemon = pokemon.rename(columns={"#": "ID"})
    pokemon["Type 2"] = pokemon["Type 2"].fillna("None")    # some Pokemon have only one type
    legendary = pokemon["Legendary"].astype(str).str.lower()
    pokemon["Legendary"] = legendary.isin(["true", "1"]).astype(int)    # True/False -> 1/0
    pokemon = pokemon.sort_values("ID").reset_index(drop=True)

    # The battle file uses Pokemon IDs, so change each ID into a row number
    id_to_row = {}
    for row, pokemon_id in enumerate(pokemon["ID"]):
        id_to_row[pokemon_id] = row

    a = combats["First_pokemon"].map(id_to_row).to_numpy()
    b = combats["Second_pokemon"].map(id_to_row).to_numpy()
    y = (combats["Winner"] == combats["First_pokemon"]).astype(int).to_numpy()
    return pokemon, a, b, y
