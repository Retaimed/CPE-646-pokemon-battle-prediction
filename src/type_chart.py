"""18x18 Pokemon type effectiveness chart (Gen 6+) and matchup features."""
import numpy as np

TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting",
         "Poison", "Ground", "Flying", "Psychic", "Bug", "Rock", "Ghost",
         "Dragon", "Dark", "Steel", "Fairy"]
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}

# attacker: (super effective against, not very effective against, no effect on)
_RULES = {
    "Normal":   ([], ["Rock", "Steel"], ["Ghost"]),
    "Fire":     (["Grass", "Ice", "Bug", "Steel"], ["Fire", "Water", "Rock", "Dragon"], []),
    "Water":    (["Fire", "Ground", "Rock"], ["Water", "Grass", "Dragon"], []),
    "Electric": (["Water", "Flying"], ["Electric", "Grass", "Dragon"], ["Ground"]),
    "Grass":    (["Water", "Ground", "Rock"],
                 ["Fire", "Grass", "Poison", "Flying", "Bug", "Dragon", "Steel"], []),
    "Ice":      (["Grass", "Ground", "Flying", "Dragon"], ["Fire", "Water", "Ice", "Steel"], []),
    "Fighting": (["Normal", "Ice", "Rock", "Dark", "Steel"],
                 ["Poison", "Flying", "Psychic", "Bug", "Fairy"], ["Ghost"]),
    "Poison":   (["Grass", "Fairy"], ["Poison", "Ground", "Rock", "Ghost"], ["Steel"]),
    "Ground":   (["Fire", "Electric", "Poison", "Rock", "Steel"], ["Grass", "Bug"], ["Flying"]),
    "Flying":   (["Grass", "Fighting", "Bug"], ["Electric", "Rock", "Steel"], []),
    "Psychic":  (["Fighting", "Poison"], ["Psychic", "Steel"], ["Dark"]),
    "Bug":      (["Grass", "Psychic", "Dark"],
                 ["Fire", "Fighting", "Poison", "Flying", "Ghost", "Steel", "Fairy"], []),
    "Rock":     (["Fire", "Ice", "Flying", "Bug"], ["Fighting", "Ground", "Steel"], []),
    "Ghost":    (["Psychic", "Ghost"], ["Dark"], ["Normal"]),
    "Dragon":   (["Dragon"], ["Steel"], ["Fairy"]),
    "Dark":     (["Psychic", "Ghost"], ["Fighting", "Dark", "Fairy"], []),
    "Steel":    (["Ice", "Rock", "Fairy"], ["Fire", "Water", "Electric", "Steel"], []),
    "Fairy":    (["Fighting", "Dragon", "Dark"], ["Fire", "Poison", "Steel"], []),
}


def build_chart():
    """CHART[attacking_type, defending_type] = damage multiplier."""
    chart = np.ones((len(TYPES), len(TYPES)))
    for atk, (se, nve, imm) in _RULES.items():
        for d in se:
            chart[TYPE_INDEX[atk], TYPE_INDEX[d]] = 2.0
        for d in nve:
            chart[TYPE_INDEX[atk], TYPE_INDEX[d]] = 0.5
        for d in imm:
            chart[TYPE_INDEX[atk], TYPE_INDEX[d]] = 0.0
    return chart


CHART = build_chart()


def matchup_matrix(type1, type2):
    """M[a, b] = best damage multiplier Pokemon a can get with one of its own
    types against Pokemon b (b's two types multiply together).
    type1/type2 are sequences of type names; type2 uses "None" when absent."""
    t1 = np.array([TYPE_INDEX[t] for t in type1])
    has2 = np.array([t != "None" for t in type2])
    t2 = np.array([TYPE_INDEX.get(t, 0) for t in type2])

    # attack_vec[a, d] = best multiplier a's types give against single defending type d
    attack_vec = CHART[t1].copy()
    attack_vec[has2] = np.maximum(attack_vec[has2], CHART[t2][has2])

    m = attack_vec[:, t1]                                   # vs defender's type 1
    m = m * np.where(has2[None, :], attack_vec[:, t2], 1.0)  # x defender's type 2
    return m
