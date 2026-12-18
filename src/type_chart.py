# 18x18 Pokemon type effectiveness chart (Gen 6+) and matchup features
import numpy as np

TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting",
         "Poison", "Ground", "Flying", "Psychic", "Bug", "Rock", "Ghost",
         "Dragon", "Dark", "Steel", "Fairy"]

# For each attacking type: [super effective against], [not very effective against], [no effect on]
RULES = {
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


# Build the chart: chart[attacking type, defending type] = damage multiplier
def build_chart():
    chart = np.ones((18, 18))    # every matchup starts as normal damage
    for attack in RULES:
        strong, weak, no_effect = RULES[attack]
        row = TYPES.index(attack)
        for defend in strong:
            chart[row, TYPES.index(defend)] = 2.0
        for defend in weak:
            chart[row, TYPES.index(defend)] = 0.5
        for defend in no_effect:
            chart[row, TYPES.index(defend)] = 0.0
    return chart


# M[a, b] = best damage multiplier that Pokemon a can get against Pokemon b
# using one of its own types. If b has two types, the multipliers are multiplied.
def matchup_matrix(type1, type2):
    chart = build_chart()
    type1 = list(type1)
    type2 = list(type2)
    n = len(type1)

    M = np.zeros((n, n))
    for a in range(n):
        # best multiplier that Pokemon a has against each single type
        best = chart[TYPES.index(type1[a])]
        if type2[a] != "None":
            best = np.maximum(best, chart[TYPES.index(type2[a])])

        for b in range(n):
            M[a, b] = best[TYPES.index(type1[b])]
            if type2[b] != "None":
                M[a, b] = M[a, b] * best[TYPES.index(type2[b])]
    return M
