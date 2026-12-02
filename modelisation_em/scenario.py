"""
scenario.py — Générateur de scénarios : terrain + vol du drone + champ → fichiers pour l'équipe.

Il n'ajoute aucune physique : il assemble
    1. mines.generer_terrain       → les objets enterrés (vérité terrain)
    2. trajectoire.serpentin       → les positions du capteur dans le temps
    3. champ.champ_dipoles / total → le champ VRAI en chaque position (sans bruit capteur)
puis sauvegarde trois fichiers :
    <nom>_serie.csv     t, x, y, z, cap, ligne, Bx, By, Bz, B_total, dB_total  (champ en nT)
    <nom>_verite.csv    une ligne par objet enterré
    <nom>_params.json   tous les paramètres, pour refaire le scénario à l'identique
et, en option, <nom>_carte.npz : l'anomalie scalaire sur une grille à hauteur h.
"""

import json
import os
from datetime import datetime

import numpy as np

from champ import b0_vecteur, champ_dipoles, champ_total, T_EN_NT
from mines import generer_terrain, tableaux
from trajectoire import serpentin

VERSION = "0.1"

PARAMETRES_PAR_DEFAUT = {
    # Champ terrestre (France)
    "F_nT": 47000.0, "inclinaison_deg": 62.0, "declinaison_deg": 1.5,
    # Terrain
    "zone": [0.0, 20.0, 0.0, 20.0], "n_mines": 10, "types_mines": ["M15", "M16", "M19"],
    "n_debris": 0, "disposition": "aleatoire", "espacement_min": 1.0, "facteur_Q": 1.0,
    # Vol
    "h": 1.0, "v": 1.0, "fs": 250.0, "espacement": 1.0, "direction": "NS",
    "duree_demi_tour": 5.0, "debord": 0.0,
    # Reproductibilité
    "seed": 0,
}


def generer_scenario(**parametres):
    """Génère un scénario complet. Tout paramètre non donné prend sa valeur par défaut.

    Exemple : serie, terrain, p = generer_scenario(n_mines=5, h=0.5, seed=12)

    Retour :
        serie   : DataFrame, une ligne par mesure (champ en nT)
        terrain : DataFrame, la vérité terrain (une ligne par objet)
        p       : dict des paramètres effectivement utilisés
    """
    inconnus = set(parametres) - set(PARAMETRES_PAR_DEFAUT)
    if inconnus:
        raise ValueError(f"Paramètres inconnus : {sorted(inconnus)}")
    p = {**PARAMETRES_PAR_DEFAUT, **parametres}

    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    terrain = generer_terrain(B0, zone=tuple(p["zone"]), n_mines=p["n_mines"],
                              types_mines=tuple(p["types_mines"]), n_debris=p["n_debris"],
                              disposition=p["disposition"], espacement_min=p["espacement_min"],
                              facteur_Q=p["facteur_Q"], seed=p["seed"])
    serie = serpentin(zone=tuple(p["zone"]), h=p["h"], v=p["v"], fs=p["fs"],
                      espacement=p["espacement"], direction=p["direction"],
                      duree_demi_tour=p["duree_demi_tour"], debord=p["debord"])

    points = serie[["x", "y", "z"]].to_numpy()
    positions, moments = tableaux(terrain)
    if len(positions):
        delta_B = champ_dipoles(points, positions, moments)
    else:
        delta_B = np.zeros_like(points)
    B_vec, B_scal, dB_scal = champ_total(delta_B, B0)

    serie["Bx"], serie["By"], serie["Bz"] = (B_vec * T_EN_NT).T
    serie["B_total"] = B_scal * T_EN_NT
    serie["dB_total"] = dB_scal * T_EN_NT

    p["B0_nT"] = (B0 * T_EN_NT).round(3).tolist()
    p["version"] = VERSION
    p["date"] = datetime.now().isoformat(timespec="seconds")
    p["n_mesures"] = len(serie)
    return serie, terrain, p


def carte_anomalie(terrain, p, pas=0.05):
    """Anomalie scalaire (nT) sur une grille régulière à la hauteur h, sur toute la zone.

    Retour : X, Y (grilles en m) et A (anomalie en nT), de même forme.
    """
    xmin, xmax, ymin, ymax = p["zone"]
    X, Y = np.meshgrid(np.arange(xmin, xmax + 1e-9, pas), np.arange(ymin, ymax + 1e-9, pas))
    points = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, p["h"])])
    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    positions, moments = tableaux(terrain)
    delta_B = champ_dipoles(points, positions, moments) if len(positions) else np.zeros_like(points)
    _, _, dB_scal = champ_total(delta_B, B0)
    return X, Y, (dB_scal * T_EN_NT).reshape(X.shape)


def sauvegarder(serie, terrain, p, dossier="sorties", nom="scenario", avec_carte=False, pas_carte=0.05):
    """Écrit les fichiers du scénario dans `dossier`. Retourne la liste des chemins écrits."""
    os.makedirs(dossier, exist_ok=True)
    base = os.path.join(dossier, nom)
    chemins = [base + "_serie.csv", base + "_verite.csv", base + "_params.json"]
    serie.to_csv(chemins[0], index=False, float_format="%.10g")
    terrain.to_csv(chemins[1], index=False, float_format="%.10g")
    with open(chemins[2], "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)
    if avec_carte:
        X, Y, A = carte_anomalie(terrain, p, pas_carte)
        chemins.append(base + "_carte.npz")
        np.savez_compressed(chemins[-1], X=X, Y=Y, anomalie_nT=A, h=p["h"])
    return chemins


if __name__ == "__main__":
    serie, terrain, p = generer_scenario(n_mines=8, n_debris=5, seed=1)
    print(f"{p['n_mesures']} mesures, {serie['ligne'].nunique()} lignes, "
          f"durée {serie['t'].iloc[-1]:.0f} s")
    print(f"Anomalie : min {serie['dB_total'].min():.1f} nT, max {serie['dB_total'].max():.1f} nT")
    for chemin in sauvegarder(serie, terrain, p, nom="exemple", avec_carte=True):
        print("écrit :", chemin)