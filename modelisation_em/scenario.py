"""
scenario.py — Générateur de scénarios : terrain + vol du drone + champ → fichiers pour l'équipe.

Il n'ajoute aucune physique : il assemble
    1. mines.generer_terrain       → les objets enterrés (vérité terrain)
    2. trajectoire.serpentin       → les positions du capteur dans le temps
    3. champ.champ_dipoles / total → le champ des mines en chaque position VRAIE du capteur
    4. sol.CarteSol                → le bruit géologique (optionnel, sigma_sol_nT > 0)
    5. externe.VariationExterne    → la variation du champ terrestre dans le temps (diurne,
                                     micropulsations), et la station de base qui l'enregistre
puis sauvegarde :
    <nom>_serie.csv        CE QUE VOIT L'ÉQUIPE DÉTECTION : t, x_mes, y_mes, z_mes, cap, ligne,
                           Bx, By, Bz, B_total, dB_total  (positions mesurées, champ en nT)
    <nom>_serie_verite.csv La vérité le long du vol : t, x, y, z (positions vraies),
                           dB_mines (anomalie due aux seuls objets), sol_nT (bruit géologique),
                           externe_nT (variation temporelle du champ terrestre)
    <nom>_base.csv         Station de base (mesure réelle disponible pour l'équipe) : t, dB_base
    <nom>_verite.csv       une ligne par objet enterré
    <nom>_params.json      tous les paramètres, pour refaire le scénario à l'identique
et, en option, <nom>_carte.npz : l'anomalie scalaire (objets + sol) sur une grille à hauteur h.

Le bruit géologique est gardé à part (colonne sol_nT) : changer_niveau_sol() permet de changer
son amplitude APRÈS COUP, sans refaire la simulation.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from champ import b0_vecteur, champ_dipoles, champ_total, T_EN_NT
from mines import generer_terrain, tableaux
from externe import VariationExterne, station_de_base
from sol import CarteSol
from trajectoire import serpentin

VERSION = "0.4"

PARAMETRES_PAR_DEFAUT = {
    # Champ terrestre (France)
    "F_nT": 47000.0, "inclinaison_deg": 62.0, "declinaison_deg": 1.5,
    # Terrain
    "zone": [0.0, 20.0, 0.0, 20.0], "n_mines": 10, "types_mines": ["M15", "M16", "M19"],
    "n_debris": 0, "disposition": "aleatoire", "espacement_min": 1.0, "facteur_Q": 1.0,
    # Débris : répartition entre familles (None = proportions par défaut de mines.py),
    # espacement minimal, et regroupement éventuel autour de points d'impact
    "proportions_debris": None, "espacement_debris": 0.2,
    "regroupement_debris": False, "n_impacts": 3, "rayon_impact": 1.5,
    # Vol
    "h": 1.0, "v": 1.0, "fs": 250.0, "espacement": 1.0, "direction": "NS",
    "duree_demi_tour": 5.0, "debord": 0.0,
    # Incertitudes du vol (0 = vol parfait) — en m et en s
    "sigma_h": 0.0, "tau_h": 2.0, "sigma_alti": 0.0, "biais_alti": 0.0,
    "sigma_xy": 0.0, "tau_xy": 1.0,
    # Bruit géologique (sigma_sol_nT = 0 → pas de bruit)
    "sigma_sol_nT": 0.0, "h_ref_sol": 1.0, "hurst_sol": 0.3, "echelle_max_sol": 10.0,
    # Variation du champ terrestre dans le temps (0 = champ parfaitement stable)
    "amplitude_diurne_nT": 0.0, "heure_debut_h": 10.0,
    "sigma_pulsations_nT": 0.0, "tau_pulsations_s": 60.0,
    # Station de base
    "fs_base": 1.0, "sigma_base_nT": 0.01,
    # Reproductibilité : une graine par source d'aléa
    "seed": 0, "seed_vol": 0, "seed_sol": 0, "seed_externe": 0,
}

COLONNES_MESURES = ["t", "x_mes", "y_mes", "z_mes", "cap", "ligne",
                    "Bx", "By", "Bz", "B_total", "dB_total"]
COLONNES_VERITE_SERIE = ["t", "x", "y", "z", "dB_mines", "sol_nT", "externe_nT"]


def carte_sol_depuis_params(p):
    """Recrée la carte du sol d'un scénario (même graine → même carte)."""
    marge = p["debord"] + 2.0          # la carte doit couvrir le débord des lignes
    return CarteSol(p["zone"], sigma_nT=p["sigma_sol_nT"], h_ref=p["h_ref_sol"],
                    hurst=p["hurst_sol"], echelle_max=p["echelle_max_sol"],
                    marge=marge, seed=p["seed_sol"])


def variation_depuis_params(p, duree_s):
    """Recrée la variation externe d'un scénario (mêmes graines → même variation)."""
    return VariationExterne(duree_s, amplitude_diurne_nT=p["amplitude_diurne_nT"],
                            heure_debut_h=p["heure_debut_h"],
                            sigma_pulsations_nT=p["sigma_pulsations_nT"],
                            tau_pulsations_s=p["tau_pulsations_s"], seed=p["seed_externe"])


def station_de_base_depuis_params(p, duree_s):
    """Enregistrement de la station de base du scénario. Retour : (t_base, dB_base en nT)."""
    return station_de_base(variation_depuis_params(p, duree_s), duree_s, fs_base=p["fs_base"],
                           sigma_base_nT=p["sigma_base_nT"], seed=p["seed_externe"] + 1)


def generer_scenario(**parametres):
    """Génère un scénario complet. Tout paramètre non donné prend sa valeur par défaut.

    Exemple : serie, terrain, p = generer_scenario(n_mines=5, h=0.5, sigma_sol_nT=2, seed=12)

    Retour :
        serie   : DataFrame, une ligne par mesure (toutes les colonnes : mesures ET vérité)
        terrain : DataFrame, la vérité terrain (une ligne par objet)
        p       : dict des paramètres effectivement utilisés
    """
    inconnus = set(parametres) - set(PARAMETRES_PAR_DEFAUT)
    if inconnus:
        raise ValueError(f"Paramètres inconnus : {sorted(inconnus)}")
    p = {**PARAMETRES_PAR_DEFAUT, **parametres}

    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    b0_dir = B0 / np.linalg.norm(B0)
    terrain = generer_terrain(B0, zone=tuple(p["zone"]), n_mines=p["n_mines"],
                              types_mines=tuple(p["types_mines"]), n_debris=p["n_debris"],
                              disposition=p["disposition"], espacement_min=p["espacement_min"],
                              facteur_Q=p["facteur_Q"], seed=p["seed"],
                              proportions_debris=p["proportions_debris"],
                              espacement_debris=p["espacement_debris"],
                              regroupement_debris=p["regroupement_debris"],
                              n_impacts=p["n_impacts"], rayon_impact=p["rayon_impact"])
    serie = serpentin(zone=tuple(p["zone"]), h=p["h"], v=p["v"], fs=p["fs"],
                      espacement=p["espacement"], direction=p["direction"],
                      duree_demi_tour=p["duree_demi_tour"], debord=p["debord"],
                      sigma_h=p["sigma_h"], tau_h=p["tau_h"], sigma_alti=p["sigma_alti"],
                      biais_alti=p["biais_alti"], sigma_xy=p["sigma_xy"], tau_xy=p["tau_xy"],
                      seed_vol=p["seed_vol"])

    # 1. Champ des objets enterrés, aux positions VRAIES du capteur
    points = serie[["x", "y", "z"]].to_numpy()
    positions, moments = tableaux(terrain)
    delta_B = champ_dipoles(points, positions, moments) if len(positions) else np.zeros_like(points)
    B_vec, B_scal, dB_scal = champ_total(delta_B, B0)

    # 2. Bruit géologique, lui aussi aux positions vraies
    if p["sigma_sol_nT"] > 0:
        sol_nT = carte_sol_depuis_params(p).valeurs(serie["x"], serie["y"], serie["z"])
    else:
        sol_nT = np.zeros(len(serie))

    # 3. Variation du champ terrestre dans le temps (identique partout sur la zone)
    externe_nT = variation_depuis_params(p, serie["t"].iloc[-1]).valeurs(serie["t"])

    # 4. Total = objets + sol + externe (ajoutés le long de B0, ce que voit le capteur scalaire)
    serie["dB_mines"] = dB_scal * T_EN_NT
    serie["sol_nT"] = sol_nT
    serie["externe_nT"] = externe_nT
    ajout = sol_nT + externe_nT
    B_vec_nT = B_vec * T_EN_NT + ajout[:, None] * b0_dir[None, :]
    serie["Bx"], serie["By"], serie["Bz"] = B_vec_nT.T
    serie["B_total"] = B_scal * T_EN_NT + ajout
    serie["dB_total"] = serie["dB_mines"] + ajout

    p["B0_nT"] = (B0 * T_EN_NT).round(3).tolist()
    p["version"] = VERSION
    p["date"] = datetime.now().isoformat(timespec="seconds")
    p["n_mesures"] = len(serie)
    return serie, terrain, p


def changer_niveau_sol(serie, p, nouveau_sigma_nT):
    """Change l'amplitude du bruit géologique APRÈS COUP, sans refaire la simulation.

    La carte du sol est proportionnelle à sigma : on multiplie la colonne sol_nT et on
    recalcule les colonnes de champ. Même terrain, même vol, même forme de sol.

    Retour : (nouvelle série, nouveaux paramètres). Les originaux ne sont pas modifiés.
    Exemple : serie2, p2 = changer_niveau_sol(serie, p, 0.5)   # sol plus calme
    """
    ancien = p["sigma_sol_nT"]
    if ancien == 0:
        raise ValueError("Ce scénario a été généré sans bruit géologique (sigma_sol_nT = 0) : "
                         "le regénérer avec sigma_sol_nT > 0 (par exemple 1).")
    b0_dir = np.asarray(p["B0_nT"]) / np.linalg.norm(p["B0_nT"])
    s = serie.copy()
    nouveau_sol = s["sol_nT"].to_numpy() * (nouveau_sigma_nT / ancien)
    ecart = nouveau_sol - s["sol_nT"].to_numpy()
    s["sol_nT"] = nouveau_sol
    s["B_total"] += ecart
    s["dB_total"] += ecart
    for composante, b in zip(["Bx", "By", "Bz"], b0_dir):
        s[composante] += ecart * b
    p2 = {**p, "sigma_sol_nT": float(nouveau_sigma_nT)}
    return s, p2


def carte_anomalie(terrain, p, pas=0.05, avec_sol=True):
    """Anomalie scalaire (nT) sur une grille régulière à la hauteur h, sur toute la zone.

    avec_sol : ajoute le bruit géologique (si le scénario en a un).
    Retour : X, Y (grilles en m) et A (anomalie en nT), de même forme.
    """
    xmin, xmax, ymin, ymax = p["zone"]
    X, Y = np.meshgrid(np.arange(xmin, xmax + 1e-9, pas), np.arange(ymin, ymax + 1e-9, pas))
    points = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, p["h"])])
    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    positions, moments = tableaux(terrain)
    delta_B = champ_dipoles(points, positions, moments) if len(positions) else np.zeros_like(points)
    _, _, dB_scal = champ_total(delta_B, B0)
    A = (dB_scal * T_EN_NT).reshape(X.shape)
    if avec_sol and p["sigma_sol_nT"] > 0:
        A = A + carte_sol_depuis_params(p).valeurs(X.ravel(), Y.ravel(),
                                                   np.full(X.size, p["h"])).reshape(X.shape)
    return X, Y, A


def sauvegarder(serie, terrain, p, dossier="sorties", nom="scenario", avec_carte=False, pas_carte=0.05):
    """Écrit les fichiers du scénario dans `dossier`. Retourne la liste des chemins écrits."""
    os.makedirs(dossier, exist_ok=True)
    base = os.path.join(dossier, nom)
    chemins = [base + "_serie.csv", base + "_serie_verite.csv", base + "_verite.csv",
               base + "_params.json", base + "_base.csv"]
    serie[COLONNES_MESURES].to_csv(chemins[0], index=False, float_format="%.10g")
    serie[COLONNES_VERITE_SERIE].to_csv(chemins[1], index=False, float_format="%.10g")
    terrain.to_csv(chemins[2], index=False, float_format="%.10g")
    with open(chemins[3], "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)
    t_base, dB_base = station_de_base_depuis_params(p, serie["t"].iloc[-1])
    pd.DataFrame({"t": t_base, "dB_base": dB_base}).to_csv(chemins[4], index=False, float_format="%.10g")
    if avec_carte:
        X, Y, A = carte_anomalie(terrain, p, pas_carte)
        chemins.append(base + "_carte.npz")
        np.savez_compressed(chemins[-1], X=X, Y=Y, anomalie_nT=A, h=p["h"])
    return chemins


if __name__ == "__main__":
    serie, terrain, p = generer_scenario(n_mines=8, n_debris=5, sigma_sol_nT=2.0, seed=1)
    print(f"{p['n_mesures']} mesures, {serie['ligne'].nunique()} lignes, "
          f"durée {serie['t'].iloc[-1]:.0f} s")
    print(f"Anomalie : min {serie['dB_total'].min():.1f} nT, max {serie['dB_total'].max():.1f} nT ; "
          f"bruit du sol : écart-type {serie['sol_nT'].std():.2f} nT")
    for chemin in sauvegarder(serie, terrain, p, nom="exemple", avec_carte=True):
        print("écrit :", chemin)