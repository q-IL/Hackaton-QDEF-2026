
"""
champ_par_ligne.py — Extraction du champ magnétique simulé,
ligne par ligne.
"""

from typing import NamedTuple

import numpy as np
from scenario import generer_scenario, carte_anomalie


# ============================================================
# 1. RÉGLAGES
# ============================================================

REGLAGES = {
    "zone": [0, 10, 0, 10],
    "n_mines": 4,
    "n_debris": 3,
    "h": 0.5,
    "v": 1.0,
    "fs": 250.0,
    "espacement": 0.5,
    "direction": "NS",
    "facteur_Q": 1.0,
    "seed": 3,
}


# ============================================================
# 2. STRUCTURE D'UNE MESURE
# ============================================================

class MesureChamp(NamedTuple):
    """Tuple contenant les informations associées à une mesure."""

    B_nT: tuple[float, float, float]
    position_m: tuple[float, float, float]
    t_s: float
    B_total_nT: float
    dB_total_nT: float
    ligne: int
    cap_deg: float
    seed: int


# ============================================================
# 3. FONCTION PRINCIPALE
# ============================================================

def champ_par_ligne(REGLAGES, pt=False):
    """
    Génère un scénario et renvoie le champ magnétique
    organisé par ligne de vol.

    Paramètres
    ----------
    REGLAGES : dict
        Paramètres transmis à generer_scenario().
        Les paramètres non renseignés prennent leur valeur
        par défaut.

    pt : bool
        True : affiche les graphiques.
        False : aucun affichage.

    Retour
    ------
    lignes : list[list[MesureChamp]]

        lignes[k][j] correspond à la j-ième mesure
        de la k-ième ligne de vol.

        Chaque mesure contient :
            B_nT        : (Bx, By, Bz), en nT
            position_m  : (x, y, z), en m
            t_s         : temps absolu, en s
            B_total_nT  : norme du champ total, en nT
            dB_total_nT : anomalie scalaire, en nT
            ligne       : numéro de la ligne
            cap_deg     : orientation du déplacement, en degrés
            seed        : graine aléatoire effective

    Les mesures sont conservées dans l'ordre chronologique.
    Aucun fichier n'est automatiquement sauvegardé.
    """

    # Copie pour ne pas modifier le dictionnaire d'origine
    reglages = dict(REGLAGES)

    # Si aucune graine fixe n'est demandée, on génère une
    # graine que l'on pourra réutiliser ultérieurement.
    if "seed" in reglages and reglages["seed"] is None:
        reglages["seed"] = int(np.random.SeedSequence().entropy)

    # Génération du scénario
    serie, terrain, p = generer_scenario(**reglages)

    seed = int(p["seed"])
    lignes = []

    colonnes = [
        "Bx", "By", "Bz",
        "x", "y", "z",
        "t", "B_total", "dB_total",
        "ligne", "cap"
    ]

    # Regroupement des mesures par ligne de vol
    for _, groupe in serie.groupby("ligne", sort=False):

        # Conservation de l'ordre chronologique
        groupe = groupe.sort_values("t", kind="stable")

        mesures = []

        for bx, by, bz, x, y, z, t, norme, anomalie, k, cap in (
            groupe[colonnes].itertuples(index=False, name=None)
        ):

            e = MesureChamp(
                B_nT=(float(bx), float(by), float(bz)),
                position_m=(float(x), float(y), float(z)),
                t_s=float(t),
                B_total_nT=float(norme),
                dB_total_nT=float(anomalie),
                ligne=int(k),
                cap_deg=float(cap),
                seed=seed,
            )

            mesures.append(e)

        lignes.append(mesures)

    # Affichage facultatif
    if pt:
        afficher_scenario(serie, terrain, p)

    return lignes


# ============================================================
# 4. AFFICHAGE FACULTATIF
# ============================================================

def afficher_scenario(serie, terrain, p):
    """Affiche la carte, la trajectoire et un profil magnétique."""

    import matplotlib.pyplot as plt

    X, Y, A = carte_anomalie(terrain, p, pas=0.05)

    lim = max(float(np.percentile(np.abs(A), 99.5)), 1e-12)

    # Sélection de la ligne présentant la plus forte anomalie
    i_max = serie["dB_total"].abs().idxmax()
    ligne_max = serie.loc[i_max, "ligne"]
    une_ligne = serie[serie["ligne"] == ligne_max]

    fig = plt.figure(figsize=(13, 9.5), layout="constrained")

    ax_carte = fig.add_subplot(2, 2, 1)
    ax_vol = fig.add_subplot(2, 2, 2)
    ax_profil = fig.add_subplot(2, 1, 2)

    # --------------------------------------------------------
    # a) Carte de l'anomalie magnétique
    # --------------------------------------------------------

    im = ax_carte.pcolormesh(
        X, Y, A,
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        shading="auto"
    )

    mines = terrain[terrain["mine"]]
    debris = terrain[~terrain["mine"]]

    ax_carte.scatter(
        mines["x"], mines["y"],
        marker="x", c="k", s=60,
        label="Mines"
    )

    ax_carte.scatter(
        debris["x"], debris["y"],
        marker="+", c="0.3", s=60,
        label="Débris"
    )

    ax_carte.set_title(
        f"Carte de l'anomalie à h = {p['h']} m"
    )

    ax_carte.legend()

    # --------------------------------------------------------
    # b) Trajectoire du drone
    # --------------------------------------------------------

    ax_vol.pcolormesh(
        X, Y, A,
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        shading="auto"
    )

    for k, groupe in serie.groupby("ligne", sort=False):

        ax_vol.plot(
            groupe["x"],
            groupe["y"],
            color="orange" if k == ligne_max else "k",
            linewidth=2 if k == ligne_max else 0.6
        )

    ax_vol.set_title("Lignes de vol du drone")

    for ax in (ax_carte, ax_vol):
        ax.set_aspect("equal")
        ax.set_xlabel("x = Est (m)")
        ax.set_ylabel("y = Nord (m)")

    fig.colorbar(
        im,
        ax=[ax_carte, ax_vol],
        label="Anomalie (nT)",
        shrink=0.9
    )

    # --------------------------------------------------------
    # c) Profil magnétique le long d'une ligne
    # --------------------------------------------------------

    if p["direction"] == "NS":
        longitudinal = "y"
        transversal = "x"
    else:
        longitudinal = "x"
        transversal = "y"

    ax_profil.plot(
        une_ligne[longitudinal],
        une_ligne["dB_total"],
        color="orange"
    )

    ax_profil.axhline(0, color="0.6", lw=0.8)

    for _, objet in terrain.iterrows():

        distance = abs(
            objet[transversal]
            - une_ligne[transversal].iloc[0]
        )

        if distance < 1.5:

            ax_profil.axvline(
                objet[longitudinal],
                color="k" if objet["mine"] else "0.6",
                linestyle="--",
                linewidth=0.8
            )

    ax_profil.set_xlabel(f"{longitudinal} (m)")
    ax_profil.set_ylabel("Anomalie scalaire (nT)")
    ax_profil.set_title(
        f"Profil magnétique de la ligne {ligne_max}"
    )

    plt.show()


# ============================================================
# 5. EXÉCUTION DIRECTE DU FICHIER (TEST)
# ============================================================

if __name__ == "__main__":

    lignes = champ_par_ligne(REGLAGES, pt=True)

    print("Nombre de lignes :", len(lignes))
    print("Nombre de mesures sur la première ligne :", len(lignes[0]))
    print("Nombre total de mesures :", sum(map(len, lignes)))
    print("Première mesure :", lignes[0][0])
