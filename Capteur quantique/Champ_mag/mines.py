"""
mines.py — Fabrication des objets enterrés (mines et débris) et de leurs moments magnétiques.

Chaque objet = un dipôle avec :
    - une position (x, y) et une profondeur (z = −profondeur),
    - un moment induit, aligné sur le champ terrestre B0,
    - un moment rémanent, de direction aléatoire, d'intensité Q × |m_induit|.

Mêmes conventions que champ.py : x = Est, y = Nord, z = Haut ; SI (m, T, A·m²).
Tous les tirages passent par une graine (seed) : même graine → même terrain.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Catalogue des types d'objets
#   moment_induit : intensité du moment induit en A·m²
#   profondeur    : (min, max) en m
#   Q             : rapport rémanent / induit (min, max), tiré uniformément
# Sources : moments M15/M16/M19 = normes des moments ajustés par Lee & Lee 2024
# (Remote Sensing 16(16), 2916). Les autres valeurs (profondeurs, Q, débris) sont
# des HYPOTHÈSES de départ, à affiner avec les données (Pawnee, SPH).
# ---------------------------------------------------------------------------
CATALOGUE = {
    "M15":    {"famille": "antichar",       "moment_induit": 1.40, "profondeur": (0.00, 0.30), "Q": (0.0, 1.0), "mine": True},
    "M19":    {"famille": "antichar",       "moment_induit": 0.48, "profondeur": (0.00, 0.30), "Q": (0.0, 1.0), "mine": True},
    "M16":    {"famille": "antipersonnel",  "moment_induit": 0.35, "profondeur": (0.00, 0.10), "Q": (0.0, 1.0), "mine": True},
    "debris": {"famille": "debris",         "moment_induit": None, "profondeur": (0.00, 0.20), "Q": (0.5, 3.0), "mine": False},
}
MOMENT_DEBRIS = (0.001, 0.05)   # A·m², tiré en échelle log (hypothèse)


def moment_sphere(rayon_m, B0):
    """Moment induit d'une sphère ferromagnétique pleine (perméabilité très grande).

    m = 4π a³ B0 / μ0  (= 1e7 · a³ · B0 en SI). Ex. : a = 10 cm, B0 = 47 µT → m ≈ 0,47 A·m².
    Retourne un vecteur (3,) en A·m², aligné sur B0.
    """
    return 4 * np.pi * rayon_m ** 3 * np.asarray(B0) / (4 * np.pi * 1e-7)


def directions_aleatoires(rng, n):
    """n vecteurs unitaires uniformément répartis sur la sphère (vecteur gaussien normalisé).

    Ne pas tirer deux angles uniformes : ça concentre les directions vers les pôles.
    """
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _tirer_positions(rng, n, zone, espacement_min, disposition, positions_existantes=None):
    """Positions (x, y) de n objets dans la zone, à au moins espacement_min les uns des autres."""
    xmin, xmax, ymin, ymax = zone
    deja = [] if positions_existantes is None else list(positions_existantes)

    if disposition == "rangees":
        # Rangées est-ouest régulièrement espacées, positions régulières le long de chaque rangée
        n_rangees = max(1, int(np.ceil(np.sqrt(n * (ymax - ymin) / (xmax - xmin)))))
        par_rangee = int(np.ceil(n / n_rangees))
        ys = np.linspace(ymin, ymax, n_rangees + 2)[1:-1]
        xs = np.linspace(xmin, xmax, par_rangee + 2)[1:-1]
        grille = [(x, y) for y in ys for x in xs][:n]
        return np.array(grille)

    if disposition != "aleatoire":
        raise ValueError("disposition doit valoir 'aleatoire' ou 'rangees'")

    choisies = []
    essais = 0
    while len(choisies) < n:
        essais += 1
        if essais > 10000 * max(n, 1):
            raise RuntimeError("Impossible de placer tous les objets : zone trop petite "
                               "ou espacement_min trop grand.")
        p = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= espacement_min for q in deja + choisies):
            choisies.append(p)
    return np.array(choisies)


def generer_terrain(B0, zone=(0.0, 20.0, 0.0, 20.0), n_mines=10, types_mines=("M15", "M16", "M19"),
                    n_debris=0, disposition="aleatoire", espacement_min=1.0, facteur_Q=1.0, seed=0, types_imposes=None):
    """Génère un terrain : liste d'objets enterrés avec position et moments.

    B0            : champ terrestre (3,) en tesla (voir champ.b0_vecteur)
    zone          : (xmin, xmax, ymin, ymax) en m
    n_mines       : nombre de mines, types tirés au hasard dans types_mines
    n_debris      : nombre de débris ferreux (fausses alarmes)
    disposition   : "aleatoire" ou "rangees" (pour les mines ; les débris sont toujours aléatoires)
    espacement_min: distance minimale entre deux objets, en m
    facteur_Q     : multiplie les Q du catalogue. 0 → aucun rémanent (utile pour la mise au point)
    seed          : graine aléatoire

    Retour : DataFrame, une ligne par objet (c'est aussi la vérité terrain).
    """
    rng = np.random.default_rng(seed)
    b0_dir = np.asarray(B0) / np.linalg.norm(B0)

    xy_mines = _tirer_positions(rng, n_mines, zone, espacement_min, disposition)
    xy_debris = _tirer_positions(rng, n_debris, zone, espacement_min, "aleatoire",
                                 positions_existantes=xy_mines.tolist())
    # La campagne impose le catalogue exact du tirage avant de calculer les moments.
    if types_imposes is None:
        types = list(rng.choice(types_mines, size=n_mines))
    else:
        if len(types_imposes) != n_mines:
            raise ValueError("Il faut un type imposé par mine.")
        types = list(rng.permutation(types_imposes))
    types += ["debris"] * n_debris
    xy = np.vstack([a for a in (xy_mines, xy_debris) if len(a)]) if (n_mines + n_debris) else np.empty((0, 2))

    lignes = []
    directions_rem = directions_aleatoires(rng, len(types))
    for i, (type_obj, (x, y)) in enumerate(zip(types, xy)):
        c = CATALOGUE[type_obj]
        profondeur = rng.uniform(*c["profondeur"])
        if c["moment_induit"] is None:      # débris : intensité tirée en échelle log
            norme_ind = 10 ** rng.uniform(*np.log10(MOMENT_DEBRIS))
        else:
            norme_ind = c["moment_induit"]
        m_ind = norme_ind * b0_dir
        Q = facteur_Q * rng.uniform(*c["Q"])
        m_rem = Q * norme_ind * directions_rem[i]
        m_tot = m_ind + m_rem
        lignes.append({
            "id": i, "type": type_obj, "famille": c["famille"], "mine": c["mine"],
            "x": x, "y": y, "profondeur": profondeur, "z": -profondeur,
            "Q": Q,
            "mx": m_tot[0], "my": m_tot[1], "mz": m_tot[2],
            "mx_ind": m_ind[0], "my_ind": m_ind[1], "mz_ind": m_ind[2],
            "mx_rem": m_rem[0], "my_rem": m_rem[1], "mz_rem": m_rem[2],
        })
    # Conserver le schéma aussi pour un tirage sans aucun objet.
    return pd.DataFrame(lignes, columns=[
        "id", "type", "famille", "mine", "x", "y", "profondeur", "z", "Q", "mx", "my", "mz",
        "mx_ind", "my_ind", "mz_ind", "mx_rem", "my_rem", "mz_rem",
    ]).astype({"mine": bool})


def tableaux(terrain):
    """Extrait du terrain les tableaux attendus par champ.champ_dipoles.

    Retour : positions (M, 3) en m, moments (M, 3) en A·m².
    """
    positions = terrain[["x", "y", "z"]].to_numpy(dtype=float)
    moments = terrain[["mx", "my", "mz"]].to_numpy(dtype=float)
    return positions, moments


if __name__ == "__main__":
    from champ import b0_vecteur
    B0 = b0_vecteur()
    terrain = generer_terrain(B0, n_mines=6, n_debris=4, seed=42)
    pd.set_option("display.width", 200)
    print(terrain[["id", "type", "mine", "x", "y", "profondeur", "Q", "mx", "my", "mz"]].round(3))