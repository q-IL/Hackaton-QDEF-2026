"""
simulation.py — LE fichier à lancer pour faire une simulation complète :   py simulation.py

1. On choisit les réglages (ci-dessous).
2. generer_scenario() fabrique le terrain, fait voler le drone et calcule le champ
   (il appelle champ.py, mines.py et trajectoire.py).
3. sauvegarder() écrit les fichiers pour l'équipe dans le dossier sorties/.
4. On affiche une figure : la carte vue d'en haut et le signal mesuré par le drone.
"""

import matplotlib.pyplot as plt
import numpy as np

from scenario import (generer_scenario, sauvegarder, carte_anomalie, changer_niveau_sol,
                      station_de_base_depuis_params)

# ---------------------------------------------------------------------------
# 1. RÉGLAGES — modifier ici (tout ce qui n'est pas donné prend sa valeur par défaut)
# ---------------------------------------------------------------------------
REGLAGES = {
    "zone": [0, 10, 0, 10],   # (xmin, xmax, ymin, ymax) en m
    "n_mines": 4,
    # Scénario principal : mines métalliques seulement. Ajouter "M19" (métal minimal, presque
    # invisible) pour le scénario « limite » ; "M19_test" = objet de Lee & Lee, à ne pas utiliser.
    "types_mines": ["M15", "M16"],
    # Débris : beaucoup plus nombreux que les mines sur un vrai terrain
    "n_debris": 40,
    "proportions_debris": {"eclat": 0.70, "debris_moyen": 0.25, "gros_debris": 0.05},
    "espacement_debris": 0.2,      # distance minimale entre un débris et tout autre objet, en m
    "regroupement_debris": False,  # True : débris regroupés autour de points d'impact
    "n_impacts": 3,                # nombre de points d'impact (si regroupement)
    "rayon_impact": 1.5,           # dispersion autour de chaque impact, en m (si regroupement)
    "h": 1.0,                 # hauteur du capteur, en m
    "v": 1.0,                 # vitesse, en m/s
    "fs": 250.0,              # fréquence d'échantillonnage, en Hz
    "espacement": 1.0,        # distance entre les lignes de vol, en m
    "direction": "NS",
    # Demi-tours enregistrés : le drone tourne en demi-cercle entre deux lignes (cap continu),
    # utile pour l'hybridation / calibration du fluxgate. Ces mesures ont demi_tour = True
    # (et ligne = 10000 + k) : l'équipe détection peut les ignorer. False = comme avant.
    "mesure_demi_tours": True,
    "facteur_Q": 1.0,         # 0 = pas de rémanent
    # Incertitudes du vol (mettre 0 partout pour un vol parfait)
    "sigma_h": 0.05,          # variation vraie de la hauteur, en m (écart-type)
    "tau_h": 2.0,             # « mémoire » de cette variation, en s
    "sigma_alti": 0.01,       # erreur aléatoire de l'altimètre, en m
    "biais_alti": 0.0,        # erreur constante de l'altimètre, en m (ex. herbe haute)
    "sigma_xy": 0.02,         # erreur du GPS RTK, en m
    # Bruit géologique (0 = pas de bruit). Ordres de grandeur publiés : < 1 nT (sol calme)
    # à ±20–40 nT (sols magnétiques) — voir le journal d'idées.
    "sigma_sol_nT": 2.0,      # écart-type du bruit du sol, en nT, à la hauteur h_ref_sol
    "h_ref_sol": 1.0,         # hauteur à laquelle s'applique sigma_sol_nT, en m
    "hurst_sol": 0.3,         # organisation du bruit : 0,1 = rugueux, 0,4 = plus lisse
    "echelle_max_sol": 10.0,  # plus grande variation gardée, en m
    # Variation du champ terrestre dans le temps : ABANDONNÉE dans les scénarios standard
    # (corrigée en pratique par une station de base). Garder à 0, sauf scénario « sans station ».
    "amplitude_diurne_nT": 0.0,    # demi-amplitude de la variation diurne (ex. 15 → 30 nT crête à crête sur 24 h)
    "heure_debut_h": 10.0,         # heure locale au début du vol
    "sigma_pulsations_nT": 0.0,    # micropulsations : écart-type, en nT (ex. 0.3)
    "tau_pulsations_s": 60.0,      # micropulsations : durée typique, en s
    "fs_base": 1.0,                # fréquence de la station de base, en Hz
    "sigma_base_nT": 0.01,         # bruit propre de la station de base, en nT
    # Attitude du drone. Ne touche QUE les composantes vectorielles (Bx, By, Bz et
    # Bx_corps, By_corps, Bz_corps) ; B_total et dB_total (capteur scalaire) sont inchangés.
    # a) Mouvements VRAIS du drone autour du vol nominal (hypothèse « douce », à sourcer) :
    "sigma_roulis_deg": 1.0,
    "sigma_tangage_deg": 1.0,
    "sigma_lacet_deg": 1.0,
    "tau_attitude_s": 2.0,    # « mémoire » des mouvements du drone, en s
    # b) Erreur RÉSIDUELLE de la centrale inertielle (ce qui reste après redressement) :
    #    0,05° = centrale haut de gamme (≈ 20 nT d'écart-type sur Bz redressé en vol NS) ;
    #    0,4–0,5° = milieu de gamme (fort). Erreur de cap mise à 0 ici pour rester « doux »
    #    (en réalité plutôt 0,3–0,6° : Bx et By redressés seraient alors très touchés).
    "sigma_err_roulis_tangage_deg": 0.05,
    "sigma_err_lacet_deg": 0.0,
    "tau_err_attitude_s": 10.0,   # « mémoire » de l'erreur, en s (hypothèse : lente)
    "seed": 17,               # même graine → même terrain
    "seed_vol": 0,            # même graine → mêmes incertitudes de vol
    "seed_sol": 0,            # même graine → même carte de sol
    "seed_externe": 0,        # même graine → mêmes micropulsations
    "seed_attitude": 0,       # même graine → mêmes erreurs d'attitude
}
NOM = "simulation"            # début du nom des fichiers écrits

# Changer le niveau du bruit géologique APRÈS la simulation (None = garder sigma_sol_nT).
# Ex. 0.5 : même terrain, même vol, même carte de sol, mais 4 fois plus calme.
NIVEAU_SOL_APRES_COUP = None

# ---------------------------------------------------------------------------
# 2. SIMULATION
# ---------------------------------------------------------------------------
serie, terrain, p = generer_scenario(**REGLAGES)
if NIVEAU_SOL_APRES_COUP is not None:
    serie, p = changer_niveau_sol(serie, p, NIVEAU_SOL_APRES_COUP)

print("=== Terrain (vérité) ===")
print(terrain.loc[terrain["mine"], ["id", "type", "x", "y", "profondeur", "profondeur_centre", "Q"]]
      .round(3).to_string(index=False))
print("(profondeur : jusqu'au dessus de la mine ; profondeur_centre : centre magnétique, où est le dipôle)")
print("Débris :", ", ".join(f"{n} {t}" for t, n in terrain.loc[~terrain["mine"], "type"].value_counts().items()))
print("\n=== Vol ===")
print(f"{len(serie)} mesures sur {serie['ligne'].nunique()} lignes, durée {serie['t'].iloc[-1]:.0f} s")
print(f"Anomalie mesurée : de {serie['dB_total'].min():.1f} à {serie['dB_total'].max():.1f} nT")
print(f"Hauteur vraie : de {serie['z'].min():.3f} à {serie['z'].max():.3f} m ; "
      f"erreur de l'altimètre : écart-type {100 * (serie['z_mes'] - serie['z']).std():.1f} cm ; "
      f"erreur GPS : écart-type {100 * (serie['x_mes'] - serie['x']).std():.1f} cm")
print(f"Bruit géologique : écart-type {serie['sol_nT'].std():.2f} nT")
print(f"Variation du champ terrestre pendant le vol : de {serie['externe_nT'].min():.2f} "
      f"à {serie['externe_nT'].max():.2f} nT")

# ---------------------------------------------------------------------------
# 3. SAUVEGARDE
# ---------------------------------------------------------------------------
print("\n=== Fichiers écrits ===")
for chemin in sauvegarder(serie, terrain, p, nom=NOM):
    print(chemin)

# ---------------------------------------------------------------------------
# 4. FIGURE
# ---------------------------------------------------------------------------
X, Y, A = carte_anomalie(terrain, p, pas=0.05)
lim = np.percentile(np.abs(A), 99.5)

# Ligne de vol qui passe le plus près de l'objet au plus fort signal
i_max = serie.loc[~serie["demi_tour"], "dB_total"].abs().idxmax()   # hors demi-tours
ligne_max = serie.loc[i_max, "ligne"]
une_ligne = serie[serie["ligne"] == ligne_max]

avec_variation = p["amplitude_diurne_nT"] > 0 or p["sigma_pulsations_nT"] > 0
n_lignes = 3 if avec_variation else 2
fig = plt.figure(figsize=(13, 13 if avec_variation else 9.5))
grille = fig.add_gridspec(n_lignes, 2, height_ratios=[1.3, 1, 0.8][:n_lignes], hspace=0.45)
ax_carte = fig.add_subplot(grille[0, 0])
ax_vol = fig.add_subplot(grille[0, 1])
ax_profil = fig.add_subplot(grille[1, :])

# a) Carte vue d'en haut, avec les objets
im = ax_carte.pcolormesh(X, Y, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
mines = terrain[terrain["mine"]]
ax_carte.scatter(mines["x"], mines["y"], marker="x", c="k", s=60, label="mines")
for famille, nom, taille in [("eclat", "éclats", 6), ("debris_moyen", "débris moyens", 18),
                             ("gros_debris", "gros débris", 45)]:
    d = terrain[terrain["type"] == famille]
    ax_carte.scatter(d["x"], d["y"], marker="+", c="0.3", s=taille, label=nom)
ax_carte.set_title(f"Carte de l'anomalie à h = {p['h']} m")
ax_carte.legend(loc="upper right", fontsize=8)

# b) Même carte avec les lignes de vol ; la ligne tracée en bas est en orange
ax_vol.pcolormesh(X, Y, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
for k, g in serie.groupby("ligne"):
    ax_vol.plot(g["x"], g["y"], c="orange" if k == ligne_max else "k", lw=2 if k == ligne_max else 0.6)
ax_vol.set_title("Lignes de vol du drone (orange : profil ci-dessous)")

for ax in (ax_carte, ax_vol):
    ax.set_aspect("equal")
    ax.set_xlabel("x = Est (m)")
    ax.set_ylabel("y = Nord (m)")
fig.colorbar(im, ax=[ax_carte, ax_vol], label="anomalie (nT)", shrink=0.9)

# c) Ce que mesure le drone le long de cette ligne
ax_profil.plot(une_ligne["y"], une_ligne["dB_total"], c="orange", label="mesuré (objets + sol)")
ax_profil.plot(une_ligne["y"], une_ligne["dB_mines"], c="k", ls=":", lw=1, label="objets seuls (vérité)")
ax_profil.legend(loc="upper right", fontsize=8)
ax_profil.axhline(0, c="0.6", lw=0.8)
for _, objet in terrain.iterrows():
    if abs(objet["x"] - une_ligne["x"].iloc[0]) < 1.5:      # objets proches de cette ligne
        ax_profil.axvline(objet["y"], c="k" if objet["mine"] else "0.6", ls="--", lw=0.8)
ax_profil.set_xlabel("y = Nord (m) le long de la ligne")
ax_profil.set_ylabel("anomalie mesurée (nT)")
ax_profil.set_title(f"Signal mesuré par le drone sur la ligne {ligne_max} "
                    f"(x = {une_ligne['x'].iloc[0]:.1f} m) — pointillés : objets à moins de 1,5 m")

# d) Seulement si elle est activée : variation du champ terrestre et station de base
if avec_variation:
    ax_temps = fig.add_subplot(grille[2, :])
    t_base, dB_base = station_de_base_depuis_params(p, serie["t"].iloc[-1])
    ax_temps.plot(serie["t"], serie["externe_nT"], c="tab:purple", lw=1, label="variation vraie (vue par le drone)")
    ax_temps.plot(t_base, dB_base, ".", c="k", ms=2, label=f"station de base ({p['fs_base']:g} Hz)")
    ax_temps.set_xlabel("temps depuis le début du vol (s)")
    ax_temps.set_ylabel("variation (nT)")
    ax_temps.set_title("Variation du champ terrestre dans le temps (diurne + micropulsations)")
    ax_temps.legend(loc="best", fontsize=8)

fig.savefig(f"sorties/{NOM}_figure.png", dpi=110, bbox_inches="tight")
print(f"sorties/{NOM}_figure.png")
plt.show()