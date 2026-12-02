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

from scenario import generer_scenario, sauvegarder, carte_anomalie

# ---------------------------------------------------------------------------
# 1. RÉGLAGES — modifier ici (tout ce qui n'est pas donné prend sa valeur par défaut)
# ---------------------------------------------------------------------------
REGLAGES = {
    "zone": [0, 10, 0, 10],   # (xmin, xmax, ymin, ymax) en m
    "n_mines": 4,
    "n_debris": 3,
    "h": 0.5,                 # hauteur du capteur, en m
    "v": 1.0,                 # vitesse, en m/s
    "fs": 250.0,              # fréquence d'échantillonnage, en Hz
    "espacement": 0.5,        # distance entre les lignes de vol, en m
    "direction": "NS",
    "facteur_Q": 1.0,         # 0 = pas de rémanent
    "seed": 3,                # même graine → même terrain
}
NOM = "simulation"            # début du nom des fichiers écrits

# ---------------------------------------------------------------------------
# 2. SIMULATION
# ---------------------------------------------------------------------------
serie, terrain, p = generer_scenario(**REGLAGES)

print("=== Terrain (vérité) ===")
print(terrain[["id", "type", "mine", "x", "y", "profondeur", "Q"]].round(2).to_string(index=False))
print("\n=== Vol ===")
print(f"{len(serie)} mesures sur {serie['ligne'].nunique()} lignes, durée {serie['t'].iloc[-1]:.0f} s")
print(f"Anomalie mesurée : de {serie['dB_total'].min():.1f} à {serie['dB_total'].max():.1f} nT")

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
i_max = serie["dB_total"].abs().idxmax()
ligne_max = serie.loc[i_max, "ligne"]
une_ligne = serie[serie["ligne"] == ligne_max]

fig = plt.figure(figsize=(13, 9.5))
fig.subplots_adjust(hspace=0.4)
ax_carte = fig.add_subplot(2, 2, 1)
ax_vol = fig.add_subplot(2, 2, 2)
ax_profil = fig.add_subplot(2, 1, 2)

# a) Carte vue d'en haut, avec les objets
im = ax_carte.pcolormesh(X, Y, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
mines, debris = terrain[terrain["mine"]], terrain[~terrain["mine"]]
ax_carte.scatter(mines["x"], mines["y"], marker="x", c="k", s=60, label="mines")
ax_carte.scatter(debris["x"], debris["y"], marker="+", c="0.3", s=60, label="débris")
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
ax_profil.plot(une_ligne["y"], une_ligne["dB_total"], c="orange")
ax_profil.axhline(0, c="0.6", lw=0.8)
for _, objet in terrain.iterrows():
    if abs(objet["x"] - une_ligne["x"].iloc[0]) < 1.5:      # objets proches de cette ligne
        ax_profil.axvline(objet["y"], c="k" if objet["mine"] else "0.6", ls="--", lw=0.8)
ax_profil.set_xlabel("y = Nord (m) le long de la ligne")
ax_profil.set_ylabel("anomalie mesurée (nT)")
ax_profil.set_title(f"Signal mesuré par le drone sur la ligne {ligne_max} "
                    f"(x = {une_ligne['x'].iloc[0]:.1f} m) — pointillés : objets à moins de 1,5 m")

fig.savefig(f"sorties/{NOM}_figure.png", dpi=110, bbox_inches="tight")
print(f"sorties/{NOM}_figure.png")
plt.show()