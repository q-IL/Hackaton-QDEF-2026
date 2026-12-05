"""Comparer le recalage atomique sur une seule acquisition reproductible."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from campagne_capteurs import simuler


def main():
    resultat = simuler(champ={"zone": [0., 2., 0., 2.], "espacement_min": 0.4,
                              "n_debris": 3, "duree_demi_tour": 0.25, "seed": 2026})
    m, carte = resultat["mesures"], resultat["carte"]
    mines = resultat["objets"].loc[lambda objets: objets.mine]
    fond = resultat["parametres"]["champ"]["F_nT"]
    retard_ms = 1000 * resultat["parametres"]["atomique"]["retard_s"]
    # Deux colonnes de la même acquisition : le terrain et le bruit sont identiques.
    brut = m.module_atomique_brut_nT - fond
    recale = m.module_atomique_nT - fond
    vrai = carte["anomalie_nT"]
    limite = max(np.nanmax(np.abs(v)) for v in (vrai, brut, recale))
    couleurs = dict(cmap="RdBu_r", norm=Normalize(-limite, limite))
    fig = plt.figure(figsize=(13, 7), layout="constrained")
    grille = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(grille[0, i]) for i in range(3)]
    image = axes[0].pcolormesh(carte["X_m"], carte["Y_m"], vrai, shading="auto", **couleurs)
    for ax, signal in zip(axes[1:], (brut, recale)):
        ax.scatter(m.x_m, m.y_m, c=signal, s=3, **couleurs)
    for ax, titre in zip(axes, ("Champ vrai", "Atomique brut", f"Atomique recalé ({retard_ms:g} ms)")):
        ax.scatter(mines.x, mines.y, marker="x", color="black", label="Mines réelles")
        ax.set(title=titre, xlabel="Est (m)", ylabel="Nord (m)", aspect="equal")
    axes[0].legend()
    fig.colorbar(image, ax=axes, label="Module − fond terrestre (nT)")
    profil = fig.add_subplot(grille[1, :])
    for signal, nom in ((brut, "Brut"), (recale, "Recalé"), (m.module_vrai_nT - fond, "Vrai")):
        profil.plot(m.t_s, signal, label=nom, linewidth=1)
    profil.set(xlabel="Temps depuis l’allumage (s)", ylabel="Module − fond terrestre (nT)")
    profil.legend()
    sortie = Path("sorties/comparaison_avec_sans_retard.png")
    sortie.parent.mkdir(exist_ok=True)
    fig.savefig(sortie, dpi=150)
    print(sortie.resolve())
    plt.show()


if __name__ == "__main__":
    main()
