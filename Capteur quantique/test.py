"""Essai de bout en bout. Placer ce fichier à côté de capteur_nv.py puis lancer python test.py."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from capteur_nv import PARAMETRES, estimer_bz


def simuler_points(methode, dossier_champ):
    """Associe une mesure de Bz à la position au milieu de chaque fenêtre complète."""
    sys.path.insert(0, str(dossier_champ.resolve()))
    from champ import b0_vecteur
    from champ_par_ligne import REGLAGES, champ_par_ligne
    from scenario import PARAMETRES_PAR_DEFAUT

    vitesse = 20.0
    fenetre = 1e-3
    # Quatre intervalles d'entrée par fenêtre. Les départs sont espacés d'une fenêtre.
    reglages = {**REGLAGES, "v": vitesse, "fs": 4 / fenetre}
    geo = {**PARAMETRES_PAR_DEFAUT, **reglages}
    fond = b0_vecteur(geo["F_nT"], geo["inclinaison_deg"], geo["declinaison_deg"])
    params = {**PARAMETRES, "budget_s": fenetre, "cadence_hz": 1 / fenetre,
              "b_ref_nt": float(fond[2] * 1e9), "avec_comptage": True}
    rng = np.random.default_rng(2026)
    points = []
    for ligne in champ_par_ligne(reglages, pt=False):
        if not ligne:
            continue
        temps = np.array([m.t_s for m in ligne])
        xyz = np.asarray([m.position_m for m in ligne], dtype=float)
        if xyz.shape != (len(ligne), 3) or not np.isfinite(xyz).all():
            raise ValueError("Coordonnées x, y, z absentes ou invalides dans la ligne.")
        estime = estimer_bz([ligne], methode, params, 1_000_000, rng=rng)
        if not estime:
            continue
        centres = temps[0] + (np.arange(len(estime)) + 0.5) * fenetre
        # Interpolation en temps, valable aussi lorsque le sens de parcours s’inverse.
        x, y, z = [np.interp(centres, temps, axe) for axe in xyz.T]
        entree = np.interp(centres, temps, [m.B_nT[2] for m in ligne])
        points.append(pd.DataFrame(dict(ligne=ligne[0].ligne, t_s=centres, x_m=x, y_m=y,
                                        z_m=z, Bz_entree_nT=entree, Bz_mesure_nT=estime)))
    if not points:
        raise ValueError("Aucune fenêtre complète sur les lignes simulées.")
    return pd.concat(points, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methode", choices=("Ramsey", "Relais"), default="Relais")
    parser.add_argument("--champ-mag", type=Path, default=Path(__file__).resolve().parent / "Champ_mag")
    parser.add_argument("--sortie", type=Path, default=Path("sorties"))
    args = parser.parse_args()
    points = simuler_points(args.methode, args.champ_mag)
    args.sortie.mkdir(parents=True, exist_ok=True)
    prefixe = args.sortie / f"bz_{args.methode.lower()}"
    points.to_csv(prefixe.with_suffix(".csv"), index=False)

    # Même échelle en nT et mêmes points sur les deux cartes. Laisser les interlignes blancs.
    colonnes = ["Bz_entree_nT", "Bz_mesure_nT"]
    valeurs = points[colonnes].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained")
    for ax, col, titre in zip(axes, colonnes, ("Champ d’entrée", f"Champ mesuré · {args.methode}")):
        trace = ax.scatter(points.x_m, points.y_m, c=points[col], s=3, linewidths=0,
                           vmin=valeurs.min(), vmax=valeurs.max(), cmap="viridis")
        ax.set(title=titre, xlabel="Est (m)", aspect="equal")
    axes[0].set_ylabel("Nord (m)")
    fig.colorbar(trace, ax=axes, label="Bz absolu (nT)")
    fig.savefig(prefixe.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(f"{len(points)} points enregistrés dans {prefixe}.csv et {prefixe}.png")


if __name__ == "__main__":
    main()
