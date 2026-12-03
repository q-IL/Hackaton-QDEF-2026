
"""Essai de bout en bout. Placer ce fichier à côté de capteur_nv.py puis lancer python test.py."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from capteur_nv import PARAMETRES, estimer_bz


def simuler_points(methode, dossier_champ, *, sigma_sol_nt=2.0, seed_sol=37):
    """Associe une mesure de Bz à la position au milieu de chaque fenêtre complète."""
    sys.path.insert(1, str(dossier_champ.resolve()))
    from champ import b0_vecteur
    from champ_par_ligne import REGLAGES, champ_par_ligne
    from scenario import PARAMETRES_PAR_DEFAUT, carte_sol_depuis_params

    vitesse = 3.0
    fenetre = 1e-3
    # Quatre intervalles d'entrée par fenêtre. Les départs sont espacés d'une fenêtre.
    reglages = {**REGLAGES, "v": vitesse, "fs": 4 / fenetre,
                "sigma_sol_nT": sigma_sol_nt, "seed_sol": seed_sol}
    geo = {**PARAMETRES_PAR_DEFAUT, **reglages}
    fond = b0_vecteur(geo["F_nT"], geo["inclinaison_deg"], geo["declinaison_deg"])
    params = {**PARAMETRES, "budget_s": fenetre, "cadence_hz": 1 / fenetre,
              "b_ref_nt": float(fond[2] * 1e9), "avec_comptage": True, "proportion_imparfaits": 0.01}
    rng = np.random.default_rng(2026)
    trajectoire, carte, mines = champ_par_ligne(reglages, pt=False)
    # La même graine et les mêmes paramètres reproduisent le sol de la carte totale.
    bz_sol = np.zeros_like(carte.X_m)
    if sigma_sol_nt > 0:
        sol = carte_sol_depuis_params(geo).valeurs(
            carte.X_m.ravel(), carte.Y_m.ravel(), np.full(carte.X_m.size, carte.h_m))
        bz_sol = sol.reshape(carte.X_m.shape) * (fond[2] / np.linalg.norm(fond))
    # Une fenêtre peut chevaucher un virage. Sa position est celle du milieu.
    n_alignes = round(1_000_000 * (1 - params["proportion_imparfaits"]))
    from scenario import enu_vers_corps
    reference = enu_vers_corps(fond[None, :] * 1e9, [trajectoire.cap.iloc[0]], [0.], [0.])[0]
    dates, estime = estimer_bz(trajectoire, methode, params, n_alignes, rng=rng,
                               reference_vect_nt=reference, avec_dates=True)
    centres = dates - fenetre / 2
    t = trajectoire.t.to_numpy()
    idx = np.searchsorted(t, centres, side="right") - 1
    x, y, z = [np.interp(centres, t, trajectoire[k]) for k in ("x", "y", "z")]
    points = pd.DataFrame(dict(ligne=trajectoire.ligne.to_numpy()[idx], t_s=centres,
                               x_m=x, y_m=y, z_m=z, Bz_mesure_nT=estime,
                               Bz_entree_nT=np.interp(centres, t, trajectoire.Bz_corps)))
    return points, carte, mines, bz_sol, params["b_ref_nt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methode", choices=("Ramsey", "Relais"), default="Relais")
    parser.add_argument("--champ-mag", type=Path, default=Path(__file__).resolve().parent / "Champ_mag")
    parser.add_argument("--sortie", type=Path, default=Path("sorties"))
    parser.add_argument("--sigma-sol", type=float, default=2.0, help="Amplitude du sol en nT à h_ref_sol")
    parser.add_argument("--seed-sol", type=int, default=37, help="Graine de la texture du sol")
    args = parser.parse_args()
    if not np.isfinite(args.sigma_sol) or args.sigma_sol < 0:
        parser.error("--sigma-sol doit être fini et positif ou nul.")
    points, carte, mines, bz_sol, fond_z = simuler_points(
        args.methode, args.champ_mag, sigma_sol_nt=args.sigma_sol, seed_sol=args.seed_sol)
    args.sortie.mkdir(parents=True, exist_ok=True)
    prefixe = args.sortie / f"bz_{args.methode.lower()}"
    points.to_csv(prefixe.with_suffix(".csv"), index=False)

    # La grille de référence, les mesures et les annotations proviennent du même tirage.
    np.savez_compressed(prefixe.with_name(prefixe.name + "_champ_reel.npz"),
                        X_m=carte.X_m, Y_m=carte.Y_m, h_m=carte.h_m,
                        B_nT=carte.B_nT, Bz_nT=carte.B_nT[..., 2], B_total_nT=carte.B_total_nT,
                        Bz_sol_nT=bz_sol, Bz_fond_nT=fond_z, sigma_sol_nT=args.sigma_sol,
                        seed_sol=args.seed_sol)
    pd.DataFrame(mines, columns=["x_m", "y_m", "z_m"]).to_csv(
        prefixe.with_name(prefixe.name + "_mines.csv"), index=False)

    bz = carte.B_nT[..., 2] - fond_z
    mesures = points["Bz_mesure_nT"] - fond_z
    limite = max(np.abs(bz).max(), np.abs(mesures).max(), 1e-12)
    couleurs = dict(vmin=-limite, vmax=limite, cmap="RdBu_r")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True, layout="constrained")
    trace = axes[0].pcolormesh(carte.X_m, carte.Y_m, bz, shading="auto", **couleurs)
    axes[1].scatter(points.x_m, points.y_m, c=mesures, s=3, linewidths=0, **couleurs)
    # Une échelle propre au sol évite que les pics des objets masquent sa texture.
    limite_sol = max(np.abs(bz_sol).max(), 1e-12)
    trace_sol = axes[2].pcolormesh(carte.X_m, carte.Y_m, bz_sol, shading="auto",
                                  vmin=-limite_sol, vmax=limite_sol, cmap="RdBu_r")
    titres = ("Champ de référence · objets + sol", f"Champ mesuré · {args.methode}",
              "Signature géologique seule")
    for ax, titre in zip(axes, titres):
        ax.set(title=titre, xlabel="Est (m)", aspect="equal")
    for ax in axes[:2]:
        if len(mines):
            ax.scatter(mines[:, 0], mines[:, 1], marker="x", s=45, c="red",
                       linewidths=1.5, label="Mines simulées")
            ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Nord (m)")
    fig.colorbar(trace, ax=axes[:2], label="Bz − fond terrestre (nT)")
    fig.colorbar(trace_sol, ax=axes[2], label="Contribution du sol à Bz (nT)")
    fig.savefig(prefixe.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(f"{len(points)} points enregistrés dans {prefixe}.csv et {prefixe}.png")


if __name__ == "__main__":
    main()
