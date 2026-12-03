"""Lancer python demo_campagne.py. Deux terrains simulés."""
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from campagne_capteur_2 import campagne


if __name__ == "__main__":
    dossier = Path("sorties") / datetime.now().strftime("campagne_%Y%m%d_%H%M%S_%f")
    essais = campagne(2, graine_campagne=2026, fraction_vides=0., dossier=dossier,
                      champ={"zone": [0., 4., 0., 3.], "espacement_min": 0.5, "n_debris": 3})
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    for panneaux, r in zip(axes, essais):
        c, m, o = r["carte"], r["mesures"], r["objets"]
        fond = r["parametres"]["reference_vect_nt"]
        traces = [panneaux[0].pcolormesh(c["X_m"], c["Y_m"], c["anomalie_nT"], shading="auto")]
        for ax, col, origine in zip(panneaux[1:], ["module_atomique_nT", "Bz_nv_nT", "Bz_fluxgate_nT"],
                                    [r["parametres"]["atomique"]["reference_nt"], fond[2], fond[2]]):
            traces.append(ax.scatter(m.x_m, m.y_m, c=m[col]-origine, s=2))
        for ax, trace, titre in zip(panneaux, traces, ["Anomalie simulée", "Module atomique − réf.", "Bz NV − réf.", "Bz fluxgate − réf."]):
            ax.scatter(o.loc[o.mine, "x"], o.loc[o.mine, "y"], c="red", marker="x")
            debris = o.loc[~o.mine]
            if len(debris):
                ax.scatter(debris.x, debris.y, marker="+", c="black", label="Débris")
                ax.legend(fontsize=7)
            ax.set(title=titre, xlabel="Est (m)", ylabel="Nord (m)", aspect="equal")
            fig.colorbar(trace, ax=ax, label="nT")
    fig.savefig(dossier/"comparaison.png", dpi=150)
    # Sur la première ligne du premier essai, l'atomique mesure le module et le NV
    # mesure Bz. Chaque écart est donc calculé avec la vérité correspondante.
    mesures = essais[0]["mesures"]
    ligne = mesures.loc[mesures.ligne == mesures.ligne.iloc[0]]
    profil, (ax_b, ax) = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
    ref = essais[0]["parametres"]["reference_vect_nt"]
    module_fond = sum(v*v for v in ref) ** 0.5
    for nom, mesure, vrai in [
        ("Atomique (module)", "module_atomique_nT", "module_vrai_nT"),
        ("NV (Bz)", "Bz_nv_nT", "Bz_vrai_nT"),
        ("Fluxgate (Bz)", "Bz_fluxgate_nT", "Bz_vrai_nT"),
    ]:
        origine = module_fond if vrai == "module_vrai_nT" else ref[2]
        ax_b.plot(ligne.t_s, ligne[mesure] - origine, label=nom, alpha=0.8)
        ax.plot(ligne.t_s, ligne[mesure] - ligne[vrai], label=nom, alpha=0.8)
    ax.set(title=f"Écart au champ simulé sur la ligne {ligne.ligne.iloc[0]}",
           xlabel="Temps du scénario (s)", ylabel="Mesure − champ vrai (nT)")
    ax_b.set(title="Mesures sur le même passage", ylabel="Mesure − fond nominal (nT)")
    ax_b.legend()
    ax.legend()
    profil.savefig(dossier/"comparaison_ligne.png", dpi=150)
    print(dossier.resolve())
