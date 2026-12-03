"""Campagne à trois capteurs sur le même champ et les mêmes positions.

Le résultat garde les entrées mesures, trajectoire, objets, carte, graines et parametres.
mesures ajoute les composantes et le module du fluxgate (nT). Les graines et
réglages du fluxgate figurent aussi dans les exports de chaque tirage.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from campagne_capteurs import d_champ, d_nv, d_atomique, _fusion, simuler as simuler_paire
from scenario import corps_vers_enu
from fluxgate import echauffement, init_fluxgate, mesurer_fluxgate


d_fluxgate = dict(
    delta_T_inf=2., tau_thermique_s=180.,  # Échauffement final (K), constante de temps (s)
    f_min=1.e-4, f_max=20., n_poles=12,  # Bande du bruit rose (Hz), nombre de pôles
    b_white=3.e-12, b_pink=3.5e-12, # T/√Hz (bruit rose référencé à 1 Hz)
    k_rw=0.08e-12,                  # Marche aléatoire (T/√s)
    alpha_scale=8.2e-6, alpha_ortho_deg=0.0005,  # 1/K et degrés/K
    beta_offset=(0.3e-9, -0.25e-9, 0.35e-9),  # T/K pour x, y, z
    full_scale=100e-6, adc_bits=None,  # Saturation ±100 µT, quantification facultative
    graine=2026,
)


def simuler(champ=None, atomique=None, nv=None, fluxgate=None):
    """Ajoute le fluxgate au tirage existant, sans regénérer le terrain ni les parasites."""
    f = _fusion(d_fluxgate, fluxgate or {})
    r = simuler_paire(champ, atomique, nv)
    dt = r["parametres"]["fenetre_s"]
    if f["b_pink"] and f["f_max"] >= 0.5 / dt:
        raise ValueError("f_max doit être inférieur à la demi-cadence des lectures fluxgate.")
    table = r["mesures"]
    colonnes = ["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]
    champs = np.empty((len(table), 3))
    # L'allumage des moteurs et le premier point à hauteur de balayage coïncident.
    # L'état (dérive et bruit rose) est conservé pendant les virages.
    temps = table.t_s.to_numpy() - r["trajectoire"].t.iloc[0]
    entree = table[[f"B{axe}_corps_vrai_nT" for axe in "xyz"]].to_numpy() * 1e-9
    etat = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], f["graine"])
    lecture = {k: v for k, v in f.items() if k not in ("f_min", "f_max", "n_poles", "graine")}
    for i, (t, vecteur) in enumerate(zip(temps, entree)):
        champs[i] = np.asarray(mesurer_fluxgate(t, dt, *vecteur, etat, **lecture)) * 1e9
    table["delta_T_fluxgate_K"] = [echauffement(t, f["delta_T_inf"], f["tau_thermique_s"])
                                  for t in temps]
    # La centrale mesure l'attitude avec sa propre erreur. Elle sert au redressement
    # seulement, après les dérives et le bruit du capteur monté sur le drone.
    table[[f"B{axe}_fluxgate_enu_nT" for axe in "xyz"]] = corps_vers_enu(
        champs, table.lacet_deg, table.tangage_deg, table.roulis_deg)
    table[colonnes] = champs
    table["module_fluxgate_nT"] = np.linalg.norm(champs, axis=1)
    r["parametres"]["fluxgate"] = f
    r["graines"]["fluxgate"] = f["graine"]
    return r


def campagne(N, variations=None, *, graine_campagne=2026, fraction_vides=0.2,
             champ=None, atomique=None, nv=None, fluxgate=None, dossier=None):
    """Tire indépendamment chaque réglage dans sa liste, uniformément avec remise.

    variations = {"champ": {"sigma_sol_nT": [1., 2.]}, "nv": {"methode": ["Ramsey"]}}.
    Les nombres de M16 et de grosses varient par défaut dans les intervalles convenus.
    fraction_vides réserve une fraction de terrains sans mine (les débris y restent présents) (arrondie à l’entier
    le plus proche). Les autres tirages peuvent aussi être vides par hasard.
    """
    if not isinstance(N, int) or N < 1 or not 0 <= fraction_vides <= 1:
        raise ValueError("N entier >= 1 et fraction_vides dans [0,1] requis.")
    options = dict(champ=dict(sigma_sol_nT=[0.5, 1, 2, 5, 10, 20], hurst_sol=[0.1, 0.2, 0.3],
                              n_m16=list(range(4)), n_grosses=list(range(6))), atomique={}, nv={}, fluxgate={})
    bases = dict(champ=_fusion(d_champ, champ or {}), atomique=_fusion(d_atomique, atomique or {}),
                 nv=_fusion(d_nv, nv or {}), fluxgate=_fusion(d_fluxgate, fluxgate or {}))
    for groupe, choix in (variations or {}).items():
        if groupe not in options:
            raise ValueError(f"Groupe inconnu : {groupe}")
        options[groupe].update(choix)
    for groupe, choix in options.items():
        _fusion(bases[groupe], choix)
        for cle, valeurs in choix.items():
            if cle.startswith("seed") or cle == "graine" or not len(valeurs):
                raise ValueError(f"Liste vide ou graine réservée : {groupe}.{cle}")
    # Flux séparés : choisir les numéros vides ne consomme aucun tirage de physique.
    ordre = np.random.default_rng(np.random.SeedSequence([graine_campagne, 0]))
    vides = set(ordre.permutation(N)[:int(np.floor(N*fraction_vides + 0.5))])
    resultats = []
    for i in range(N):
        # L’index détermine les sous-graines, indépendamment de l’ordre d’exécution.
        flux = np.random.SeedSequence([graine_campagne, 1, i]).spawn(8)
        rng = np.random.default_rng(flux[0])
        configs = {k: v.copy() for k, v in bases.items()}
        for groupe, choix in options.items():
            for cle, valeurs in sorted(choix.items()):
                configs[groupe][cle] = valeurs[rng.integers(len(valeurs))]
        # Le dernier groupe de variations est celui du fluxgate. Sa graine de bruit
        # utilise un huitième flux, sans déplacer les six sous-graines historiques.
        if i in vides:
            configs["champ"].update(n_m16=0, n_grosses=0)
        cles = (("champ","seed"), ("champ","seed_sol"), ("champ","seed_vol"),
                ("champ","seed_externe"), ("atomique","graine"), ("nv","graine"), ("fluxgate","graine"))
        for (groupe, cle), source in zip(cles, flux[1:]):
            configs[groupe][cle] = int(source.generate_state(1)[0])
        configs["champ"]["seed_attitude"] = int(np.random.SeedSequence(
            [graine_campagne, 2, i]).generate_state(1)[0])
        r = simuler(**configs)
        r["graines"].update(campagne=graine_campagne, numero=i)
        if dossier is not None:
            dest = Path(dossier) / f"{i:04d}"
            dest.mkdir(parents=True, exist_ok=False)
            (dest/"parametres.json").write_text(json.dumps(
                dict(parametres=r["parametres"], graines=r["graines"]), indent=2), encoding="utf-8")
            r["mesures"].to_csv(dest/"mesures.csv", index=False)
            r["objets"].to_csv(dest/"objets.csv", index=False)
            np.savez_compressed(dest/"carte.npz", **r["carte"])
            r["trajectoire"].to_csv(dest/"champ_entree.csv", index=False)
        resultats.append(r)
    if dossier is not None:
        index = [dict(numero=r["graines"]["numero"], graine_campagne=graine_campagne,
                      seed=r["graines"]["seed"],
                      dossier=f"{i:04d}", n_mines=r["parametres"]["n_mines"], n_debris=r["parametres"]["n_debris"],
                      mesures=len(r["mesures"])) for i, r in enumerate(resultats)]
        pd.DataFrame(index).to_csv(Path(dossier)/"index.csv", index=False)
    return resultats
