"""Simulation sélective. Par exemple simuler(capteurs=["hybride"], hybride={"lissage": True}).

mesures contient les champs vrais, les coordonnées communes et les lectures demandées.
trajectoire, carte, objets, graines et parametres suivent le format de campagne_capteur_2.
Les dépendances internes de l'hybride sont calculées une seule fois.
"""
from dataclasses import asdict
from functools import partial

import numpy as np

from campagne_capteurs import simuler as simuler_base, _fusion, d_champ, d_nv, d_atomique
from campagne_capteur_2 import ajouter_fluxgate, _campagne, d_fluxgate
from capteur_atomique import GAMMA_HZ_NT
from Hybridation.kalman_hybride import ParametresKalman, filtrer_kalman_hybride, lisseur_rts
from scenario import corps_vers_enu


CAPTEURS = ("nv", "hybride", "fluxgate", "atomique")
d_hybride = dict(
    # False : le Kalman avance chronologiquement avec la mesure atomique recalée.
    # True : après le vol, le lisseur RTS exploite aussi les mesures FUTURES pour
    # réviser le champ aux dates passées. Ses colonnes *_rts_* s'ajoutent au Kalman.
    lissage=False,
    # True : exclure les lectures proches d'une butée d'après la sortie BRUITÉE.
    # False : le Kalman garde ses contrôles de validité et de cohérence habituels.
    atomique_sature=True,
    marge_saturation_nT=0.0,  # Distance sous la butée encore considérée comme suspecte.
    **asdict(ParametresKalman()),
)


def _saturation(mesures, atomique, marge):
    """Diagnostic observable avant recalage, puis transport aux dates du champ."""
    limite = atomique["limite_hz"] / GAMMA_HZ_NT
    if not 0 <= marge < limite:
        raise ValueError("La marge de saturation doit être dans [0, limite_nT[.")
    # Comparer directement aux bornes évite la perte de précision d'une soustraction.
    brut = mesures.module_atomique_brut_nT.to_numpy()
    ref = atomique["reference_nt"]
    suspect = (brut >= ref + (limite - marge)) | (brut <= ref - (limite - marge))
    dates = mesures.t_s.to_numpy()
    # Une lecture interpolée est suspecte si un contributeur de poids non nul l'est.
    # Snap aux dates exactes quand la différence provient de l'arrondi flottant.
    cibles = dates + atomique["retard_s"]
    droite = np.searchsorted(dates, cibles).clip(0, len(dates)-1)
    gauche = (droite - 1).clip(0)
    masque = np.where(np.isclose(cibles, dates[droite], rtol=0, atol=1e-12), suspect[droite],
                      np.where(np.isclose(cibles, dates[gauche], rtol=0, atol=1e-12),
                               suspect[gauche], suspect[gauche] | suspect[droite]))
    return masque & np.isfinite(mesures.module_atomique_nT.to_numpy())


def _ajouter_estimation(m, estimation, nom):
    b = estimation.B_est_nT
    m[[f"B{axe}_{nom}_nT" for axe in "xyz"]] = b
    m[[f"B{axe}_{nom}_enu_nT" for axe in "xyz"]] = corps_vers_enu(
        b, m.lacet_deg, m.tangage_deg, m.roulis_deg)
    m[[f"biais_{axe}_{nom}_nT" for axe in "xyz"]] = estimation.biais_est_nT
    m[f"module_{nom}_nT"] = estimation.module_est_nT


def simuler(champ=None, atomique=None, nv=None, fluxgate=None, hybride=None, *,
            capteurs=CAPTEURS, calibration=None):
    """calibration accepte un ResultatCalibration3D déjà ajusté, ou None."""
    choix = {capteurs} if isinstance(capteurs, str) else set(capteurs)
    if not choix or choix.difference(CAPTEURS):
        raise ValueError(f"Sélection attendue parmi {CAPTEURS}.")
    fusion = "hybride" in choix
    r = simuler_base(champ, atomique, nv, avec_atomique=fusion or "atomique" in choix,
                     avec_nv="nv" in choix)
    m = r["mesures"]
    if fusion or "fluxgate" in choix:
        ajouter_fluxgate(r, fluxgate)
    if fusion:
        h = _fusion(d_hybride, hybride or {})
        for cle in ("atomique_sature", "lissage"):
            if not isinstance(h[cle], (bool, np.bool_)):
                raise ValueError(f"{cle} doit être un booléen.")
        reg = ParametresKalman(**{k: h[k] for k in asdict(ParametresKalman())})
        sat = _saturation(m, r["parametres"]["atomique"], h["marge_saturation_nT"])
        m["atomique_sature_estime"] = sat
        res = filtrer_kalman_hybride(
            m.t_s, m[[f"B{axe}_fluxgate_nT" for axe in "xyz"]], m.module_atomique_nT,
            params=reg, atomique_sature=sat if h["atomique_sature"] else None, cal=calibration)
        _ajouter_estimation(m, res, "hybride")
        m["hybride_opm_utilise"] = res.opm_utilise
        m["hybride_d2_mahalanobis"] = res.d2_mahalanobis
        if h["lissage"]:
            _ajouter_estimation(m, lisseur_rts(res), "hybride_rts")
        r["parametres"]["hybride"] = h
        r["parametres"]["calibration_hybride"] = None if calibration is None else dict(
            L=calibration.L.tolist(), b0=calibration.b0.tolist())
        if "atomique" not in choix:
            m.drop(columns=["module_atomique_nT", "module_atomique_brut_nT", "t_champ_atomique_s"], inplace=True)
        if "fluxgate" not in choix:
            m.drop(columns=[c for c in m if "fluxgate" in c], inplace=True)
    r["parametres"]["capteurs"] = [c for c in CAPTEURS if c in choix]
    return r


def campagne(N, variations=None, *, capteurs=CAPTEURS, calibration=None, hybride=None,
             champ=None, atomique=None, nv=None, fluxgate=None, dossier=None,
             graine_campagne=2026, fraction_vides=0.2):
    """Même sélection pour les N vols. variations["hybride"] accepte les clés de d_hybride."""
    simulateur = partial(simuler, capteurs=capteurs, calibration=calibration)
    return _campagne(N, variations, graine_campagne, fraction_vides, champ, atomique, nv,
                     fluxgate, dossier, simulateur, _fusion(d_hybride, hybride or {}))
