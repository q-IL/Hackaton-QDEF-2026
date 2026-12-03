from dataclasses import dataclass
from pathlib import Path
import sys

_RACINE = str(Path(__file__).resolve().parents[1])
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hybridation.calibration_3d import appliquer_calibration, calibrer_fluxgate_3d
from hybridation.kalman_hybride import (
    ParametresKalman,
    ResultatKalman,
    ResultatRTS,
    filtrer_kalman_hybride,
    lisseur_rts,
)


@dataclass(frozen=True)
class MetriquesMethode:
    """Indicateurs de performance d'une méthode d'estimation de ||B||."""

    nom: str
    rmse_globale_nT: float
    mae_globale_nT: float
    erreur_max_nT: float
    rmse_hors_saturation_nT: float
    rmse_saturation_nT: float
    taux_couverture: float


def evaluer_methode(
    nom: str,
    module_est: np.ndarray,
    module_vrai: np.ndarray,
    masque_saturation: np.ndarray | None = None,
) -> MetriquesMethode:
    """Calcule les métriques d'erreur (globales, hors saturation et en saturation)."""
    est = np.asarray(module_est, dtype=float)
    vrai = np.asarray(module_vrai, dtype=float)
    if est.shape != vrai.shape or est.ndim != 1:
        raise ValueError(f"Shapes incompatibles : est={est.shape}, vrai={vrai.shape}")

    fini = np.isfinite(est) & np.isfinite(vrai)
    taux_couverture = float(np.mean(fini))

    if np.any(fini):
        err = est[fini] - vrai[fini]
        rmse_globale = float(np.sqrt(np.mean(err ** 2)))
        mae_globale = float(np.mean(np.abs(err)))
        err_max = float(np.max(np.abs(err)))
    else:
        rmse_globale = float(np.nan)
        mae_globale = float(np.nan)
        err_max = float(np.nan)

    if masque_saturation is not None:
        sat = np.asarray(masque_saturation, dtype=bool)
        if sat.shape != est.shape:
            raise ValueError(f"masque_saturation doit être de shape {est.shape}, reçu {sat.shape}")
        m_hors = fini & (~sat)
        m_sat = fini & sat
        rmse_hors = float(np.sqrt(np.mean((est[m_hors] - vrai[m_hors]) ** 2))) if np.any(m_hors) else float(np.nan)
        rmse_sat = float(np.sqrt(np.mean((est[m_sat] - vrai[m_sat]) ** 2))) if np.any(m_sat) else float(np.nan)
    else:
        rmse_hors = rmse_globale
        rmse_sat = float(np.nan)

    return MetriquesMethode(
        nom=nom,
        rmse_globale_nT=rmse_globale,
        mae_globale_nT=mae_globale,
        erreur_max_nT=err_max,
        rmse_hors_saturation_nT=rmse_hors,
        rmse_saturation_nT=rmse_sat,
        taux_couverture=taux_couverture,
    )


def tableau_comparatif(metriques: list[MetriquesMethode]) -> pd.DataFrame:
    """Convertit une liste de MetriquesMethode en DataFrame lisible."""
    lignes = [
        {
            "Methode": m.nom,
            "RMSE globale (nT)": m.rmse_globale_nT,
            "MAE globale (nT)": m.mae_globale_nT,
            "Erreur max (nT)": m.erreur_max_nT,
            "RMSE hors sat. (nT)": m.rmse_hors_saturation_nT,
            "RMSE en sat. (nT)": m.rmse_saturation_nT,
            "Couverture (%)": 100.0 * m.taux_couverture,
        }
        for m in metriques
    ]
    return pd.DataFrame(lignes)


def evaluer_preservation_pics(
    module_est: np.ndarray,
    module_vrai: np.ndarray,
    fond_nT: float,
    seuil_pic_nT: float = 10.0,
) -> dict[str, float]:
    """Mesure la fidélité de restitution sur les pics d'anomalies magnétiques."""
    est = np.asarray(module_est, dtype=float)
    vrai = np.asarray(module_vrai, dtype=float)
    if est.shape != vrai.shape or est.ndim != 1:
        raise ValueError(f"Shapes incompatibles : est={est.shape}, vrai={vrai.shape}")

    anom_vrai = vrai - fond_nT
    anom_est = est - fond_nT
    fini = np.isfinite(anom_est) & np.isfinite(anom_vrai)
    if not np.any(fini):
        return {
            "amplitude_vraie_max_nT": float(np.nan),
            "amplitude_est_max_nT": float(np.nan),
            "erreur_pic_nT": float(np.nan),
            "erreur_relative_pct": float(np.nan),
            "rmse_zone_pics_nT": float(np.nan),
        }

    idx_candidats = np.flatnonzero(fini)
    idx_pic = int(idx_candidats[np.argmax(np.abs(anom_vrai[fini]))])
    amp_vraie = float(anom_vrai[idx_pic])
    amp_est = float(anom_est[idx_pic])
    err_pic = float(amp_est - amp_vraie)
    err_rel = float(100.0 * abs(err_pic) / max(abs(amp_vraie), 1e-12))

    masque_pics = fini & (np.abs(anom_vrai) >= seuil_pic_nT)
    rmse_pics = (
        float(np.sqrt(np.mean((anom_est[masque_pics] - anom_vrai[masque_pics]) ** 2)))
        if np.any(masque_pics)
        else float(np.nan)
    )

    return {
        "amplitude_vraie_max_nT": amp_vraie,
        "amplitude_est_max_nT": amp_est,
        "erreur_pic_nT": err_pic,
        "erreur_relative_pct": err_rel,
        "rmse_zone_pics_nT": rmse_pics,
    }


def _surligner_saturation(ax, t_s: np.ndarray, masque: np.ndarray | None) -> None:
    if masque is None or not np.any(masque):
        return
    m = np.asarray(masque, dtype=bool)
    transitions = np.diff(m.astype(int), prepend=0, append=0)
    debuts = np.flatnonzero(transitions == 1)
    fins = np.flatnonzero(transitions == -1) - 1
    for i, (d, f) in enumerate(zip(debuts, fins)):
        ax.axvspan(
            t_s[d],
            t_s[f],
            color="#d62728",
            alpha=0.14,
            label="Zone saturation / NaN OPM" if i == 0 else None,
        )


def generer_figures_demo(
    t_s: np.ndarray,
    module_vrai: np.ndarray,
    module_fg_brut: np.ndarray,
    module_opm: np.ndarray,
    res_kalman: ResultatKalman,
    res_rts: ResultatRTS | None = None,
    *,
    module_fg_cal: np.ndarray | None = None,
    atomique_sature: np.ndarray | None = None,
    fond_nT: float = 47000.0,
    biais_vrai: np.ndarray | None = None,
    dossier_sortie: Path = Path("hybridation/sorties"),
) -> list[Path]:
    """Génère les 3 figures PNG prêtes pour la présentation au jury."""
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    t = np.asarray(t_s, dtype=float)
    vrai = np.asarray(module_vrai, dtype=float)
    fg_brut = np.asarray(module_fg_brut, dtype=float)
    opm = np.asarray(module_opm, dtype=float)
    hybride = res_rts.module_est_nT if res_rts is not None else res_kalman.module_est_nT
    nom_hybride = "Hybride EKF + RTS" if res_rts is not None else "Hybride EKF"

    masque_zone_aveugle = ~np.isfinite(opm)
    if atomique_sature is not None:
        masque_zone_aveugle = masque_zone_aveugle | np.asarray(atomique_sature, dtype=bool)

    chemins: list[Path] = []

    # --- Figure 1 : Signal global + zoom sur le pic le plus fort ---
    anom_vrai = vrai - fond_nT
    anom_opm = opm - fond_nT
    anom_hyb = hybride - fond_nT

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), layout="constrained")
    _surligner_saturation(ax1, t, masque_zone_aveugle)
    ax1.plot(t, anom_vrai, color="black", lw=1.6, label="Vérité terrain")
    ax1.plot(t, anom_opm, color="#ff7f0e", lw=1.1, alpha=0.85, label="OPM seul (saturé ±28.6 nT)")
    ax1.plot(t, anom_hyb, color="#1f77b4", lw=1.2, alpha=0.9, label=nom_hybride)
    ax1.set_title("Comparaison sur tout le vol : bascule sans couture lors de la saturation OPM")
    ax1.set_xlabel("Temps (s)")
    ax1.set_ylabel("Anomalie ΔB (nT)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    idx_max = int(np.argmax(np.abs(anom_vrai)))
    t_pic = t[idx_max]
    zoom = (t >= t_pic - 0.8) & (t <= t_pic + 0.8)
    _surligner_saturation(ax2, t[zoom], masque_zone_aveugle[zoom])
    ax2.plot(t[zoom], anom_vrai[zoom], color="black", lw=2.0, label="Vérité terrain")
    ax2.plot(t[zoom], anom_opm[zoom], color="#ff7f0e", lw=1.4, ls="--", label="OPM seul (plafonné / décroché)")
    if module_fg_cal is not None:
        ax2.plot(t[zoom], module_fg_cal[zoom] - fond_nT, color="#2ca02c", lw=1.0, alpha=0.65, label="Fluxgate calibré (B1)")
    ax2.plot(t[zoom], anom_hyb[zoom], color="#1f77b4", lw=1.6, label=nom_hybride)
    ax2.set_title(f"Zoom autour du pic maximal (t = {t_pic:.2f} s)")
    ax2.set_xlabel("Temps (s)")
    ax2.set_ylabel("Anomalie ΔB (nT)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    p1 = dossier / "01_comparaison_signal_et_saturation.png"
    fig1.savefig(p1, dpi=160)
    plt.close(fig1)
    chemins.append(p1)

    # --- Figure 2 : Erreurs absolues (log) + suivi du biais résiduel ---
    fig2, (ax_err, ax_b) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, layout="constrained")
    plancher = 1e-4
    ax_err.semilogy(t, np.maximum(np.abs(fg_brut - vrai), plancher), color="#7f7f7f", lw=0.8, alpha=0.7, label="Fluxgate brut")
    ax_err.semilogy(t, np.maximum(np.abs(opm - vrai), plancher), color="#ff7f0e", lw=0.9, alpha=0.85, label="OPM seul")
    ax_err.semilogy(t, np.maximum(np.abs(res_kalman.module_est_nT - vrai), plancher), color="#1f77b4", lw=1.0, label="Hybride EKF (B2)")
    if res_rts is not None:
        ax_err.semilogy(t, np.maximum(np.abs(res_rts.module_est_nT - vrai), plancher), color="#2ca02c", lw=1.1, label="Hybride EKF+RTS (B3)")
    ax_err.set_title("Erreur absolue sur le module ||B|| (échelle logarithmique)")
    ax_err.set_ylabel("|Erreur| (nT)")
    ax_err.grid(True, which="both", alpha=0.3)
    ax_err.legend(loc="upper right", fontsize=8)

    couleurs_axes = ("#1f77b4", "#ff7f0e", "#2ca02c")
    for i, axe in enumerate(("bx", "by", "bz")):
        ax_b.plot(t, res_kalman.biais_est_nT[:, i], color=couleurs_axes[i], alpha=0.45, lw=1.0, ls="--", label=f"EKF {axe}")
        if res_rts is not None:
            ax_b.plot(t, res_rts.biais_est_nT[:, i], color=couleurs_axes[i], lw=1.5, label=f"RTS {axe}")
        if biais_vrai is not None:
            ax_b.plot(t, biais_vrai[:, i], color=couleurs_axes[i], lw=1.0, ls=":", label=f"Vrai {axe}")
    ax_b.set_title("Suivi en vol de la dérive résiduelle du Fluxgate δb(t)")
    ax_b.set_xlabel("Temps (s)")
    ax_b.set_ylabel("Biais résiduel (nT)")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper left", ncol=3, fontsize=7.5)

    p2 = dossier / "02_erreurs_et_suivi_biais.png"
    fig2.savefig(p2, dpi=160)
    plt.close(fig2)
    chemins.append(p2)

    # --- Figure 3 : Bilan comparatif des RMSE en barres ---
    liste_metriques = [
        evaluer_methode("Fluxgate brut", fg_brut, vrai, atomique_sature),
        evaluer_methode("OPM seul", opm, vrai, atomique_sature),
    ]
    if module_fg_cal is not None:
        liste_metriques.append(evaluer_methode("Fluxgate cal. (B1)", module_fg_cal, vrai, atomique_sature))
    liste_metriques.append(evaluer_methode("Hybride EKF (B2)", res_kalman.module_est_nT, vrai, atomique_sature))
    if res_rts is not None:
        liste_metriques.append(evaluer_methode("Hybride RTS (B3)", res_rts.module_est_nT, vrai, atomique_sature))

    df_m = tableau_comparatif(liste_metriques)
    fig3, ax3 = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    x = np.arange(len(df_m))
    largeur = 0.25
    ax3.bar(x - largeur, df_m["RMSE globale (nT)"], width=largeur, label="RMSE globale", color="#1f77b4")
    ax3.bar(x, df_m["RMSE hors sat. (nT)"], width=largeur, label="RMSE hors saturation", color="#2ca02c")
    sat_vals = df_m["RMSE en sat. (nT)"].fillna(0.0)
    if (sat_vals > 0).any():
        ax3.bar(x + largeur, sat_vals, width=largeur, label="RMSE en saturation OPM", color="#d62728")
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(df_m["Methode"], rotation=12, ha="right")
    ax3.set_ylabel("RMSE (nT, échelle log)")
    ax3.set_title("Synthèse quantitative : réduction de l'erreur par l'hybridation")
    ax3.grid(True, axis="y", which="both", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    p3 = dossier / "03_bilan_metriques_barres.png"
    fig3.savefig(p3, dpi=160)
    plt.close(fig3)
    chemins.append(p3)

    return chemins


def executer_demo_complete(
    dossier_sortie: Path = Path("hybridation/sorties"),
) -> tuple[pd.DataFrame, dict[str, float], list[Path]]:
    """Exécute la chaîne complète B1 -> B2 -> B3 -> B4 sur le simulateur de l'équipe."""
    capteur_dir = Path(__file__).resolve().parents[1] / "Capteur quantique"
    if str(capteur_dir) not in sys.path:
        sys.path.insert(0, str(capteur_dir))
    import campagne_capteur_2 as cc2

    defauts_fg = dict(
        delta_T=1.5,
        offset_statique=(120e-9, -85e-9, 210e-9),
        echelle_statique=(0.015, -0.012, 0.018),
        ortho_statique_deg=(0.45, -0.35, 0.30),
        repere="corps",
        continuer_etat=True,
    )

    # Phase 1 : calibration 3D (Brique 1)
    vol_cal = cc2.simuler(
        champ=dict(
            zone=[0.0, 2.0, 0.0, 2.0],
            espacement=1.0,
            n_m16=0,
            n_grosses=0,
            n_debris=0,
            sigma_sol_nT=0.0,
            sigma_roulis_deg=25.0,
            sigma_tangage_deg=25.0,
            sigma_lacet_deg=30.0,
            tau_attitude_s=0.2,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=5,
            seed_attitude=99,
        ),
        fluxgate=defauts_fg,
    )
    mes_cal = vol_cal["mesures"]
    cal = calibrer_fluxgate_3d(
        mes_cal[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy(),
        mes_cal["module_atomique_nT"].to_numpy(),
    )

    # Phase 2 : survol de détection réaliste (débord 1 m, M16 + grosses mines saturant l'OPM + dérive thermique)
    vol_det = cc2.simuler(
        champ=dict(
            zone=[0.0, 6.0, 0.0, 6.0],
            debord=1.0,
            espacement=1.0,
            h=0.55,
            n_m16=1,
            n_grosses=2,
            sigma_sol_nT=1.0,
            sigma_roulis_deg=2.0,
            sigma_tangage_deg=2.0,
            sigma_lacet_deg=2.0,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=7,
            seed_attitude=11,
        ),
        fluxgate={**defauts_fg, "derive_T_K_par_s": 0.4},
    )
    mes = vol_det["mesures"]
    t_s = mes["t_s"].to_numpy()
    B_fg = mes[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy()
    fg_brut = mes["module_fluxgate_nT"].to_numpy()
    B_opm = mes["module_atomique_nT"].to_numpy()
    sat = mes["atomique_sature"].to_numpy()
    vrai = mes["module_vrai_nT"].to_numpy()
    fond_nT = float(np.linalg.norm(vol_det["parametres"]["reference_vect_nt"]))

    fg_cal = np.linalg.norm(appliquer_calibration(B_fg, cal.L, cal.b0), axis=1)
    res_ekf = filtrer_kalman_hybride(
        t_s,
        B_fg,
        B_opm,
        cal=cal,
        atomique_sature=sat,
        params=ParametresKalman(sigma_derive_b=0.2),
    )
    res_rts = lisseur_rts(res_ekf)

    metriques = [
        evaluer_methode("Fluxgate brut", fg_brut, vrai, sat),
        evaluer_methode("OPM seul", B_opm, vrai, sat),
        evaluer_methode("Fluxgate calibré (B1)", fg_cal, vrai, sat),
        evaluer_methode("Hybride EKF (B2)", res_ekf.module_est_nT, vrai, sat),
        evaluer_methode("Hybride EKF+RTS (B3)", res_rts.module_est_nT, vrai, sat),
    ]
    df = tableau_comparatif(metriques)
    preservation = evaluer_preservation_pics(res_rts.module_est_nT, vrai, fond_nT=fond_nT)

    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    df.to_csv(dossier / "metriques_comparaison.csv", index=False)

    chemins = generer_figures_demo(
        t_s,
        vrai,
        fg_brut,
        B_opm,
        res_ekf,
        res_rts,
        module_fg_cal=fg_cal,
        atomique_sature=sat,
        fond_nT=fond_nT,
        dossier_sortie=dossier,
    )

    print("\n=== Bilan comparatif des méthodes ===")
    print(df.to_string(index=False))
    print("\n=== Préservation du pic maximal (Hybride EKF+RTS) ===")
    for k, v in preservation.items():
        print(f"  {k}: {v:.4f}")

    return df, preservation, chemins


if __name__ == "__main__":
    executer_demo_complete()
