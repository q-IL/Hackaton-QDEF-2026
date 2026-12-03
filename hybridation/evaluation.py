from dataclasses import dataclass, replace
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
from scipy.interpolate import griddata

from hybridation.calibration_3d import appliquer_calibration, calibrer_fluxgate_3d
from hybridation.kalman_hybride import (
    ParametresKalman,
    ResultatKalman,
    ResultatRTS,
    filtrer_kalman_hybride,
    lisseur_rts,
)
from hybridation.tolles_lawson import (
    ParametresBruitDrone,
    appliquer_tolles_lawson,
    calibrer_tolles_lawson,
    simuler_champ_drone,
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
    module_hybride_tl: np.ndarray | None = None,
    metriques_personnalisees: list[MetriquesMethode] | None = None,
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

    if module_hybride_tl is not None:
        hybride = np.asarray(module_hybride_tl, dtype=float)
        nom_hybride = "Hybride complet + TL (B1-B5)"
    elif res_rts is not None:
        hybride = res_rts.module_est_nT
        nom_hybride = "Hybride EKF + RTS"
    else:
        hybride = res_kalman.module_est_nT
        nom_hybride = "Hybride EKF"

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
    ax1.plot(t, anom_vrai, color="black", lw=1.6, label="Vérité terrain (sol + mines)")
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
        ax_err.semilogy(t, np.maximum(np.abs(res_rts.module_est_nT - vrai), plancher), color="#2ca02c", lw=1.0, alpha=0.8, label="Hybride EKF+RTS (B3)")
    if module_hybride_tl is not None:
        ax_err.semilogy(t, np.maximum(np.abs(hybride - vrai), plancher), color="#9467bd", lw=1.2, label="Hybride complet + TL (B1-B5)")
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
    if metriques_personnalisees is not None:
        liste_metriques = metriques_personnalisees
    else:
        liste_metriques = [
            evaluer_methode("Fluxgate brut", fg_brut, vrai, atomique_sature),
            evaluer_methode("OPM seul", opm, vrai, atomique_sature),
        ]
        if module_fg_cal is not None:
            liste_metriques.append(evaluer_methode("Fluxgate cal. (B1)", module_fg_cal, vrai, atomique_sature))
        liste_metriques.append(evaluer_methode("Hybride EKF (B2)", res_kalman.module_est_nT, vrai, atomique_sature))
        if res_rts is not None:
            liste_metriques.append(evaluer_methode("Hybride RTS (B3)", res_rts.module_est_nT, vrai, atomique_sature))
        if module_hybride_tl is not None:
            liste_metriques.append(evaluer_methode("Hybride + TL (B1-B5)", hybride, vrai, atomique_sature))

    df_m = tableau_comparatif(liste_metriques)
    fig3, ax3 = plt.subplots(figsize=(11, 5.4), layout="constrained")
    x = np.arange(len(df_m))
    largeur = 0.25
    ax3.bar(x - largeur, df_m["RMSE globale (nT)"], width=largeur, label="RMSE globale", color="#1f77b4")
    ax3.bar(x, df_m["RMSE hors sat. (nT)"], width=largeur, label="RMSE hors saturation", color="#2ca02c")
    sat_vals = df_m["RMSE en sat. (nT)"].fillna(0.0)
    if (sat_vals > 0).any():
        ax3.bar(x + largeur, sat_vals, width=largeur, label="RMSE en saturation OPM", color="#d62728")
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(df_m["Methode"], rotation=15, ha="right")
    ax3.set_ylabel("RMSE (nT, échelle log)")
    ax3.set_title("Synthèse quantitative : réduction de l'erreur par l'hybridation et Tolles-Lawson")
    ax3.grid(True, axis="y", which="both", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    p3 = dossier / "03_bilan_metriques_barres.png"
    fig3.savefig(p3, dpi=160)
    plt.close(fig3)
    chemins.append(p3)

    return chemins


def _simuler_vol_avec_drone(
    champ_kw: dict,
    fg_kw: dict,
    params_drone: ParametresBruitDrone | None,
) -> dict[str, object]:
    """Exécute scenario.py v0.5, ajoute le champ drone en repère corps puis simule OPM et Fluxgate."""
    capteur_dir = Path(__file__).resolve().parents[1] / "Capteur quantique"
    champ_dir = capteur_dir / "Champ_mag"
    for p_dir in (str(capteur_dir), str(champ_dir)):
        if p_dir not in sys.path:
            sys.path.insert(0, p_dir)

    from campagne_capteur_2 import d_fluxgate
    from campagne_capteurs import d_atomique
    from capteur_atomique import GAMMA_HZ_NT, Reglages, simuler as lecture_atomique
    from fluxgate import avancer_etat_fluxgate, init_fluxgate, mesurer_fluxgate
    from scenario import generer_scenario

    serie, terrain, p = generer_scenario(**champ_kw)
    dt = float(d_atomique["tau_s"])
    fs = float(p["fs"])
    pas = round(dt * fs)
    fond_nT = float(np.linalg.norm(p["B0_nT"]))

    reg_base = Reglages(
        **{
            k: v
            for k, v in {**d_atomique, "reference_nt": fond_nT}.items()
            if k != "retard_s"
        }
    )
    f = {**d_fluxgate, **fg_kw}
    exclus = {
        "f_min", "f_max", "n_poles", "graine",
        "delta_T", "derive_T_K_par_s", "repere", "continuer_etat",
    }
    lecture = {k: v for k, v in f.items() if k not in exclus}
    seed_fg = int(np.random.SeedSequence([f["graine"], 0]).generate_state(1)[0])
    etat_fg = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], seed_fg)

    t_debut = float(serie["t"].iloc[0])
    t_prec = None
    blocs = []

    for ident, g in serie.groupby("ligne", sort=False):
        g = g.sort_values("t", kind="stable")
        if len(g) <= pas:
            continue
        t = g["t"].to_numpy(dtype=float)
        B_ext = g[["Bx_corps", "By_corps", "Bz_corps"]].to_numpy(dtype=float)
        B_drone = (
            simuler_champ_drone(t, B_ext, params_drone)
            if params_drone is not None
            else np.zeros_like(B_ext)
        )
        B_tot = B_ext + B_drone
        mod_ext = np.linalg.norm(B_ext, axis=1)
        mod_tot = np.linalg.norm(B_tot, axis=1)

        fin = np.arange(pas, len(t), pas)
        milieux = (mod_tot[:-1] + mod_tot[1:]) / 2.0
        entree_at = milieux[: fin[-1]].reshape(-1, pas).mean(axis=1)
        dates_at = t[fin]

        seed_l = int(np.random.SeedSequence([d_atomique["graine"], int(ident)]).generate_state(1)[0])
        at = lecture_atomique(entree_at, replace(reg_base, graine=seed_l), temps_s=dates_at, fin_fenetre=True)

        indices = np.arange(len(at))
        idx_decale = indices + float(d_atomique["retard_s"]) / dt
        opm = np.interp(idx_decale, indices, at, left=np.nan, right=np.nan)

        limite_nt = reg_base.limite_hz / GAMMA_HZ_NT
        sat_brut = np.abs(np.asarray(at) - reg_base.reference_nt) >= (limite_nt - 0.05)
        sat = np.zeros(len(at), dtype=bool)
        valide = np.isfinite(opm) & (idx_decale >= 0) & (idx_decale <= len(at) - 1)
        if np.any(valide):
            sat[valide] = (
                sat_brut[np.floor(idx_decale[valide]).astype(int)]
                | sat_brut[np.ceil(idx_decale[valide]).astype(int)]
            )

        fg_pts = np.empty((len(fin), 3), dtype=float)
        for j, i_fin in enumerate(fin):
            if f["continuer_etat"] and t_prec is not None and t[i_fin] - t_prec > 1.5 * dt:
                avancer_etat_fluxgate(
                    etat_fg, (t[i_fin] - t_prec) - dt, b_pink=f["b_pink"], k_rw=f["k_rw"]
                )
            dT = (
                float(f["delta_T"](t[i_fin]))
                if callable(f["delta_T"])
                else float(f["delta_T"] + f["derive_T_K_par_s"] * (t[i_fin] - t_debut))
            )
            fg_pts[j] = (
                np.asarray(
                    mesurer_fluxgate(
                        dt, *(B_tot[i_fin] * 1e-9), delta_T=dT, etat=etat_fg, **lecture
                    )
                )
                * 1e9
            )
            t_prec = t[i_fin]

        blocs.append(
            (
                dates_at,
                fg_pts,
                opm,
                sat,
                mod_ext[fin],
                mod_tot[fin],
                B_ext[fin],
                B_drone[fin],
                g["x"].to_numpy(dtype=float)[fin],
                g["y"].to_numpy(dtype=float)[fin],
                g["z"].to_numpy(dtype=float)[fin],
                g["x_mes"].to_numpy(dtype=float)[fin],
                g["y_mes"].to_numpy(dtype=float)[fin],
                g["z_mes"].to_numpy(dtype=float)[fin],
                g["ligne"].to_numpy(dtype=int)[fin],
                g["demi_tour"].to_numpy(dtype=bool)[fin],
            )
        )

    return {
        "t_s": np.concatenate([b[0] for b in blocs]),
        "B_fg_nT": np.vstack([b[1] for b in blocs]),
        "module_fg_brut_nT": np.linalg.norm(np.vstack([b[1] for b in blocs]), axis=1),
        "module_opm_nT": np.concatenate([b[2] for b in blocs]),
        "atomique_sature": np.concatenate([b[3] for b in blocs]),
        "module_ext_vrai_nT": np.concatenate([b[4] for b in blocs]),
        "module_tot_vrai_nT": np.concatenate([b[5] for b in blocs]),
        "B_ext_corps_nT": np.vstack([b[6] for b in blocs]),
        "B_drone_nT": np.vstack([b[7] for b in blocs]),
        "x_m": np.concatenate([b[8] for b in blocs]),
        "y_m": np.concatenate([b[9] for b in blocs]),
        "z_m": np.concatenate([b[10] for b in blocs]),
        "x_mes_m": np.concatenate([b[11] for b in blocs]),
        "y_mes_m": np.concatenate([b[12] for b in blocs]),
        "z_mes_m": np.concatenate([b[13] for b in blocs]),
        "ligne": np.concatenate([b[14] for b in blocs]),
        "demi_tour": np.concatenate([b[15] for b in blocs]),
        "terrain": terrain,
        "zone": tuple(p["zone"]),
        "params_scenario": p,
        "fond_nT": fond_nT,
    }


def generer_figure_tolles_lawson(
    t2: np.ndarray,
    perturbation_vraie: np.ndarray,
    perturbation_estimee: np.ndarray,
    t1: np.ndarray,
    B_ext1: np.ndarray,
    B_est1: np.ndarray,
    residus_capteurs1: np.ndarray,
    sat1: np.ndarray,
    B_ext2: np.ndarray,
    B_est2: np.ndarray,
    residus_capteurs2: np.ndarray,
    module_ext2: np.ndarray,
    fond_nT: float,
    params_drone: ParametresBruitDrone,
    *,
    dossier_sortie: Path = Path("hybridation/sorties"),
) -> Path:
    """Trace la perturbation drone estimée par Tolles-Lawson et l'impact de la distance au drone."""
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    distances = np.array([1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 4.0], dtype=float)
    rmse_sans_tl = []
    rmse_avec_tl = []

    bd2_1m = simuler_champ_drone(t2, B_ext2, replace(params_drone, distance_m=1.0))
    pert_max_1m = float(np.max(np.abs(np.linalg.norm(B_ext2 + bd2_1m, axis=1) - module_ext2)))
    d_sat = (pert_max_1m / 28.6) ** (1.0 / 3.0)

    for d in distances:
        pd_d = replace(params_drone, distance_m=float(d))
        bd1_d = simuler_champ_drone(t1, B_ext1, pd_d)
        bd2_d = simuler_champ_drone(t2, B_ext2, pd_d)

        mod1_d = np.linalg.norm(B_ext1 + bd1_d, axis=1) + residus_capteurs1
        mod2_d = np.linalg.norm(B_ext2 + bd2_d, axis=1) + residus_capteurs2

        cal_tl_d = calibrer_tolles_lawson(t1, B_est1, mod1_d, fond_nT, masque_valide=~sat1)
        mod2_comp_d, _ = appliquer_tolles_lawson(t2, B_est2, mod2_d, cal_tl_d)

        rmse_sans_tl.append(float(np.sqrt(np.mean((mod2_d - module_ext2) ** 2))))
        rmse_avec_tl.append(float(np.sqrt(np.mean((mod2_comp_d - module_ext2) ** 2))))

    fig, (ax_p, ax_d) = plt.subplots(2, 1, figsize=(11, 7.5), layout="constrained")
    ax_p.plot(t2, perturbation_vraie, color="black", lw=1.5, label="Perturbation réelle du drone (Δ||B||)")
    ax_p.plot(t2, perturbation_estimee, color="#1f77b4", lw=1.2, ls="--", label="Perturbation estimée (Tolles-Lawson 18 coeff.)")
    ax_p.plot(t2, perturbation_vraie - perturbation_estimee, color="#2ca02c", lw=0.9, alpha=0.85, label="Résidu après compensation")
    ax_p.set_title(f"Compensation Tolles-Lawson sur le bruit du drone (distance d = {params_drone.distance_m:.2f} m)")
    ax_p.set_xlabel("Temps (s)")
    ax_p.set_ylabel("Perturbation scalaire (nT)")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="upper right", fontsize=8.5)

    if d_sat > distances[0]:
        ax_d.axvspan(
            distances[0],
            min(d_sat, distances[-1]),
            color="#d62728",
            alpha=0.12,
            label=f"Zone saturation OPM par le drone (d < {d_sat:.2f} m)",
        )
    ax_d.semilogy(distances, rmse_sans_tl, "o-", color="#d62728", lw=1.8, label="Hybride EKF+RTS sans Tolles-Lawson (loi en 1/d³)")
    ax_d.semilogy(distances, rmse_avec_tl, "s-", color="#2ca02c", lw=1.8, label="Hybride complet + Tolles-Lawson (B1-B5)")
    ax_d.axvline(params_drone.distance_m, color="#1f77b4", ls=":", lw=1.4, label=f"Montage démo (d = {params_drone.distance_m:.1f} m)")
    ax_d.axvline(3.0, color="#7f7f7f", ls="--", lw=1.2, label="Câble long type MagNIMBUS (d ≈ 3.0 m)")
    ax_d.set_title("Impact de la distance capteur–drone sur la RMSE finale")
    ax_d.set_xlabel("Distance capteur–drone d (m)")
    ax_d.set_ylabel("RMSE globale (nT, échelle log)")
    ax_d.grid(True, which="both", alpha=0.3)
    ax_d.legend(loc="upper right", fontsize=8.5)

    p4 = dossier / "04_compensation_tolles_lawson_drone.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    return p4


def generer_cartes_comparatives(
    x_mes_m: np.ndarray,
    y_mes_m: np.ndarray,
    demi_tour: np.ndarray,
    module_vrai: np.ndarray,
    module_traite: np.ndarray,
    module_opm: np.ndarray,
    fond_nT: float,
    terrain: pd.DataFrame,
    zone: tuple[float, float, float, float],
    *,
    pas_m: float = 0.05,
    dossier_sortie: Path = Path("hybridation/sorties"),
) -> Path:
    """Génère la carte 2D du champ réel attendu vs champ obtenu après traitement."""
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    vols = ~np.asarray(demi_tour, dtype=bool)
    xm = np.asarray(x_mes_m, dtype=float)[vols]
    ym = np.asarray(y_mes_m, dtype=float)[vols]
    anom_vrai = (np.asarray(module_vrai, dtype=float) - float(fond_nT))[vols]
    anom_traite = (np.asarray(module_traite, dtype=float) - float(fond_nT))[vols]
    anom_opm = (np.asarray(module_opm, dtype=float) - float(fond_nT))[vols]

    xmin, xmax, ymin, ymax = zone
    gx = np.arange(xmin, xmax + 1e-9, pas_m)
    gy = np.arange(ymin, ymax + 1e-9, pas_m)
    X, Y = np.meshgrid(gx, gy)

    pts = np.column_stack([xm, ym])
    Z_vrai = griddata(pts, anom_vrai, (X, Y), method="linear")
    Z_traite = griddata(pts, anom_traite, (X, Y), method="linear")
    val_opm = np.isfinite(anom_opm)
    Z_opm = griddata(pts[val_opm], anom_opm[val_opm], (X, Y), method="linear")

    lim = max(float(np.percentile(np.abs(anom_vrai), 99.0)), 30.0)
    mines = terrain[terrain["mine"]] if "mine" in terrain.columns else terrain.iloc[0:0]
    debris = terrain[~terrain["mine"]] if "mine" in terrain.columns else terrain.iloc[0:0]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0), sharex=True, sharey=True, layout="constrained")
    cartes = [
        (axes[0, 0], Z_vrai, "Champ réel attendu par le capteur (ΔB_vrai)"),
        (axes[0, 1], Z_traite, "Champ obtenu après traitement (Hybride B1-B5)"),
        (axes[1, 0], Z_opm, "OPM seul avant traitement (bruit drone + saturation)"),
    ]
    im_ref = None
    for ax, Z, titre in cartes:
        im_ref = ax.pcolormesh(X, Y, Z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        ax.plot(xm, ym, color="0.25", lw=0.35, alpha=0.35)
        if len(mines):
            ax.scatter(mines["x"], mines["y"], marker="x", c="black", s=65, lw=1.6, label="Mines")
        if len(debris):
            ax.scatter(debris["x"], debris["y"], marker="+", c="0.35", s=40, lw=1.0, label="Débris")
        ax.set_title(titre)
        ax.set_aspect("equal")
        if len(mines) or len(debris):
            ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im_ref, ax=[axes[0, 0], axes[0, 1], axes[1, 0]], label="Anomalie ΔB (nT)", shrink=0.92)

    ax_err = axes[1, 1]
    residus = anom_traite - anom_vrai
    lim_err = 1.5
    sc = ax_err.scatter(xm, ym, c=residus, cmap="RdBu_r", vmin=-lim_err, vmax=lim_err, s=4, linewidths=0)
    if len(mines):
        ax_err.scatter(mines["x"], mines["y"], marker="x", c="black", s=65, lw=1.6, label="Mines")
    ax_err.set_title(f"Erreur résiduelle : traité − réel (RMSE = {np.sqrt(np.mean(residus**2)):.3f} nT)")
    ax_err.set_aspect("equal")
    fig.colorbar(sc, ax=ax_err, label="Erreur résiduelle (nT)", shrink=0.92)

    for ax in axes[1, :]:
        ax.set_xlabel("x = Est (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y = Nord (m)")

    p5 = dossier / "05_cartes_comparatives_champ.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    return p5


def generer_courbe_champ_reel_vs_traite(
    t_s: np.ndarray,
    x_mes_m: np.ndarray,
    y_mes_m: np.ndarray,
    ligne: np.ndarray,
    demi_tour: np.ndarray,
    module_vrai: np.ndarray,
    module_traite: np.ndarray,
    module_opm: np.ndarray,
    fond_nT: float,
    terrain: pd.DataFrame,
    *,
    direction: str = "NS",
    dossier_sortie: Path = Path("hybridation/sorties"),
) -> Path:
    """Trace la courbe comparative champ réel vs champ traité (vol entier + profil sur la ligne pic)."""
    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    t = np.asarray(t_s, dtype=float)
    xm = np.asarray(x_mes_m, dtype=float)
    ym = np.asarray(y_mes_m, dtype=float)
    lig = np.asarray(ligne, dtype=int)
    dtour = np.asarray(demi_tour, dtype=bool)

    anom_vrai = np.asarray(module_vrai, dtype=float) - float(fond_nT)
    anom_traite = np.asarray(module_traite, dtype=float) - float(fond_nT)
    anom_opm = np.asarray(module_opm, dtype=float) - float(fond_nT)

    # Ligne de vol (hors demi-tour) passant sur la plus forte anomalie
    idx_vols = np.flatnonzero(~dtour)
    idx_pic = int(idx_vols[np.argmax(np.abs(anom_vrai[idx_vols]))])
    ligne_pic = int(lig[idx_pic])
    masque_ligne = lig == ligne_pic

    longi_arr, trans_arr, nom_axe = (
        (ym[masque_ligne], xm[masque_ligne], "y = Nord (m)")
        if direction == "NS"
        else (xm[masque_ligne], ym[masque_ligne], "x = Est (m)")
    )
    ordre = np.argsort(longi_arr)
    absc = longi_arr[ordre]
    v_lig = anom_vrai[masque_ligne][ordre]
    tr_lig = anom_traite[masque_ligne][ordre]
    opm_lig = anom_opm[masque_ligne][ordre]
    coord_trans = float(np.median(trans_arr))

    fig, (ax_t, ax_p, ax_r) = plt.subplots(3, 1, figsize=(11.5, 9.5), layout="constrained")

    # Panneau 1 : vue temporelle complète
    ax_t.plot(t, anom_vrai, color="black", lw=1.6, label="Champ réel attendu")
    ax_t.plot(t, anom_opm, color="#ff7f0e", lw=0.9, alpha=0.75, label="OPM seul (avant traitement)")
    ax_t.plot(t, anom_traite, color="#1f77b4", lw=1.1, alpha=0.9, label="Champ obtenu après traitement (B1-B5)")
    ax_t.set_title("Courbe comparative sur tout le vol : champ réel vs champ traité")
    ax_t.set_xlabel("Temps (s)")
    ax_t.set_ylabel("Anomalie ΔB (nT)")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(loc="upper right", fontsize=8.5)

    # Panneau 2 : profil spatial le long de la ligne pic
    ax_p.plot(absc, v_lig, color="black", lw=2.1, label="Champ réel attendu")
    ax_p.plot(absc, opm_lig, color="#ff7f0e", lw=1.2, ls="--", label="OPM seul (saturé ±28.6 nT)")
    ax_p.plot(absc, tr_lig, color="#1f77b4", lw=1.5, ls="-.", label="Champ obtenu après traitement (B1-B5)")
    if len(terrain):
        col_long, col_trans = ("y", "x") if direction == "NS" else ("x", "y")
        label_mine_ajoute = False
        label_debris_ajoute = False
        for _, obj in terrain.iterrows():
            if abs(float(obj[col_trans]) - coord_trans) < 1.0:
                est_mine = bool(obj.get("mine", True))
                lbl = None
                if est_mine and not label_mine_ajoute:
                    lbl = "Position mine proche"
                    label_mine_ajoute = True
                elif (not est_mine) and not label_debris_ajoute:
                    lbl = "Position débris proche"
                    label_debris_ajoute = True
                ax_p.axvline(
                    float(obj[col_long]),
                    color="crimson" if est_mine else "0.55",
                    ls=":" if not est_mine else "--",
                    lw=1.0,
                    label=lbl,
                )
    ax_p.set_title(f"Profil spatial comparatif sur la ligne {ligne_pic} (transversale ≈ {coord_trans:.2f} m)")
    ax_p.set_xlabel(nom_axe)
    ax_p.set_ylabel("Anomalie ΔB (nT)")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="upper right", fontsize=8.5)

    # Panneau 3 : écart point par point sur cette ligne
    ecart = tr_lig - v_lig
    ax_r.axhline(0.0, color="0.4", lw=0.9)
    ax_r.plot(absc, ecart, color="#2ca02c", lw=1.3, label=f"Écart traité − réel (RMSE ligne = {np.sqrt(np.mean(ecart**2)):.3f} nT)")
    ax_r.set_title(f"Fidélité point par point sur la ligne {ligne_pic}")
    ax_r.set_xlabel(nom_axe)
    ax_r.set_ylabel("Erreur (nT)")
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(loc="upper right", fontsize=8.5)

    p6 = dossier / "06_courbe_champ_reel_vs_traite.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    return p6


def executer_demo_complete(
    dossier_sortie: Path = Path("hybridation/sorties"),
    distance_drone_m: float = 2.2,
) -> tuple[pd.DataFrame, dict[str, float], list[Path]]:
    """Exécute la chaîne complète B1 -> B2 -> B3 -> B5 -> B4 sur scénario durci avec bruit drone."""
    params_drone = ParametresBruitDrone(distance_m=distance_drone_m)
    defauts_fg = dict(
        delta_T=1.5,
        offset_statique=(120e-9, -85e-9, 210e-9),
        echelle_statique=(0.015, -0.012, 0.018),
        ortho_statique_deg=(0.45, -0.35, 0.30),
        repere="corps",
        continuer_etat=True,
    )

    # Phase 1 : manœuvre 3D réaliste (tau = 1.5 s) sans mines
    vol1 = _simuler_vol_avec_drone(
        dict(
            zone=[0.0, 4.0, 0.0, 4.0],
            fs=4000.0,
            v=3.0,
            espacement=1.0,
            n_mines=0,
            n_debris=0,
            sigma_sol_nT=0.0,
            sigma_roulis_deg=20.0,
            sigma_tangage_deg=20.0,
            sigma_lacet_deg=30.0,
            tau_attitude_s=1.5,
            mesure_demi_tours=True,
            duree_demi_tour=2.0,
            seed=5,
            seed_attitude=99,
        ),
        defauts_fg,
        params_drone,
    )
    cal_3d = calibrer_fluxgate_3d(vol1["B_fg_nT"], vol1["module_opm_nT"])
    ekf1 = filtrer_kalman_hybride(
        vol1["t_s"],
        vol1["B_fg_nT"],
        vol1["module_opm_nT"],
        cal=cal_3d,
        atomique_sature=vol1["atomique_sature"],
    )
    rts1 = lisseur_rts(ekf1)
    cal_tl = calibrer_tolles_lawson(
        vol1["t_s"],
        rts1.B_est_nT,
        rts1.module_est_nT,
        vol1["fond_nT"],
        masque_valide=~vol1["atomique_sature"],
    )

    # Phase 2 : survol réaliste durci (M15/M16 + 15 débris + incertitudes vol + dérive + bruit drone)
    vol2 = _simuler_vol_avec_drone(
        dict(
            zone=[0.0, 6.0, 0.0, 6.0],
            debord=1.0,
            fs=4000.0,
            v=3.0,
            espacement=1.0,
            h=0.55,
            n_mines=3,
            types_mines=["M15", "M16"],
            n_debris=15,
            sigma_h=0.05,
            sigma_xy=0.02,
            sigma_alti=0.01,
            sigma_sol_nT=1.0,
            sigma_roulis_deg=2.0,
            sigma_tangage_deg=2.0,
            sigma_lacet_deg=2.0,
            tau_attitude_s=2.0,
            mesure_demi_tours=True,
            duree_demi_tour=1.5,
            seed=7,
            seed_attitude=11,
        ),
        {**defauts_fg, "delta_T": 5.5, "derive_T_K_par_s": 0.015},
        params_drone,
    )

    t2 = vol2["t_s"]
    B_fg2 = vol2["B_fg_nT"]
    fg_brut2 = vol2["module_fg_brut_nT"]
    opm2 = vol2["module_opm_nT"]
    sat2 = vol2["atomique_sature"]
    vrai_ext2 = vol2["module_ext_vrai_nT"]
    fond_nT = float(vol2["fond_nT"])

    B_fg_cal2 = appliquer_calibration(B_fg2, cal_3d.L, cal_3d.b0)
    fg_cal2 = np.linalg.norm(B_fg_cal2, axis=1)

    ekf2 = filtrer_kalman_hybride(
        t2,
        B_fg2,
        opm2,
        cal=cal_3d,
        atomique_sature=sat2,
        params=ParametresKalman(sigma_derive_b=0.1, sigma_b0_nT=2.5),
    )
    rts2 = lisseur_rts(ekf2)

    fg_cal_tl2, _ = appliquer_tolles_lawson(t2, B_fg_cal2, fg_cal2, cal_tl)
    ekf_tl2, _ = appliquer_tolles_lawson(t2, ekf2.B_est_nT, ekf2.module_est_nT, cal_tl)
    rts_tl2, pert_est2 = appliquer_tolles_lawson(t2, rts2.B_est_nT, rts2.module_est_nT, cal_tl)

    metriques = [
        evaluer_methode("Fluxgate brut", fg_brut2, vrai_ext2, sat2),
        evaluer_methode("OPM seul", opm2, vrai_ext2, sat2),
        evaluer_methode("Hybride EKF+RTS (sans TL)", rts2.module_est_nT, vrai_ext2, sat2),
        evaluer_methode("Fluxgate cal. + TL (B1+B5)", fg_cal_tl2, vrai_ext2, sat2),
        evaluer_methode("Hybride EKF + TL (B1+B2+B5)", ekf_tl2, vrai_ext2, sat2),
        evaluer_methode("Hybride complet + TL (B1-B5)", rts_tl2, vrai_ext2, sat2),
    ]
    df = tableau_comparatif(metriques)
    preservation = evaluer_preservation_pics(rts_tl2, vrai_ext2, fond_nT=fond_nT)

    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    df.to_csv(dossier / "metriques_comparaison.csv", index=False)

    chemins = generer_figures_demo(
        t2,
        vrai_ext2,
        fg_brut2,
        opm2,
        ekf2,
        rts2,
        module_fg_cal=fg_cal2,
        module_hybride_tl=rts_tl2,
        metriques_personnalisees=metriques,
        atomique_sature=sat2,
        fond_nT=fond_nT,
        dossier_sortie=dossier,
    )

    p4 = generer_figure_tolles_lawson(
        t2=t2,
        perturbation_vraie=vol2["module_tot_vrai_nT"] - vrai_ext2,
        perturbation_estimee=pert_est2,
        t1=vol1["t_s"],
        B_ext1=vol1["B_ext_corps_nT"],
        B_est1=rts1.B_est_nT,
        residus_capteurs1=rts1.module_est_nT - vol1["module_tot_vrai_nT"],
        sat1=vol1["atomique_sature"],
        B_ext2=vol2["B_ext_corps_nT"],
        B_est2=rts2.B_est_nT,
        residus_capteurs2=rts2.module_est_nT - vol2["module_tot_vrai_nT"],
        module_ext2=vrai_ext2,
        fond_nT=fond_nT,
        params_drone=params_drone,
        dossier_sortie=dossier,
    )
    chemins.append(p4)

    p5 = generer_cartes_comparatives(
        x_mes_m=vol2["x_mes_m"],
        y_mes_m=vol2["y_mes_m"],
        demi_tour=vol2["demi_tour"],
        module_vrai=vrai_ext2,
        module_traite=rts_tl2,
        module_opm=opm2,
        fond_nT=fond_nT,
        terrain=vol2["terrain"],
        zone=vol2["zone"],
        dossier_sortie=dossier,
    )
    chemins.append(p5)

    p6 = generer_courbe_champ_reel_vs_traite(
        t_s=t2,
        x_mes_m=vol2["x_mes_m"],
        y_mes_m=vol2["y_mes_m"],
        ligne=vol2["ligne"],
        demi_tour=vol2["demi_tour"],
        module_vrai=vrai_ext2,
        module_traite=rts_tl2,
        module_opm=opm2,
        fond_nT=fond_nT,
        terrain=vol2["terrain"],
        direction=str(vol2["params_scenario"]["direction"]),
        dossier_sortie=dossier,
    )
    chemins.append(p6)

    print(f"\n=== Calibration 3D (B1) : observable={cal_3d.observable}, cond={cal_3d.conditionnement:.1f} ===")
    print(f"=== Tolles-Lawson (B5, d={distance_drone_m:.2f} m) : {cal_tl.rmse_avant_nT:.2f} -> {cal_tl.rmse_apres_nT:.3f} nT (FOM={cal_tl.facteur_amelioration:.1f}x) ===")
    print("\n=== Bilan comparatif des méthodes (vs vérité terrain hors drone) ===")
    print(df.to_string(index=False))
    print("\n=== Préservation du pic maximal (Hybride complet B1-B5) ===")
    for k, v in preservation.items():
        print(f"  {k}: {v:.4f}")

    return df, preservation, chemins


if __name__ == "__main__":
    executer_demo_complete()
