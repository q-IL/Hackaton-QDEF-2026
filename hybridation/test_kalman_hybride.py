import sys
from pathlib import Path

import numpy as np

from hybridation.calibration_3d import calibrer_fluxgate_3d
from hybridation.kalman_hybride import ParametresKalman, filtrer_kalman_hybride, lisseur_rts
from hybridation.test_calibration_3d import B0_ENU, tourner_enu_vers_corps


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_reduction_bruit_norme_et_coherence_3d():
    rng = np.random.default_rng(1)
    t_s = np.arange(0.0, 5.0, 0.001)
    n = t_s.size

    roulis = np.deg2rad(15.0 * np.sin(2.0 * np.pi * 0.4 * t_s))
    tangage = np.deg2rad(12.0 * np.cos(2.0 * np.pi * 0.3 * t_s))
    lacet = 0.5 * t_s

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    B_fg = B_corps + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    res = filtrer_kalman_hybride(t_s, B_fg, B_opm)

    assert np.allclose(np.linalg.norm(res.B_est_nT, axis=1), res.module_est_nT, atol=1e-12)
    assert res.opm_utilise.all()

    rmse_fg = _rmse(np.linalg.norm(B_fg, axis=1), module_vrai)
    rmse_kalman = _rmse(res.module_est_nT, module_vrai)
    assert rmse_kalman < 0.03
    assert rmse_kalman < 0.4 * rmse_fg


def test_suivi_derive_thermique_biais():
    rng = np.random.default_rng(2)
    t_s = np.arange(0.0, 20.0, 0.001)
    n = t_s.size

    # Excitation multi-axes pour rendre les 3 axes du biais observables en continu
    roulis = np.deg2rad(25.0 * np.sin(2.0 * np.pi * 0.35 * t_s))
    tangage = np.deg2rad(25.0 * np.cos(2.0 * np.pi * 0.27 * t_s))
    lacet = 0.4 * t_s

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_0 = np.array([2.0, -1.5, 3.0])
    derive_par_s = np.array([0.25, -0.20, 0.30])  # +5, -4, +6 nT sur 20 s
    biais_vrai = biais_0 + t_s[:, None] * derive_par_s[None, :]

    B_fg = B_corps + biais_vrai + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    params = ParametresKalman(sigma_derive_b=0.5)
    res = filtrer_kalman_hybride(t_s, B_fg, B_opm, params=params)

    # Sur la seconde moitié du vol, le biais 3D suit la dérive et la norme est propre
    moitie = n // 2
    err_biais = np.linalg.norm(res.biais_est_nT[moitie:] - biais_vrai[moitie:], axis=1)
    assert float(np.mean(err_biais)) < 0.85
    assert _rmse(res.module_est_nT[moitie:], module_vrai[moitie:]) < 0.02


def test_continuite_saturation_et_zone_morte_sur_mine():
    rng = np.random.default_rng(3)
    t_s = np.arange(0.0, 10.0, 0.001)
    n = t_s.size

    # Phase 0..4 s : manœuvre douce pour apprendre le biais résiduel 3D avant le survol
    roulis = np.where(t_s < 4.5, np.deg2rad(20.0 * np.sin(2.0 * np.pi * 0.6 * t_s)), 0.0)
    tangage = np.where(t_s < 4.5, np.deg2rad(20.0 * np.cos(2.0 * np.pi * 0.45 * t_s)), 0.0)
    lacet = np.where(t_s < 4.5, 0.8 * t_s, 0.8 * 4.5)

    u0 = B0_ENU / np.linalg.norm(B0_ENU)
    anomalie = 60.0 * np.exp(-0.5 * ((t_s - 7.0) / 0.20) ** 2)
    B_enu = B0_ENU[None, :] + anomalie[:, None] * u0[None, :]

    B_corps = tourner_enu_vers_corps(B_enu, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_res = np.array([8.0, -5.0, 6.0])
    B_fg = B_corps + biais_res + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    # L'OPM sature à +28.6 nT et subit une zone morte NaN juste après le sommet
    fond = np.linalg.norm(B0_ENU)
    sature = anomalie > 28.6
    B_opm_sat = np.where(sature, fond + 28.6, B_opm)
    zone_morte = (t_s >= 7.10) & (t_s <= 7.25)
    B_opm_sat[zone_morte] = np.nan

    res = filtrer_kalman_hybride(t_s, B_fg, B_opm_sat, atomique_sature=sature)

    assert not res.opm_utilise[sature | zone_morte].any()

    fenetre_mine = (t_s >= 6.4) & (t_s <= 7.6)
    rmse_mine_kalman = _rmse(res.module_est_nT[fenetre_mine], module_vrai[fenetre_mine])
    err_max_opm = float(np.nanmax(np.abs(B_opm_sat[fenetre_mine] - module_vrai[fenetre_mine])))
    assert err_max_opm > 30.0
    assert rmse_mine_kalman < 0.25

    # Absence de saut brutal aux bords de la saturation
    diffs_mine = np.abs(np.diff(res.module_est_nT[fenetre_mine]))
    assert float(np.max(diffs_mine)) < 0.7


def test_gating_mahalanobis_rejette_glitch_non_signale():
    rng = np.random.default_rng(4)
    t_s = np.arange(0.0, 2.0, 0.001)
    n = t_s.size

    B_corps = np.broadcast_to(B0_ENU, (n, 3)).copy()
    module_vrai = np.linalg.norm(B_corps, axis=1)

    B_fg = B_corps + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    # Glitches non signalés (+500 nT) entre k=1000 et k=1005
    idx_glitch = slice(1000, 1005)
    B_opm[idx_glitch] += 500.0

    params = ParametresKalman(seuil_mahalanobis_sq=16.0)
    res = filtrer_kalman_hybride(t_s, B_fg, B_opm, params=params)

    assert not res.opm_utilise[idx_glitch].any()
    assert (res.d2_mahalanobis[idx_glitch] > params.seuil_mahalanobis_sq).all()
    assert float(np.max(np.abs(res.module_est_nT[idx_glitch] - module_vrai[idx_glitch]))) < 0.5
    assert float(np.max(np.abs(res.biais_est_nT[idx_glitch] - res.biais_est_nT[999]))) < 0.2


def test_saut_inter_lignes_conserve_biais():
    rng = np.random.default_rng(5)
    t0 = np.arange(0.0, 3.0, 0.001)
    t1 = np.arange(8.0, 10.0, 0.001)  # Saut sec de 5.0 s
    t_s = np.concatenate([t0, t1])
    n0, n = t0.size, t_s.size

    roulis = np.concatenate([np.deg2rad(20.0 * np.sin(2.0 * np.pi * 0.7 * t0)), np.zeros_like(t1)])
    tangage = np.concatenate([np.deg2rad(20.0 * np.cos(2.0 * np.pi * 0.5 * t0)), np.zeros_like(t1)])
    lacet = np.concatenate([0.9 * t0, np.full_like(t1, np.pi)])  # Changement sec de cap à 180°

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_vrai = np.array([5.0, -4.0, 6.0])
    B_fg = B_corps + biais_vrai + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    res = filtrer_kalman_hybride(t_s, B_fg, B_opm)

    assert int(res.saut_ligne.sum()) == 1
    assert bool(res.saut_ligne[n0]) is True

    # Le biais appris avant le saut est conservé juste après, sans transitoire
    assert np.linalg.norm(res.biais_est_nT[n0] - res.biais_est_nT[n0 - 1]) < 0.5
    assert _rmse(res.module_est_nT[n0:], module_vrai[n0:]) < 0.05


def test_chaine_complete_brique1_et_brique2_sur_simulateur_equipe():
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

    # Phase 1 : court vol de calibration 3D (sans mines) -> Brique 1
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
    assert cal.observable is True

    # Phase 2 : vol de détection sur grosses mines (saturation OPM) + dérive thermique -> Brique 2
    vol_det = cc2.simuler(
        champ=dict(
            zone=[0.0, 3.0, 0.0, 3.0],
            espacement=0.5,
            h=0.5,
            n_m16=0,
            n_grosses=3,
            sigma_sol_nT=1.0,
            sigma_roulis_deg=2.0,
            sigma_tangage_deg=2.0,
            sigma_lacet_deg=2.0,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=3,
            seed_attitude=11,
        ),
        fluxgate={**defauts_fg, "derive_T_K_par_s": 0.5},
    )
    mes = vol_det["mesures"]
    assert mes["atomique_sature"].any()

    B_fg = mes[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy()
    B_opm = mes["module_atomique_nT"].to_numpy()
    sat = mes["atomique_sature"].to_numpy()
    vrai = mes["module_vrai_nT"].to_numpy()

    res = filtrer_kalman_hybride(
        mes["t_s"].to_numpy(),
        B_fg,
        B_opm,
        cal=cal,
        atomique_sature=sat,
        params=ParametresKalman(sigma_derive_b=0.2),
    )

    rmse_kalman = _rmse(res.module_est_nT, vrai)
    rmse_fg_brut = _rmse(mes["module_fluxgate_nT"].to_numpy(), vrai)
    valides_opm = np.isfinite(B_opm)
    rmse_opm_seul = _rmse(B_opm[valides_opm], vrai[valides_opm])

    assert rmse_fg_brut > 200.0
    assert rmse_opm_seul > 50.0
    assert rmse_kalman < 1.0
    assert rmse_kalman < 0.01 * rmse_opm_seul

    # Sur les points OPM sains (hors saturation et décrochage), le Kalman est au niveau quantique
    sains = (~sat) & valides_opm & (np.abs(B_opm - vrai) < 0.2)
    assert float(res.opm_utilise[sains].mean()) > 0.95
    assert _rmse(res.module_est_nT[sains], vrai[sains]) < 0.15

    # Sur les points décrochés non signalés, le gating chi² rejette l'OPM
    decroches = (~sat) & valides_opm & (np.abs(B_opm - vrai) > 5.0)
    assert decroches.any()
    assert float(res.opm_utilise[decroches].mean()) < 0.01


def test_rts_reduit_retard_derive_thermique():
    rng = np.random.default_rng(12)
    t_s = np.arange(0.0, 20.0, 0.001)
    n = t_s.size

    roulis = np.deg2rad(25.0 * np.sin(2.0 * np.pi * 0.35 * t_s))
    tangage = np.deg2rad(25.0 * np.cos(2.0 * np.pi * 0.27 * t_s))
    lacet = 0.4 * t_s

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_0 = np.array([2.0, -1.5, 3.0])
    derive_par_s = np.array([0.25, -0.20, 0.30])
    biais_vrai = biais_0 + t_s[:, None] * derive_par_s[None, :]

    B_fg = B_corps + biais_vrai + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    res = filtrer_kalman_hybride(t_s, B_fg, B_opm, params=ParametresKalman(sigma_derive_b=0.5))
    rts = lisseur_rts(res)

    err_biais_ekf = np.linalg.norm(res.biais_est_nT - biais_vrai, axis=1)
    err_biais_rts = np.linalg.norm(rts.biais_est_nT - biais_vrai, axis=1)
    assert float(np.mean(err_biais_rts)) < 0.7 * float(np.mean(err_biais_ekf))
    assert _rmse(rts.module_est_nT, module_vrai) < 0.02


def test_rts_encadre_zone_saturee_et_preserve_pic():
    rng = np.random.default_rng(13)
    t_s = np.arange(0.0, 10.0, 0.001)
    n = t_s.size

    roulis = np.deg2rad(20.0 * np.sin(2.0 * np.pi * 0.35 * t_s))
    tangage = np.deg2rad(20.0 * np.cos(2.0 * np.pi * 0.28 * t_s))
    lacet = 0.5 * t_s

    u0 = B0_ENU / np.linalg.norm(B0_ENU)
    anomalie = 60.0 * np.exp(-0.5 * ((t_s - 5.0) / 0.20) ** 2)
    B_enu = B0_ENU[None, :] + anomalie[:, None] * u0[None, :]

    B_corps = tourner_enu_vers_corps(B_enu, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_vrai = np.array([8.0, -5.0, 6.0]) + t_s[:, None] * np.array([0.4, -0.3, 0.5])[None, :]
    B_fg = B_corps + biais_vrai + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    fond = np.linalg.norm(B0_ENU)
    sature = anomalie > 28.6
    B_opm_sat = np.where(sature, fond + 28.6, B_opm)
    zone_morte = (t_s >= 5.10) & (t_s <= 5.25)
    B_opm_sat[zone_morte] = np.nan

    res = filtrer_kalman_hybride(
        t_s,
        B_fg,
        B_opm_sat,
        atomique_sature=sature,
        params=ParametresKalman(sigma_derive_b=0.8),
    )
    rts = lisseur_rts(res)

    fenetre_mine = (t_s >= 4.4) & (t_s <= 5.6)
    assert _rmse(rts.module_est_nT[fenetre_mine], module_vrai[fenetre_mine]) < 0.25
    assert abs(float(np.max(rts.module_est_nT[fenetre_mine]) - np.max(module_vrai[fenetre_mine]))) < 0.5

    err_biais_ekf_debut = float(np.mean(np.linalg.norm(res.biais_est_nT[:2000] - biais_vrai[:2000], axis=1)))
    err_biais_rts_debut = float(np.mean(np.linalg.norm(rts.biais_est_nT[:2000] - biais_vrai[:2000], axis=1)))
    assert err_biais_rts_debut <= err_biais_ekf_debut


def test_rts_respecte_saut_inter_lignes():
    rng = np.random.default_rng(14)
    t0 = np.arange(0.0, 3.0, 0.001)
    t1 = np.arange(8.0, 13.0, 0.001)
    t_s = np.concatenate([t0, t1])
    n0, n = t0.size, t_s.size

    # Ligne 0 : vol à plat (biais 3D peu observable) ; Ligne 1 : manœuvre 3D après saut de 5 s
    roulis = np.concatenate([np.zeros_like(t0), np.deg2rad(25.0 * np.sin(2.0 * np.pi * 0.5 * (t1 - 8.0)))])
    tangage = np.concatenate([np.zeros_like(t0), np.deg2rad(25.0 * np.cos(2.0 * np.pi * 0.4 * (t1 - 8.0)))])
    lacet = np.concatenate([np.zeros_like(t0), np.pi + 0.8 * (t1 - 8.0)])

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    module_vrai = np.linalg.norm(B_corps, axis=1)

    biais_vrai = np.array([5.0, -4.0, 6.0])
    B_fg = B_corps + biais_vrai + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = module_vrai + rng.normal(0.0, 0.005, size=n)

    res = filtrer_kalman_hybride(t_s, B_fg, B_opm)
    rts = lisseur_rts(res)

    assert int(rts.saut_ligne.sum()) == 1
    assert _rmse(rts.module_est_nT, module_vrai) < 0.1

    err_ekf_l0 = float(np.mean(np.linalg.norm(res.biais_est_nT[:n0] - biais_vrai, axis=1)))
    err_rts_l0 = float(np.mean(np.linalg.norm(rts.biais_est_nT[:n0] - biais_vrai, axis=1)))
    assert err_rts_l0 < err_ekf_l0
