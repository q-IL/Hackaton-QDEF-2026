import numpy as np

from hybridation.test_calibration_3d import B0_ENU, tourner_enu_vers_corps
from hybridation.tolles_lawson import (
    ParametresBruitDrone,
    appliquer_tolles_lawson,
    calibrer_tolles_lawson,
    simuler_champ_drone,
)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_loi_en_un_sur_d3_bruit_drone():
    t_s = np.arange(0.0, 4.0, 0.002)
    roulis = np.deg2rad(15.0 * np.sin(2.0 * np.pi * 0.4 * t_s))
    tangage = np.deg2rad(15.0 * np.cos(2.0 * np.pi * 0.3 * t_s))
    lacet = 0.5 * t_s
    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)

    b1 = simuler_champ_drone(t_s, B_corps, ParametresBruitDrone(distance_m=1.0))
    b2 = simuler_champ_drone(t_s, B_corps, ParametresBruitDrone(distance_m=2.0))
    b3 = simuler_champ_drone(t_s, B_corps, ParametresBruitDrone(distance_m=3.0))

    assert np.allclose(b1 / 8.0, b2, atol=1e-12)
    assert np.allclose(b1 / 27.0, b3, atol=1e-12)


def test_tolles_lawson_supprime_perturbation_drone_3d():
    rng = np.random.default_rng(21)
    t_s = np.arange(0.0, 20.0, 0.001)
    n = t_s.size

    # Cinématique réaliste (~1.5 s de période/corrélation)
    roulis = np.deg2rad(20.0 * np.sin(2.0 * np.pi * 0.25 * t_s) + 8.0 * np.sin(2.0 * np.pi * 0.53 * t_s))
    tangage = np.deg2rad(20.0 * np.cos(2.0 * np.pi * 0.21 * t_s) + 7.0 * np.cos(2.0 * np.pi * 0.47 * t_s))
    lacet = 0.35 * t_s

    B_ext_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    fond = float(np.linalg.norm(B0_ENU))

    B_drone = simuler_champ_drone(t_s, B_ext_corps, ParametresBruitDrone(distance_m=2.2))
    B_tot = B_ext_corps + B_drone

    B_fg_mes = B_tot + rng.normal(0.0, 0.1, size=(n, 3))
    module_opm_mes = np.linalg.norm(B_tot, axis=1) + rng.normal(0.0, 0.005, size=n)

    cal_tl = calibrer_tolles_lawson(t_s, B_fg_mes, module_opm_mes, fond)

    assert cal_tl.n_points_utilises == n
    assert cal_tl.rmse_avant_nT > 6.0
    assert cal_tl.rmse_apres_nT < 0.15
    assert cal_tl.facteur_amelioration > 60.0


def test_tolles_lawson_generalise_sur_vol_avec_mine_sans_ecraser_pic():
    rng = np.random.default_rng(22)
    params_drone = ParametresBruitDrone(distance_m=2.2)
    fond = float(np.linalg.norm(B0_ENU))

    # Vol 1 : manœuvre 3D sans mine pour calibrer Tolles-Lawson
    t_cal = np.arange(0.0, 20.0, 0.001)
    r_cal = np.deg2rad(22.0 * np.sin(2.0 * np.pi * 0.23 * t_cal) + 6.0 * np.sin(2.0 * np.pi * 0.51 * t_cal))
    p_cal = np.deg2rad(22.0 * np.cos(2.0 * np.pi * 0.19 * t_cal) + 6.0 * np.cos(2.0 * np.pi * 0.43 * t_cal))
    y_cal = 0.4 * t_cal
    B_cal_ext = tourner_enu_vers_corps(B0_ENU, r_cal, p_cal, y_cal)
    B_cal_tot = B_cal_ext + simuler_champ_drone(t_cal, B_cal_ext, params_drone)
    cal_tl = calibrer_tolles_lawson(
        t_cal,
        B_cal_tot + rng.normal(0.0, 0.1, size=B_cal_tot.shape),
        np.linalg.norm(B_cal_tot, axis=1) + rng.normal(0.0, 0.005, size=t_cal.size),
        fond,
    )

    # Vol 2 : nouvelles orientations + anomalie de mine +60 nT
    t_vol = np.arange(0.0, 12.0, 0.001)
    r_vol = np.deg2rad(10.0 * np.sin(2.0 * np.pi * 0.30 * t_vol + 0.7))
    p_vol = np.deg2rad(10.0 * np.cos(2.0 * np.pi * 0.27 * t_vol + 1.1))
    y_vol = 1.2 + 0.6 * t_vol

    u0 = B0_ENU / np.linalg.norm(B0_ENU)
    anom = 60.0 * np.exp(-0.5 * ((t_vol - 6.0) / 0.20) ** 2)
    B_enu = B0_ENU[None, :] + anom[:, None] * u0[None, :]
    B_ext = tourner_enu_vers_corps(B_enu, r_vol, p_vol, y_vol)
    vrai_ext = np.linalg.norm(B_ext, axis=1)

    B_tot = B_ext + simuler_champ_drone(t_vol, B_ext, params_drone)
    mod_mes = np.linalg.norm(B_tot, axis=1) + rng.normal(0.0, 0.01, size=t_vol.size)
    B_vec_mes = B_tot + rng.normal(0.0, 0.1, size=B_tot.shape)

    mod_comp, _ = appliquer_tolles_lawson(t_vol, B_vec_mes, mod_mes, cal_tl)

    assert _rmse(mod_mes, vrai_ext) > 5.0
    assert _rmse(mod_comp, vrai_ext) < 0.25
    assert abs(float(np.max(mod_comp) - np.max(vrai_ext))) < 0.5


def test_tolles_lawson_gere_sauts_inter_lignes():
    t0 = np.arange(0.0, 2.0, 0.001)
    t1 = np.arange(7.0, 9.0, 0.001)
    t_s = np.concatenate([t0, t1])

    roulis = np.concatenate([np.zeros_like(t0), np.zeros_like(t1)])
    tangage = np.concatenate([np.zeros_like(t0), np.zeros_like(t1)])
    lacet = np.concatenate([np.zeros_like(t0), np.full_like(t1, np.pi)])

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    b_drone = simuler_champ_drone(t_s, B_corps, ParametresBruitDrone(distance_m=2.2))

    # Sur deux lignes rectilignes constantes, les courants de Foucault doivent être nuls même à la frontière du saut
    perm_ind = (1.0 / 2.2) ** 3 * (
        np.array(ParametresBruitDrone().permanent_ref_nT)[None, :]
        + B_corps @ np.array(ParametresBruitDrone().induit_ref).T
    )
    assert np.allclose(b_drone, perm_ind, atol=1e-9)
