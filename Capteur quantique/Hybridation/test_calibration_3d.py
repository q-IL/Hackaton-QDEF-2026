import numpy as np
import pytest

from hybridation.calibration_3d import (
    appliquer_calibration,
    calibrer_fluxgate_3d,
)

# Champ terrestre de référence du repo (modelisation_em : ||B0|| = 47 000 nT, I = 62°)
B0_ENU = np.array([577.599, 22057.602, -41498.537], dtype=float)

# Modèle de défauts Fluxgate réaliste (A triangulaire inférieure : gains + non-orthogonalités)
A_VRAI = np.array(
    [
        [1.020, 0.000, 0.000],
        [0.008, 0.985, 0.000],
        [-0.005, 0.006, 1.015],
    ],
    dtype=float,
)
B0_BIAIS_VRAI = np.array([120.0, -85.0, 210.0], dtype=float)


def tourner_enu_vers_corps(
    B_enu: np.ndarray,
    roulis: np.ndarray,
    tangage: np.ndarray,
    lacet: np.ndarray,
) -> np.ndarray:
    """Projette B_enu (shape (3,) ou (N, 3)) dans le repère corps via Rx(phi) @ Ry(theta) @ Rz(psi)."""
    c_r, s_r = np.cos(roulis), np.sin(roulis)
    c_t, s_t = np.cos(tangage), np.sin(tangage)
    c_l, s_l = np.cos(lacet), np.sin(lacet)

    B = np.broadcast_to(B_enu, (len(roulis), 3))
    bx, by, bz = B[:, 0], B[:, 1], B[:, 2]

    # 1. Rotation lacet (autour de z)
    x1 = c_l * bx + s_l * by
    y1 = -s_l * bx + c_l * by
    z1 = bz

    # 2. Rotation tangage (autour de y)
    x2 = c_t * x1 - s_t * z1
    y2 = y1
    z2 = s_t * x1 + c_t * z1

    # 3. Rotation roulis (autour de x)
    x3 = x2
    y3 = c_r * y2 + s_r * z2
    z3 = -s_r * y2 + c_r * z2

    return np.column_stack([x3, y3, z3])


def generer_manoeuvre_3d(
    n: int = 1000,
    amp_roulis_deg: float = 35.0,
    amp_tangage_deg: float = 35.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Génère (roulis, tangage, lacet) en radians pour une manœuvre de calibration."""
    rng = np.random.default_rng(seed)
    roulis = np.deg2rad(rng.uniform(-amp_roulis_deg, amp_roulis_deg, size=n))
    tangage = np.deg2rad(rng.uniform(-amp_tangage_deg, amp_tangage_deg, size=n))
    lacet = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return roulis, tangage, lacet


def test_calibration_3d_parfaite_sans_bruit():
    """Test 1 : retrouve exactement b0 et A sur une manœuvre 3D sans bruit."""
    roulis, tangage, lacet = generer_manoeuvre_3d(n=1000)
    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)

    B_fg = (B_corps @ A_VRAI.T) + B0_BIAIS_VRAI
    B_opm = np.linalg.norm(B_corps, axis=1)

    res = calibrer_fluxgate_3d(B_fg, B_opm)

    assert res.succes is True
    assert res.observable is True
    assert res.conditionnement < 200.0
    assert np.allclose(res.b0, B0_BIAIS_VRAI, atol=1e-6)
    assert np.allclose(res.A, A_VRAI, atol=1e-9)
    assert res.rmse_avant_nT > 100.0
    assert res.rmse_apres_nT < 1e-6


def test_calibration_3d_robuste_bruit_nan_et_glitches():
    """Test 2 : résiste au bruit capteur, à 15 % de zones mortes (NaN) et aux glitches OPM."""
    rng = np.random.default_rng(123)
    n = 1500
    roulis, tangage, lacet = generer_manoeuvre_3d(n=n, seed=123)
    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)

    # Bruit réaliste : Fluxgate 100 pT (0.1 nT), OPM 5 pT (0.005 nT)
    B_fg = (B_corps @ A_VRAI.T) + B0_BIAIS_VRAI + rng.normal(0.0, 0.1, size=(n, 3))
    B_opm = np.linalg.norm(B_corps, axis=1) + rng.normal(0.0, 0.005, size=n)

    # 15 % de zones mortes OPM (NaN)
    n_nan = int(0.15 * n)
    idx_nan = rng.choice(n, size=n_nan, replace=False)
    B_opm[idx_nan] = np.nan

    # 10 glitches non filtrés de +500 nT dans les points valides restants
    idx_valides = np.flatnonzero(np.isfinite(B_opm))
    idx_glitches = rng.choice(idx_valides, size=10, replace=False)
    B_opm[idx_glitches] += 500.0

    res = calibrer_fluxgate_3d(B_fg, B_opm, seuil_huber_nT=2.0)

    assert res.succes is True
    assert res.observable is True
    assert res.n_points_utilises == n - n_nan
    # La MAD reste proche du bruit Fluxgate (~0.07 nT) malgré les 10 glitches de +500 nT
    assert res.mad_apres_nT < 0.15
    assert np.linalg.norm(res.b0 - B0_BIAIS_VRAI) < 1.0

    # Vérification hors glitches : la RMSE des inliers chute au plancher de bruit (~0.1 nT)
    masque_inliers = np.isfinite(B_opm)
    masque_inliers[idx_glitches] = False
    B_cal = appliquer_calibration(B_fg[masque_inliers], res.L, res.b0)
    rmse_inliers = float(
        np.sqrt(np.mean((np.linalg.norm(B_cal, axis=1) - B_opm[masque_inliers]) ** 2))
    )
    assert rmse_inliers < 0.15


def test_observabilite_echoue_en_lacet_seul():
    """Test 3 : détecte automatiquement le manque de roulis/tangage (lacet seul)."""
    n = 1000
    roulis = np.zeros(n)
    tangage = np.zeros(n)
    lacet = np.linspace(0.0, 2.0 * np.pi, n)

    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)
    B_fg = (B_corps @ A_VRAI.T) + B0_BIAIS_VRAI
    B_opm = np.linalg.norm(B_corps, axis=1)

    res = calibrer_fluxgate_3d(B_fg, B_opm)

    assert res.observable is False
    assert res.conditionnement > 1e6


def test_calibration_valide_sous_champ_variable():
    """Test 4 : fonctionne même si ||B(t)|| varie fortement (±300 nT d'anomalies)."""
    rng = np.random.default_rng(7)
    n = 1000
    roulis, tangage, lacet = generer_manoeuvre_3d(n=n, seed=7)

    # Champ ambiant non uniforme (ex. anomalies locales de ±300 nT pendant la manœuvre)
    B_enu_var = B0_ENU + rng.uniform(-300.0, 300.0, size=(n, 3))
    B_corps = tourner_enu_vers_corps(B_enu_var, roulis, tangage, lacet)

    B_fg = (B_corps @ A_VRAI.T) + B0_BIAIS_VRAI
    B_opm = np.linalg.norm(B_corps, axis=1)

    res = calibrer_fluxgate_3d(B_fg, B_opm)

    assert res.succes is True
    assert res.observable is True
    assert np.allclose(res.b0, B0_BIAIS_VRAI, atol=1e-5)
    assert np.allclose(res.A, A_VRAI, atol=1e-8)
    assert res.rmse_apres_nT < 1e-5


def test_metrique_invariante_pour_A_quelconque():
    """Test 5 : si A_vrai n'est pas triangulaire, b0 et la métrique L^T L restent exacts."""
    A_non_tri = np.array(
        [
            [1.015, 0.010, -0.004],
            [-0.007, 0.990, 0.008],
            [0.006, -0.005, 1.012],
        ],
        dtype=float,
    )
    roulis, tangage, lacet = generer_manoeuvre_3d(n=1000, seed=99)
    B_corps = tourner_enu_vers_corps(B0_ENU, roulis, tangage, lacet)

    B_fg = (B_corps @ A_non_tri.T) + B0_BIAIS_VRAI
    B_opm = np.linalg.norm(B_corps, axis=1)

    res = calibrer_fluxgate_3d(B_fg, B_opm)

    L_vrai = np.linalg.inv(A_non_tri)
    assert res.observable is True
    assert np.allclose(res.b0, B0_BIAIS_VRAI, atol=1e-5)
    assert np.allclose(res.L.T @ res.L, L_vrai.T @ L_vrai, atol=1e-8)
    assert res.rmse_apres_nT < 1e-5