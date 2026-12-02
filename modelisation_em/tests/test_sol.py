"""Tests du bruit géologique (sol.py) et de son intégration. Lancer depuis modelisation_em :  py -m pytest tests"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sol import CarteSol  # noqa: E402
from scenario import generer_scenario, changer_niveau_sol  # noqa: E402

ZONE = (0, 20, 0, 20)


def test_ecart_type_a_la_hauteur_de_reference():
    c = CarteSol(ZONE, sigma_nT=2.0, h_ref=1.0, seed=0)
    assert np.isclose(c.carte(1.0).std(), 2.0)


def test_le_bruit_diminue_quand_on_monte():
    c = CarteSol(ZONE, sigma_nT=2.0, h_ref=1.0, seed=0)
    s = [c.carte(h).std() for h in (0.3, 0.5, 1.0, 2.0)]
    assert s[0] > s[1] > s[2] > s[3]


def test_carte_fixe_et_reproductible():
    a = CarteSol(ZONE, sigma_nT=1.0, seed=3)
    b = CarteSol(ZONE, sigma_nT=1.0, seed=3)
    pts = np.array([[1.0, 2.0], [5.5, 7.25], [19.0, 0.5]])
    va = a.valeurs(pts[:, 0], pts[:, 1], np.ones(3))
    vb = b.valeurs(pts[:, 0], pts[:, 1], np.ones(3))
    assert np.allclose(va, vb)                                        # même graine → même carte
    assert np.allclose(va, a.valeurs(pts[:, 0], pts[:, 1], np.ones(3)))  # même endroit → même valeur


def test_proportionnel_a_sigma():
    a = CarteSol(ZONE, sigma_nT=1.0, seed=5)
    b = CarteSol(ZONE, sigma_nT=3.0, seed=5)
    assert np.allclose(3 * a.carte(1.0), b.carte(1.0))


def test_hurst_regle_la_rugosite():
    # H petit → plus de petits détails : les différences entre points voisins sont plus grandes
    rugueuse = CarteSol(ZONE, sigma_nT=1.0, hurst=0.1, seed=2).carte(0.3)
    lisse = CarteSol(ZONE, sigma_nT=1.0, hurst=0.6, seed=2).carte(0.3)
    assert np.abs(np.diff(rugueuse, axis=1)).mean() > np.abs(np.diff(lisse, axis=1)).mean()


def test_interpolation_en_hauteur():
    c = CarteSol(ZONE, sigma_nT=2.0, seed=1)
    x, y = np.full(3, 7.3), np.full(3, 4.1)
    z = np.array([0.9, 1.0, 1.1])
    v = c.valeurs(x, y, z)
    exact = [c.valeurs(x[:1], y[:1], z[i:i + 1])[0] for i in range(3)]
    assert np.allclose(v, exact, atol=0.02)


def test_point_hors_carte_refuse():
    c = CarteSol(ZONE, sigma_nT=1.0, marge=1.0)
    with pytest.raises(ValueError):
        c.valeurs([50.0], [5.0], [1.0])


def test_scenario_sans_sol_inchange_et_avec_sol_additif():
    reglages = dict(zone=[0, 6, 0, 6], n_mines=2, seed=1)
    s0, _, _ = generer_scenario(**reglages)
    s1, _, p1 = generer_scenario(**reglages, sigma_sol_nT=2.0)
    assert (s0["sol_nT"] == 0).all()
    assert np.allclose(s1["dB_mines"], s0["dB_total"])                 # les objets ne changent pas
    assert np.allclose(s1["dB_total"], s1["dB_mines"] + s1["sol_nT"])  # total = objets + sol
    assert 1.0 < s1["sol_nT"].std() < 3.5


def test_changer_niveau_sol_apres_coup():
    s, _, p = generer_scenario(zone=[0, 6, 0, 6], n_mines=2, seed=1, sigma_sol_nT=2.0)
    s_calme, p_calme = changer_niveau_sol(s, p, 0.5)
    s_direct, _, _ = generer_scenario(zone=[0, 6, 0, 6], n_mines=2, seed=1, sigma_sol_nT=0.5)
    cols = ["Bx", "By", "Bz", "B_total", "dB_total", "sol_nT"]
    assert np.allclose(s_calme[cols], s_direct[cols], atol=1e-6)        # identique à une nouvelle simulation
    assert p_calme["sigma_sol_nT"] == 0.5 and p["sigma_sol_nT"] == 2.0  # l'original n'est pas modifié
    s_zero, _ = changer_niveau_sol(s, p, 0.0)
    assert np.allclose(s_zero["dB_total"], s_zero["dB_mines"])


def test_changer_niveau_sol_sans_sol_refuse():
    s, _, p = generer_scenario(zone=[0, 4, 0, 4], n_mines=1, seed=1)
    with pytest.raises(ValueError):
        changer_niveau_sol(s, p, 1.0)