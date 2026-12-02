"""Tests des incertitudes du vol (altitude, altimètre, GPS). Lancer depuis modelisation_em :  py -m pytest tests"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trajectoire import serpentin, bruit_lisse  # noqa: E402
from scenario import generer_scenario  # noqa: E402


def test_vol_parfait_par_defaut():
    tr = serpentin(zone=(0, 5, 0, 5), h=0.8)
    assert np.allclose(tr["z"], 0.8) and np.allclose(tr["z_mes"], 0.8)
    assert np.allclose(tr["x_mes"], tr["x"]) and np.allclose(tr["y_mes"], tr["y"])


def test_bruit_lisse_ecart_type_et_memoire():
    t = np.arange(0, 2000, 0.01)                       # long enregistrement à 100 Hz
    x = bruit_lisse(t, sigma=0.05, tau=2.0, rng=np.random.default_rng(0))
    assert abs(x.std() - 0.05) < 0.005                  # bon écart-type
    corr = lambda d: np.corrcoef(x[:-d], x[d:])[0, 1]   # corrélation à un décalage de d mesures
    assert corr(1) > 0.99                               # 10 ms plus tard : presque identique
    assert abs(corr(200) - np.exp(-1)) < 0.05           # 2 s plus tard (= tau) : corrélation ≈ 1/e


def test_hauteur_vraie_varie_et_altimetre_mesure_avec_erreur():
    tr = serpentin(zone=(0, 20, 0, 20), h=1.0, sigma_h=0.05, tau_h=2.0,
                   sigma_alti=0.01, biais_alti=0.03, seed_vol=4)
    assert 0.03 < tr["z"].std() < 0.07                  # hauteur vraie ≈ 1 m ± 5 cm
    erreur = tr["z_mes"] - tr["z"]
    assert abs(erreur.mean() - 0.03) < 0.002            # biais de l'altimètre
    assert abs(erreur.std() - 0.01) < 0.002             # bruit de l'altimètre


def test_erreur_gps():
    tr = serpentin(zone=(0, 20, 0, 20), sigma_xy=0.02, tau_xy=1.0, seed_vol=1)
    assert 0.01 < (tr["x_mes"] - tr["x"]).std() < 0.03
    assert 0.01 < (tr["y_mes"] - tr["y"]).std() < 0.03


def test_meme_graine_meme_vol():
    a = serpentin(zone=(0, 5, 0, 5), sigma_h=0.05, sigma_xy=0.02, seed_vol=7)
    b = serpentin(zone=(0, 5, 0, 5), sigma_h=0.05, sigma_xy=0.02, seed_vol=7)
    assert a.equals(b)


def test_le_champ_suit_la_hauteur_vraie():
    # Même terrain, même vol, mais hauteur variable : le champ change ; avec h fixe on retrouve l'original.
    reglages = dict(zone=[0, 6, 0, 6], n_mines=2, facteur_Q=0.0, seed=1)
    s0, _, _ = generer_scenario(**reglages)
    s1, _, _ = generer_scenario(**reglages, sigma_h=0.05, seed_vol=2)
    s2, _, _ = generer_scenario(**reglages, sigma_alti=0.05, seed_vol=2)
    assert not np.allclose(s0["dB_total"], s1["dB_total"])   # la hauteur vraie change le signal
    assert np.allclose(s0["dB_total"], s2["dB_total"])       # une erreur d'altimètre, elle, ne le change pas
    assert not np.allclose(s2["z_mes"], s2["z"])             # … mais la hauteur mesurée est fausse