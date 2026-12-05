"""Tests de la variation du champ terrestre dans le temps (externe.py). Lancer :  py -m pytest tests"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from externe import VariationExterne, station_de_base  # noqa: E402
from scenario import generer_scenario, station_de_base_depuis_params  # noqa: E402


def test_nulle_par_defaut():
    v = VariationExterne(600)
    assert np.allclose(v.valeurs(np.linspace(0, 600, 50)), 0)


def test_diurne_sur_une_journee():
    # Sur 24 h, la variation diurne seule fait 2 × amplitude crête à crête, minimum vers midi
    v = VariationExterne(86400, amplitude_diurne_nT=15.0, heure_debut_h=0.0)
    t = np.arange(0, 86400, 60.0)
    x = v.valeurs(t)
    assert np.isclose(x.max() - x.min(), 30.0, atol=0.01)
    assert abs(t[np.argmin(x)] / 3600 - 12) < 0.1


def test_diurne_sur_un_vol_de_10_minutes():
    # Sur 10 min en milieu de matinée, la dérive diurne ne fait que quelques dixièmes de nT à 1 nT
    v = VariationExterne(600, amplitude_diurne_nT=15.0, heure_debut_h=9.0)
    derive = abs(v.valeurs([600.0])[0])
    assert 0.1 < derive < 1.0
    assert v.valeurs([0.0])[0] == 0                    # 0 au début du vol


def test_micropulsations_ecart_type():
    v = VariationExterne(20000, sigma_pulsations_nT=0.5, tau_pulsations_s=60, seed=3)
    x = v.valeurs(np.arange(0, 20000, 1.0))
    assert abs(x.std() - 0.5) < 0.1
    assert v.valeurs([0.0])[0] == 0                    # comptée à partir du début du vol


def test_meme_valeur_pour_le_drone_et_la_station():
    v = VariationExterne(300, amplitude_diurne_nT=10, sigma_pulsations_nT=0.5, seed=2)
    t_base, mesure = station_de_base(v, 300, fs_base=1.0, sigma_base_nT=0.0)
    assert np.allclose(mesure, v.valeurs(t_base))        # la station voit exactement la même variation


def test_correction_station_de_base_dans_un_scenario():
    # La correction de station de base retire la variation externe (au bruit de la station près)
    reglages = dict(zone=[0, 6, 0, 6], n_mines=2, seed=1, amplitude_diurne_nT=20,
                    sigma_pulsations_nT=1.0, seed_externe=4)
    s, _, p = generer_scenario(**reglages)
    assert s["externe_nT"].std() > 0.3
    t_base, dB_base = station_de_base_depuis_params(p, s["t"].iloc[-1])
    corrige = s["dB_total"] - np.interp(s["t"], t_base, dB_base)
    residu = corrige - s["dB_mines"]
    assert residu.abs().max() < 0.1                     # quelques centièmes de nT au plus
    # Égalité au second ordre près (dB_total = norme exacte du vecteur, écart ~ pT)
    assert np.allclose(s["dB_total"], s["dB_mines"] + s["sol_nT"] + s["externe_nT"], rtol=0, atol=0.01)