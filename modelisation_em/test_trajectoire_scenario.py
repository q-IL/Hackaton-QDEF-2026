"""Tests de trajectoire.py et scenario.py. Lancer depuis modelisation_em :  python -m pytest tests"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trajectoire import serpentin  # noqa: E402
from scenario import generer_scenario, sauvegarder  # noqa: E402


def test_serpentin_ns_geometrie_et_temps():
    tr = serpentin(zone=(0, 4, 0, 10), h=1.0, v=2.0, fs=100, espacement=1.0,
                   direction="NS", duree_demi_tour=5.0)
    assert sorted(tr["ligne"].unique()) == [0, 1, 2, 3, 4]          # x = 0, 1, 2, 3, 4
    assert np.allclose(tr.groupby("ligne")["x"].first().to_numpy(), [0, 1, 2, 3, 4])
    l0, l1 = tr[tr.ligne == 0], tr[tr.ligne == 1]
    assert l0["cap"].iloc[0] == 0 and l1["cap"].iloc[0] == 180      # aller puis retour
    assert l0["y"].iloc[0] == 0 and l1["y"].iloc[0] == 10
    assert np.allclose(np.diff(l0["t"]), 0.01)                       # 1/fs dans une ligne
    assert np.isclose(l1["t"].iloc[0] - l0["t"].iloc[-1], 5.0)       # saut = demi-tour
    assert np.allclose(np.diff(l0["y"]), 0.02)                       # pas = v/fs
    assert (tr["z"] == 1.0).all()


def test_serpentin_eo_et_debord():
    tr = serpentin(zone=(0, 10, 0, 2), espacement=1.0, direction="EO", debord=3.0)
    assert set(tr["cap"]) == {90.0, 270.0}
    assert np.isclose(tr["x"].min(), -3) and np.isclose(tr["x"].max(), 13, atol=0.01)


def test_scenario_une_mine_pic_au_sud():
    # Une seule mine, sans rémanent : le pic doit être un peu au sud de la mine (inclinaison).
    serie, terrain, p = generer_scenario(zone=[0, 4, 0, 8], n_mines=1, types_mines=["M19_test"],
                                         facteur_Q=0.0, seed=2, h=1.0, espacement=0.1)
    m = terrain.iloc[0]
    pres = serie[np.abs(serie["x"] - m.x) < 0.05]
    y_pic = pres.loc[pres["dB_total"].idxmax(), "y"]
    assert m.y - 0.5 < y_pic < m.y                                   # au sud, à moins de 50 cm
    assert 20 < pres["dB_total"].max() < 120                         # ordre de grandeur réaliste
    assert np.allclose(np.linalg.norm(serie[["Bx", "By", "Bz"]], axis=1), serie["B_total"])


def test_scenario_reproductible_et_sauvegarde(tmp_path):
    s1, t1, _ = generer_scenario(n_mines=4, seed=5)
    s2, t2, _ = generer_scenario(n_mines=4, seed=5)
    assert s1[["Bx", "By", "Bz"]].equals(s2[["Bx", "By", "Bz"]]) and t1.equals(t2)
    chemins = sauvegarder(s1, t1, _, dossier=tmp_path, nom="test", avec_carte=True, pas_carte=0.5)
    assert len(chemins) == 6 and all(os.path.exists(c) for c in chemins)
    mesures = pd.read_csv(chemins[0])                  # ce que voit l'équipe détection : aucune vérité
    assert list(mesures.columns) == ["t", "x_mes", "y_mes", "z_mes", "cap", "ligne", "demi_tour",
                                     "Bx", "By", "Bz", "B_total", "dB_total",
                                     "roulis_deg", "tangage_deg", "lacet_deg",
                                     "Bx_corps", "By_corps", "Bz_corps"]
    verite_serie = pd.read_csv(chemins[1])             # la vérité le long du vol, à part
    assert list(verite_serie.columns) == ["t", "x", "y", "z", "dB_mines", "sol_nT", "externe_nT",
                                          "roulis_vrai_deg", "tangage_vrai_deg", "lacet_vrai_deg",
                                          "Bx_vrai", "By_vrai", "Bz_vrai"]
    with open(chemins[3], encoding="utf-8") as f:
        assert json.load(f)["seed"] == 5


def test_parametre_inconnu_refuse():
    try:
        generer_scenario(hauteur=2)
    except ValueError:
        return
    raise AssertionError("un paramètre mal orthographié doit être refusé")


def test_demi_tours_enregistres_continus():
    from trajectoire import serpentin
    for direction in ("NS", "EO"):
        tr = serpentin(zone=(0, 4, 0, 4), espacement=1.0, direction=direction, mesure_demi_tours=True)
        tr = tr.sort_values("t")
        # Pas de saut : ni en temps, ni en position
        assert np.diff(tr["t"]).max() < 1.5 / 250
        assert np.hypot(np.diff(tr["x"]), np.diff(tr["y"])).max() < 0.01
        virages = tr[tr["demi_tour"]]
        assert (virages["ligne"] >= 10_000).all()
        assert virages["ligne"].nunique() == 4                     # 5 lignes → 4 demi-tours
        for _, v in virages.groupby("ligne"):                      # le cap balaie ~180°
            cap = np.unwrap(np.radians(v["cap"]))
            assert abs(abs(np.degrees(cap[-1] - cap[0])) - 180) < 1
    # Sans l'option : comme avant
    assert not serpentin(zone=(0, 4, 0, 4))["demi_tour"].any()