"""Tests de champ.py et mines.py. Lancer depuis le dossier modelisation_em :  python -m pytest tests"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from champ import b0_vecteur, champ_dipoles, champ_total, T_EN_NT  # noqa: E402
from mines import generer_terrain, tableaux, directions_aleatoires, moment_sphere  # noqa: E402


def test_b0_norme_et_composantes():
    B0 = b0_vecteur(47000, 62, 1.5)
    assert np.isclose(np.linalg.norm(B0) * T_EN_NT, 47000)
    assert B0[1] > 0 and B0[2] < 0          # vers le nord et vers le bas
    assert np.allclose(B0 * 1e6, [0.58, 22.06, -41.50], atol=0.01)


def test_valeur_sur_l_axe():
    # Dipôle vertical de 0,48 A·m² ; point 1 m au-dessus : B = 2e-7 · m / r³ = 96 nT, vertical
    dB = champ_dipoles([[0, 0, 1]], [[0, 0, 0]], [[0, 0, 0.48]])
    assert np.allclose(dB[0] * T_EN_NT, [0, 0, 96.0])


def test_valeur_equatoriale():
    # Dans le plan équatorial : B = −1e-7 · m / r³ (moitié de l'axe, sens opposé)
    dB = champ_dipoles([[1, 0, 0]], [[0, 0, 0]], [[0, 0, 0.48]])
    assert np.allclose(dB[0] * T_EN_NT, [0, 0, -48.0])


def test_loi_en_1_sur_r3():
    m = [[0.3, -0.2, 0.5]]
    b1 = champ_dipoles([[0.4, 0.7, 1.0]], [[0, 0, 0]], m)
    b2 = champ_dipoles([[0.8, 1.4, 2.0]], [[0, 0, 0]], m)
    assert np.allclose(b1, 8 * b2)


def test_superposition():
    pts = np.random.default_rng(1).uniform(-2, 2, size=(50, 3)) + [0, 0, 3]
    pos = [[0, 0, -0.1], [1, 0.5, -0.2]]
    mom = [[0.1, 0.2, -0.4], [-0.3, 0.0, 0.2]]
    ensemble = champ_dipoles(pts, pos, mom)
    separes = champ_dipoles(pts, pos[:1], mom[:1]) + champ_dipoles(pts, pos[1:], mom[1:])
    assert np.allclose(ensemble, separes)


def test_point_sur_un_dipole_leve_une_erreur():
    with pytest.raises(ValueError):
        champ_dipoles([[0, 0, 0]], [[0, 0, 0]], [[0, 0, 1]])


def test_anomalie_scalaire_proche_de_la_projection():
    B0 = b0_vecteur()
    pts = np.column_stack([np.zeros(41), np.linspace(-2, 2, 41), np.ones(41)])
    dB = champ_dipoles(pts, [[0, 0, -0.1]], [0.48 * B0 / np.linalg.norm(B0)])
    _, _, anomalie = champ_total(dB, B0)
    projection = dB @ (B0 / np.linalg.norm(B0))
    assert np.max(np.abs(anomalie - projection)) * T_EN_NT < 0.1   # écart < 0,1 nT


def test_moment_sphere_ordre_de_grandeur():
    B0 = b0_vecteur()
    assert np.isclose(np.linalg.norm(moment_sphere(0.1, B0)), 0.47, atol=0.01)


def test_directions_unitaires_et_sans_biais():
    d = directions_aleatoires(np.random.default_rng(0), 20000)
    assert np.allclose(np.linalg.norm(d, axis=1), 1)
    assert np.all(np.abs(d.mean(axis=0)) < 0.02)


def test_terrain_reproductible_et_coherent():
    B0 = b0_vecteur()
    t1 = generer_terrain(B0, n_mines=8, n_debris=5, espacement_min=1.0, seed=3)
    t2 = generer_terrain(B0, n_mines=8, n_debris=5, espacement_min=1.0, seed=3)
    assert t1.equals(t2)                                    # même graine → même terrain
    assert len(t1) == 13 and t1["mine"].sum() == 8
    assert (t1["z"] <= 0).all()
    xy = t1[["x", "y"]].to_numpy()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 99
    assert d.min() >= 0.2                                   # espacement des débris respecté
    xy_m = t1.loc[t1["mine"], ["x", "y"]].to_numpy()
    d_m = np.linalg.norm(xy_m[:, None] - xy_m[None], axis=2) + np.eye(len(xy_m)) * 99
    assert d_m.min() >= 1.0                                 # espacement entre mines respecté
    pos, mom = tableaux(t1)
    assert pos.shape == mom.shape == (13, 3)


def test_sans_remanent_moment_aligne_sur_B0():
    B0 = b0_vecteur()
    t = generer_terrain(B0, n_mines=5, facteur_Q=0.0, seed=1)
    _, mom = tableaux(t)
    cos = (mom @ B0) / (np.linalg.norm(mom, axis=1) * np.linalg.norm(B0))
    assert np.allclose(cos, 1)



def test_familles_de_debris():
    B0 = b0_vecteur()
    t = generer_terrain(B0, zone=(0, 20, 0, 20), n_mines=4, n_debris=400, seed=1)
    debris = t[~t["mine"]]
    assert len(debris) == 400 and set(debris["type"]) <= {"eclat", "debris_moyen", "gros_debris"}
    parts = debris["type"].value_counts(normalize=True)
    assert abs(parts["eclat"] - 0.70) < 0.06 and abs(parts["gros_debris"] - 0.05) < 0.04
    for famille, (mmin, mmax) in [("eclat", (1e-4, 1e-2)), ("debris_moyen", (1e-2, 0.1)),
                                  ("gros_debris", (0.1, 1.0))]:
        m = debris.loc[debris["type"] == famille, "moment_induit"]
        assert m.min() >= mmin and m.max() <= mmax
    # Les éclats ont un rémanent plus fort que les mines (Q plus grand en moyenne)
    assert debris.loc[debris["type"] == "eclat", "Q"].mean() > t.loc[t["mine"], "Q"].mean()


def test_proportions_personnalisees():
    B0 = b0_vecteur()
    t = generer_terrain(B0, n_mines=0, n_debris=50, seed=2, proportions_debris={"gros_debris": 1.0})
    assert (t["type"] == "gros_debris").all()


def test_debris_regroupes_autour_des_impacts():
    B0 = b0_vecteur()
    reglages = dict(zone=(0, 20, 0, 20), n_mines=0, n_debris=150, seed=5)
    uniforme = generer_terrain(B0, **reglages)
    groupe = generer_terrain(B0, **reglages, regroupement_debris=True, n_impacts=3, rayon_impact=1.0)
    # Regroupés : chaque débris a ses voisins beaucoup plus près qu'en répartition uniforme
    def distance_au_5e_voisin(t):
        xy = t[["x", "y"]].to_numpy()
        d = np.sort(np.linalg.norm(xy[:, None] - xy[None], axis=2), axis=1)
        return d[:, 5].mean()
    assert distance_au_5e_voisin(groupe) < 0.5 * distance_au_5e_voisin(uniforme)


def test_profondeur_jusqu_au_dessus_et_centre_magnetique():
    B0 = b0_vecteur()
    t = generer_terrain(B0, zone=(0, 20, 0, 20), n_mines=30, n_debris=60, seed=4)
    # Le dipôle est au centre magnétique : profondeur (dessus) + centre × hauteur
    for _, o in t.iterrows():
        attendu = o.profondeur + {"M15": 0.5 * 0.150, "M19": 0.25 * 0.094, "M16": 0.5 * 0.199,
                                  "eclat": 0.0, "debris_moyen": 0.025, "gros_debris": 0.075}[o.type]
        assert np.isclose(o.profondeur_centre, attendu) and np.isclose(o.z, -attendu)
    # Une M15 dont le dessus est à 10 cm a son dipôle à 17,5 cm
    m15 = t[t["type"] == "M15"].iloc[0]
    assert np.isclose(m15.profondeur_centre - m15.profondeur, 0.075)


def test_m19_metal_minimal():
    # La vraie M19 (métal minimal) a un moment 100 à 1000 fois plus petit que l'objet de Lee & Lee
    B0 = b0_vecteur()
    t = generer_terrain(B0, zone=(0, 30, 0, 30), n_mines=60, types_mines=("M19",), seed=3)
    assert t["moment_induit"].between(0.0005, 0.005).all()
    t_test = generer_terrain(B0, n_mines=3, types_mines=("M19_test",), seed=3)
    assert np.allclose(t_test["moment_induit"], 0.48)