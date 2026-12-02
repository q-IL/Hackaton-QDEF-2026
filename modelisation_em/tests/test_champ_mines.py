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
    assert d.min() >= 1.0                                   # espacement respecté
    pos, mom = tableaux(t1)
    assert pos.shape == mom.shape == (13, 3)


def test_sans_remanent_moment_aligne_sur_B0():
    B0 = b0_vecteur()
    t = generer_terrain(B0, n_mines=5, facteur_Q=0.0, seed=1)
    _, mom = tableaux(t)
    cos = (mom @ B0) / (np.linalg.norm(mom, axis=1) * np.linalg.norm(B0))
    assert np.allclose(cos, 1)