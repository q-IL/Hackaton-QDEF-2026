"""Tests de l'attitude du drone (roulis, tangage, lacet) ajoutée dans scenario.py."""
import numpy as np

from scenario import generer_scenario, changer_niveau_sol, enu_vers_corps, corps_vers_enu

REGLAGES = dict(zone=[0, 4, 0, 4], n_mines=2, types_mines=["M15", "M16"], h=0.5,
                espacement=1.0, seed=3)
ATTITUDE = dict(sigma_roulis_deg=1.0, sigma_tangage_deg=1.0, sigma_lacet_deg=1.0)


def norme(serie, colonnes):
    return np.linalg.norm(serie[colonnes].to_numpy(), axis=1)


def test_sans_attitude_rien_ne_change():
    serie, _, _ = generer_scenario(**REGLAGES)
    for c in "xyz":
        assert np.allclose(serie[f"B{c}"], serie[f"B{c}_vrai"], atol=1e-6)
    # Drone à plat : repère du drone = (avant, gauche, haut). Cap nord : avant = Nord, gauche = Ouest
    nord = serie[serie["cap"] == 0]
    assert np.allclose(nord["Bx_corps"], nord["By_vrai"], atol=1e-6)
    assert np.allclose(nord["By_corps"], -nord["Bx_vrai"], atol=1e-6)
    assert np.allclose(nord["Bz_corps"], nord["Bz_vrai"], atol=1e-6)


def test_module_identique_pour_tous_les_capteurs():
    serie, _, _ = generer_scenario(**REGLAGES, **ATTITUDE, sigma_err_roulis_tangage_deg=0.1)
    for cols in (["Bx", "By", "Bz"], ["Bx_corps", "By_corps", "Bz_corps"], ["Bx_vrai", "By_vrai", "Bz_vrai"]):
        assert np.allclose(norme(serie, cols), serie["B_total"], atol=1e-6)


def test_centrale_parfaite_redresse_exactement():
    """Le drone bouge, mais la centrale est parfaite : Bx, By, Bz redressés = vérité."""
    serie, _, _ = generer_scenario(**REGLAGES, **ATTITUDE)
    for c in "xyz":
        assert np.allclose(serie[f"B{c}"], serie[f"B{c}_vrai"], atol=1e-6)
    assert (np.abs(serie["Bz_corps"] - serie["Bz_vrai"]) > 1).any()     # le repère du drone bouge


def test_autres_tirages_inchanges_et_erreur_attendue():
    ref, _, _ = generer_scenario(**REGLAGES)
    serie, _, _ = generer_scenario(**REGLAGES, **ATTITUDE, sigma_err_roulis_tangage_deg=0.1)
    assert np.array_equal(serie["B_total"], ref["B_total"])
    assert np.array_equal(serie["Bz_vrai"], ref["Bz_vrai"])
    # 0,1° d'erreur de tangage, cap nord : ≈ 22 058 nT × 0,1° ≈ 38 nT d'écart-type sur Bz
    err = (serie["Bz"] - serie["Bz_vrai"]).std()
    assert 10 < err < 80


def test_aller_retour_repere():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(50, 3)) * 1e4
    angles = [rng.uniform(0, 360, 50), rng.normal(0, 5, 50), rng.normal(0, 5, 50)]
    assert np.allclose(corps_vers_enu(enu_vers_corps(B, *angles), *angles), B, atol=1e-6)


def test_tangage_nez_haut():
    """Cap nord, nez relevé de 1° : l'axe avant pointe un peu vers le haut,
    donc la composante avant voit un peu de Bz (négatif en France)."""
    B = np.array([[0.0, 0.0, -1000.0]])
    c = enu_vers_corps(B, np.array([0.0]), np.array([1.0]), np.array([0.0]))
    assert c[0, 0] < 0 and abs(c[0, 0] + 1000 * np.sin(np.radians(1))) < 1e-9


def test_changer_niveau_sol_garde_l_attitude():
    serie, _, p = generer_scenario(**REGLAGES, **ATTITUDE, sigma_sol_nT=2.0,
                                   sigma_err_roulis_tangage_deg=0.1)
    s2, _ = changer_niveau_sol(serie, p, 4.0)
    for cols in (["Bx", "By", "Bz"], ["Bx_corps", "By_corps", "Bz_corps"]):
        assert np.allclose(norme(s2, cols), s2["B_total"], atol=1e-6)
    assert np.allclose(s2["dB_total"] - serie["dB_total"], s2["sol_nT"] - serie["sol_nT"], atol=1e-3)