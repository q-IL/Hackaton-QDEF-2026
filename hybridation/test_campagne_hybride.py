import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
CAPTEUR_DIR = RACINE / "Capteur quantique"
SACHA_DIR = CAPTEUR_DIR / "modele-sacha"
for p in (str(RACINE), str(CAPTEUR_DIR), str(SACHA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import campagne_capteur_2 as cc2
from cartes import carte_striee, grille
from fluxgate import init_fluxgate, mesurer_fluxgate, mesurer_fluxgate_serie
import hybridation.campagne_capteur_hybride as cch


def test_parite_interface_et_qualite_hybride():
    defauts_fg = dict(
        delta_T=5.5,
        derive_T_K_par_s=0.015,
        offset_statique=(120e-9, -85e-9, 210e-9),
        echelle_statique=(0.015, -0.012, 0.018),
        ortho_statique_deg=(0.45, -0.35, 0.30),
    )
    cal = cch.calibrer_capteur_hybride(
        fluxgate={**defauts_fg, "delta_T": 1.5, "derive_T_K_par_s": 0.0}
    )

    champ_test = dict(
        zone=[0.0, 4.0, 0.0, 4.0],
        debord=0.5,
        espacement=1.0,
        h=0.55,
        n_m16=1,
        n_grosses=2,
        n_debris=5,
        sigma_sol_nT=1.0,
        seed=7,
        seed_attitude=11,
    )

    r_hyb = cch.simuler(
        champ=champ_test,
        fluxgate=defauts_fg,
        hybride={"avec_nv": False},
        calibration=cal,
    )
    r_cc2 = cc2.simuler(champ=champ_test, fluxgate=defauts_fg)

    for cle in ("mesures", "lignes", "objets", "carte", "graines", "parametres"):
        assert cle in r_hyb
    assert "calibration" in r_hyb

    mes_h = r_hyb["mesures"]
    for col in r_cc2["mesures"].columns:
        assert col in mes_h.columns

    for col_h in (
        "Bx_hybride_corps_nT",
        "By_hybride_corps_nT",
        "Bz_hybride_corps_nT",
        "Bx_hybride_nT",
        "By_hybride_nT",
        "Bz_hybride_nT",
        "module_hybride_ekf_nT",
        "module_hybride_nT",
        "anomalie_hybride_nT",
        "opm_utilise_hybride",
    ):
        assert col_h in mes_h.columns

    assert np.isfinite(mes_h["module_hybride_nT"]).all()

    vrai = mes_h["module_vrai_nT"].to_numpy()
    rmse_hyb = float(np.sqrt(np.mean((mes_h["module_hybride_nT"].to_numpy() - vrai) ** 2)))
    rmse_fg = float(np.sqrt(np.mean((mes_h["module_fluxgate_nT"].to_numpy() - vrai) ** 2)))
    opm = mes_h["module_atomique_nT"].to_numpy()
    val_opm = np.isfinite(opm)
    rmse_opm = float(np.sqrt(np.mean((opm[val_opm] - vrai[val_opm]) ** 2)))

    assert rmse_fg > 200.0
    assert rmse_opm > 10.0
    assert rmse_hyb < 0.6


def test_compatible_carte_striee_sacha():
    r = cch.simuler(
        champ=dict(zone=[0.0, 2.0, 0.0, 2.0], espacement=0.5, n_m16=1, n_grosses=1, seed=3),
        hybride=dict(avec_nv=True, avec_bruit_drone=True),
    )
    mes = r["mesures"].copy()
    mes["module_atomique_nT"] = mes["module_hybride_nT"]

    fond = r["parametres"]["reference_vect_nt"]
    refs = [float(np.linalg.norm(fond)), float(fond[2])]
    img = carte_striee(mes, refs, grille([0.0, 2.0, 0.0, 2.0], 0.1))

    assert img.shape[0] == 3
    assert np.isfinite(img).all()


def test_option_sans_nv_fonctionne():
    r = cch.simuler(
        champ=dict(zone=[0.0, 2.0, 0.0, 2.0], espacement=1.0, n_m16=1, n_grosses=0),
        hybride=dict(avec_nv=False),
    )
    mes = r["mesures"]
    assert np.isnan(mes["Bz_nv_nT"]).all()
    assert np.isfinite(mes["module_hybride_nT"]).all()


def test_campagne_cache_calibration_et_export(tmp_path):
    res = cch.campagne(
        2,
        graine_campagne=2026,
        fraction_vides=0.5,
        dossier=tmp_path,
        champ=dict(zone=[0.0, 2.0, 0.0, 2.0], espacement=1.0),
        hybride=dict(avec_nv=False),
    )
    assert len(res) == 2
    assert res[0]["calibration"] is res[1]["calibration"]

    assert (tmp_path / "index.csv").exists()
    for i in range(2):
        d = tmp_path / f"{i:04d}"
        for f in ("parametres.json", "mesures.csv", "objets.csv", "carte.npz", "champ_entree.csv"):
            assert (d / f).exists()


def test_fluxgate_serie_coherent_avec_unitaire():
    dt = 0.001
    n = 250
    rng = np.random.default_rng(77)
    B_t = rng.normal(0.0, 2e-5, size=(n, 3))
    deltas_T = np.linspace(1.0, 3.0, n)

    kw = dict(
        alpha_scale=8.2e-6,
        beta_offset=(0.3e-9, -0.25e-9, 0.35e-9),
        alpha_ortho_deg=0.0005,
        b_white=0.0,
        b_pink=0.0,
        k_rw=0.0,
        full_scale=100e-6,
        offset_statique=(120e-9, -85e-9, 210e-9),
        echelle_statique=(0.015, -0.012, 0.018),
        ortho_statique_deg=(0.45, -0.35, 0.30),
    )

    etat_u = init_fluxgate(b_pink=0.0, seed=1)
    out_u = np.array([mesurer_fluxgate(dt, *B_t[k], deltas_T[k], etat_u, **kw) for k in range(n)])

    etat_s = init_fluxgate(b_pink=0.0, seed=1)
    out_s = mesurer_fluxgate_serie(dt, B_t, deltas_T, etat_s, **kw)

    assert np.allclose(out_s, out_u, atol=1e-15)
