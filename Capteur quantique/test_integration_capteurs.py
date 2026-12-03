import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
CAPTEUR_DIR = Path(__file__).resolve().parent
if str(CAPTEUR_DIR) not in sys.path:
    sys.path.insert(0, str(CAPTEUR_DIR))
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import campagne_capteur_2 as cc2
from fluxgate import avancer_etat_fluxgate, init_fluxgate, mesurer_fluxgate
from hybridation.calibration_3d import calibrer_fluxgate_3d


def test_retrocompatibilite_fluxgate_et_avancement_etat():
    etat_a = init_fluxgate(b_pink=3.5e-12, seed=42)
    etat_b = init_fluxgate(b_pink=3.5e-12, seed=42)

    dt = 0.001
    b_t = (500e-9, 22000e-9, -41500e-9)
    m_a = mesurer_fluxgate(dt, *b_t, delta_T=0.25, etat=etat_a)
    m_b = mesurer_fluxgate(
        dt,
        *b_t,
        delta_T=0.25,
        etat=etat_b,
        offset_statique=(0.0, 0.0, 0.0),
        echelle_statique=(0.0, 0.0, 0.0),
        ortho_statique_deg=(0.0, 0.0, 0.0),
    )
    assert m_a == m_b

    # L'avancement sans mesure fait évoluer la dérive et les pôles de bruit rose
    d_avant = (etat_a["dx"], etat_a["dy"], etat_a["dz"])
    avancer_etat_fluxgate(etat_a, dt=5.0, b_pink=3.5e-12, k_rw=0.08e-12)
    d_apres = (etat_a["dx"], etat_a["dy"], etat_a["dz"])
    assert d_apres != d_avant


def test_simulation_complete_attitude_demi_tours_et_continuites():
    res = cc2.simuler(
        champ=dict(
            zone=[0.0, 2.0, 0.0, 2.0],
            espacement=1.0,
            n_m16=0,
            n_grosses=1,
            sigma_sol_nT=0.5,
            sigma_roulis_deg=2.0,
            sigma_tangage_deg=2.0,
            sigma_lacet_deg=2.0,
            sigma_err_roulis_tangage_deg=0.1,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=11,
            seed_attitude=7,
        ),
        fluxgate=dict(
            delta_T=1.0,
            derive_T_K_par_s=0.5,
            repere="corps",
            continuer_etat=True,
        ),
    )
    mes = res["mesures"]

    # Présence effective de segments de demi-tour
    assert mes["demi_tour"].any()
    assert (~mes["demi_tour"]).any()

    # Cohérence exacte norme repère corps vrai == module_vrai_nT
    b_corps_vrai = mes[["Bx_corps_vrai_nT", "By_corps_vrai_nT", "Bz_corps_vrai_nT"]].to_numpy()
    assert np.allclose(np.linalg.norm(b_corps_vrai, axis=1), mes["module_vrai_nT"].to_numpy(), atol=1e-6)

    # Inversion physique de Bx_fluxgate_nT entre aller Nord (ligne 0) et retour Sud (ligne 1)
    l0 = mes[mes["ligne"] == 0]
    l1 = mes[mes["ligne"] == 1]
    assert l0["Bx_fluxgate_nT"].mean() > 15000.0
    assert l1["Bx_fluxgate_nT"].mean() < -15000.0

    # Évolution linéaire de delta_T_K avec derive_T_K_par_s
    t0 = mes["t_s"].iloc[0]
    assert np.allclose(mes["delta_T_K"].to_numpy(), 1.0 + 0.5 * (mes["t_s"].to_numpy() - t0), atol=1e-12)

    # Continuité d'état : si continuer_etat=False, la ligne 1 redémarre sa dérive différemment
    res_reset = cc2.simuler(
        champ=dict(
            zone=[0.0, 2.0, 0.0, 2.0],
            espacement=1.0,
            n_m16=0,
            n_grosses=1,
            sigma_sol_nT=0.5,
            sigma_roulis_deg=2.0,
            sigma_tangage_deg=2.0,
            sigma_lacet_deg=2.0,
            sigma_err_roulis_tangage_deg=0.1,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=11,
            seed_attitude=7,
        ),
        fluxgate=dict(
            delta_T=1.0,
            derive_T_K_par_s=0.5,
            repere="corps",
            continuer_etat=False,
        ),
    )
    mes_reset = res_reset["mesures"]
    diff_l1 = np.abs(
        mes_reset.loc[mes_reset["ligne"] == 1, "Bx_fluxgate_nT"].to_numpy()
        - l1["Bx_fluxgate_nT"].to_numpy()
    )
    assert diff_l1.max() > 1e-3


def test_detection_saturation_opm_sur_grosse_mine():
    # On place un vol proche (h=0.5 m) avec grosse mine (M15/M19) pour provoquer > 28.6 nT
    res = cc2.simuler(
        champ=dict(
            zone=[0.0, 4.0, 0.0, 4.0],
            espacement=0.5,
            h=0.5,
            n_m16=0,
            n_grosses=3,
            sigma_sol_nT=0.0,
            seed=3,
        ),
    )
    mes = res["mesures"]
    fond = np.linalg.norm(res["parametres"]["reference_vect_nt"])
    anomalie_abs = np.abs(mes["module_vrai_nT"] - fond)
    assert anomalie_abs.max() > 30.0
    assert mes["atomique_sature_brut"].any()
    assert mes["atomique_sature"].any()


def test_compatibilite_calibration_3d_bout_en_bout():
    offset_nt = np.array([120.0, -85.0, 210.0])
    beta_nt_k = np.array([0.3, -0.25, 0.35])
    delta_T = 2.0

    res = cc2.simuler(
        champ=dict(
            zone=[0.0, 3.0, 0.0, 3.0],
            espacement=1.0,
            n_m16=0,
            n_grosses=0,
            n_debris=0,
            sigma_sol_nT=0.0,
            sigma_roulis_deg=25.0,
            sigma_tangage_deg=25.0,
            sigma_lacet_deg=30.0,
            tau_attitude_s=0.2,
            mesure_demi_tours=True,
            duree_demi_tour=1.0,
            seed=5,
            seed_attitude=99,
        ),
        fluxgate=dict(
            delta_T=delta_T,
            derive_T_K_par_s=0.0,
            offset_statique=tuple(offset_nt * 1e-9),
            echelle_statique=(0.015, -0.012, 0.018),
            ortho_statique_deg=(0.45, -0.35, 0.30),
            beta_offset=tuple(beta_nt_k * 1e-9),
            repere="corps",
            continuer_etat=True,
        ),
    )
    mes = res["mesures"]
    B_fg = mes[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy()
    B_opm = mes["module_atomique_nT"].to_numpy()

    cal = calibrer_fluxgate_3d(B_fg, B_opm)
    assert cal.succes is True
    assert cal.observable is True
    assert cal.rmse_avant_nT > 200.0
    assert cal.rmse_apres_nT < 0.25

    biais_attendu = offset_nt + beta_nt_k * delta_T
    assert np.linalg.norm(cal.b0 - biais_attendu) < 2.0


def test_campagne_export_json_callable_et_champ_entree_corps(tmp_path):
    res = cc2.campagne(
        1,
        graine_campagne=2026,
        fraction_vides=0.0,
        dossier=tmp_path,
        champ=dict(
            zone=[0.0, 1.0, 0.0, 1.0],
            espacement=0.5,
            sigma_sol_nT=0.5,
            sigma_roulis_deg=1.0,
            sigma_tangage_deg=1.0,
            sigma_lacet_deg=1.0,
            mesure_demi_tours=True,
            duree_demi_tour=0.5,
        ),
        fluxgate=dict(delta_T=lambda t: 1.0 + 0.1 * t),
    )
    assert len(res) == 1
    dossier_tirage = tmp_path / "0000"
    assert (dossier_tirage / "parametres.json").exists()
    champ_entree = (dossier_tirage / "champ_entree.csv").read_text(encoding="utf-8").splitlines()[0]
    for col in ("Bx_corps_nT", "By_corps_nT", "Bz_corps_nT", "roulis_deg", "tangage_deg", "lacet_deg", "demi_tour"):
        assert col in champ_entree.split(",")
