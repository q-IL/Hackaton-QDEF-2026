import numpy as np

from hybridation.evaluation import (
    evaluer_methode,
    evaluer_preservation_pics,
    executer_demo_complete,
    generer_figures_demo,
    tableau_comparatif,
)
from hybridation.kalman_hybride import filtrer_kalman_hybride, lisseur_rts
from hybridation.test_calibration_3d import B0_ENU


def test_evaluer_methode_et_tableau_comparatif():
    vrai = np.array([47000.0, 47001.0, 47050.0, 47060.0])
    est = np.array([47000.0, 47001.2, 47028.6, np.nan])
    sat = np.array([False, False, True, True])

    m = evaluer_methode("OPM test", est, vrai, masque_saturation=sat)
    assert np.isclose(m.taux_couverture, 0.75)
    assert m.rmse_hors_saturation_nT < 0.2
    assert np.isclose(m.rmse_saturation_nT, 21.4)
    assert np.isclose(m.erreur_max_nT, 21.4)

    df = tableau_comparatif([m])
    assert list(df["Methode"]) == ["OPM test"]
    assert np.isclose(df["Couverture (%)"].iloc[0], 75.0)


def test_evaluer_preservation_pics():
    fond = 47000.0
    t = np.linspace(0.0, 4.0, 401)
    anom = 80.0 * np.exp(-0.5 * ((t - 2.0) / 0.15) ** 2)
    vrai = fond + anom
    est = fond + 0.99 * anom

    stats = evaluer_preservation_pics(est, vrai, fond_nT=fond, seuil_pic_nT=10.0)
    assert np.isclose(stats["amplitude_vraie_max_nT"], 80.0)
    assert np.isclose(stats["amplitude_est_max_nT"], 79.2)
    assert np.isclose(stats["erreur_pic_nT"], -0.8)
    assert np.isclose(stats["erreur_relative_pct"], 1.0)
    assert stats["rmse_zone_pics_nT"] < 1.0


def test_generer_figures_demo_cree_les_3_png(tmp_path):
    rng = np.random.default_rng(10)
    t_s = np.arange(0.0, 4.0, 0.002)
    n = t_s.size

    u0 = B0_ENU / np.linalg.norm(B0_ENU)
    fond = float(np.linalg.norm(B0_ENU))
    anom = 55.0 * np.exp(-0.5 * ((t_s - 2.0) / 0.18) ** 2)
    B_vrai = B0_ENU[None, :] + anom[:, None] * u0[None, :]
    vrai = np.linalg.norm(B_vrai, axis=1)

    biais = np.array([3.0, -2.0, 4.0])
    B_fg = B_vrai + biais + rng.normal(0.0, 0.1, size=(n, 3))
    fg_brut = np.linalg.norm(B_fg, axis=1)

    sat = anom > 28.6
    opm = np.where(sat, fond + 28.6, vrai + rng.normal(0.0, 0.005, size=n))

    res_ekf = filtrer_kalman_hybride(t_s, B_fg, opm, atomique_sature=sat)
    res_rts = lisseur_rts(res_ekf)

    chemins = generer_figures_demo(
        t_s,
        vrai,
        fg_brut,
        opm,
        res_ekf,
        res_rts,
        atomique_sature=sat,
        fond_nT=fond,
        biais_vrai=np.broadcast_to(biais, (n, 3)),
        dossier_sortie=tmp_path,
    )

    assert len(chemins) == 3
    for p in chemins:
        assert p.exists()
        assert p.stat().st_size > 10_000


def test_demo_complete_avec_bruit_drone_et_tolles_lawson(tmp_path):
    df, preservation, chemins = executer_demo_complete(
        dossier_sortie=tmp_path, distance_drone_m=2.2
    )

    assert len(chemins) == 6
    noms = {p.name for p in chemins}
    assert "05_cartes_comparatives_champ.png" in noms
    assert "06_courbe_champ_reel_vs_traite.png" in noms
    for p in chemins:
        assert p.exists()
        assert p.stat().st_size > 10_000
    assert (tmp_path / "metriques_comparaison.csv").exists()

    par_nom = df.set_index("Methode")["RMSE globale (nT)"]
    rmse_sans_tl = float(par_nom["Hybride EKF+RTS (sans TL)"])
    rmse_avec_tl = float(par_nom["Hybride complet + TL (B1-B5)"])

    assert rmse_sans_tl > 4.0
    assert rmse_avec_tl < 0.6
    assert rmse_avec_tl < 0.1 * rmse_sans_tl
    assert preservation["erreur_relative_pct"] < 1.0
