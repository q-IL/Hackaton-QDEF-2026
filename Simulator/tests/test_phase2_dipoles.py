"""Phase 2 verification suite: Dipole physics, scenarios, USGS extractor, Pawnee catalog."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.extract_usgs import process_usgs_survey
from src.data_pipeline.loader import (
    PROCESSED_DATA_DIR,
    load_catalog,
    load_field,
    load_flight,
    load_ground_truth,
    save_field,
)
from src.env.constants import AXIS_E, AXIS_N, AXIS_U, FIELD_NPZ_REQUIRED_KEYS
from src.env.dipoles import (
    SCENARIO_PRESETS,
    TARGET_CATALOG,
    DipoleCollection,
    DipoleTarget,
    generate_scenario,
)
from src.env.earth import UniformEarthField
from src.env.world import MagneticEnvironment


class TestDipolePhysics(unittest.TestCase):
    """Verify exact analytical point-dipole equations in ENU coordinates."""

    def test_vertical_dipole_exact_values(self) -> None:
        """Brief verification test: m = [0, 0, 1] A*m^2 at (50, 50, 0) -> +200 nT @ z=1, +25 nT @ z=2."""
        dipoles = DipoleCollection.from_arrays(
            positions_enu=np.array([[50.0, 50.0, 0.0]]),
            moments_am2=np.array([[0.0, 0.0, 1.0]]),
        )
        pts = np.array(
            [
                [50.0, 50.0, 1.0],  # on-axis r = 1 m -> B_U = +200 nT
                [50.0, 50.0, 2.0],  # on-axis r = 2 m -> B_U = +25 nT
                [51.0, 50.0, 0.0],  # equatorial r = 1 m -> B_U = -100 nT
                [51.0, 50.0, 1.0],  # 45 deg -> 100 / (4*sqrt(2)) * [3, 0, 1]
            ],
            dtype=np.float64,
        )
        b_field = dipoles.field_at(pts)

        np.testing.assert_allclose(b_field[0], [0.0, 0.0, 200.0], atol=1e-12)
        np.testing.assert_allclose(b_field[1], [0.0, 0.0, 25.0], atol=1e-12)
        np.testing.assert_allclose(b_field[2], [0.0, 0.0, -100.0], atol=1e-12)

        scale = 100.0 / (4.0 * math.sqrt(2.0))
        np.testing.assert_allclose(b_field[3], [3.0 * scale, 0.0, scale], atol=1e-12)

    def test_singularity_clamp_and_zero_nans(self) -> None:
        dipoles = DipoleCollection.from_arrays(
            positions_enu=np.array([[10.0, 20.0, -0.05]]),
            moments_am2=np.array([[0.2, -0.3, 0.5]]),
        )
        # Query directly at dipole center (r = 0) and sub-millimeter offset
        pts = np.array([[10.0, 20.0, -0.05], [10.0, 20.0, -0.05 + 1e-6]])
        b_field = dipoles.field_at(pts)
        self.assertTrue(np.all(np.isfinite(b_field)))
        self.assertFalse(np.any(np.isnan(b_field)))

    def test_induced_plus_remanent_and_superposition_in_world(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        m_ind = 0.8 * earth.b0_hat
        m_rem = np.array([0.1, -0.2, 0.3], dtype=np.float64)

        tgt = DipoleTarget(
            target_id="M001",
            category="at_mine_tm62m",
            is_mine=True,
            pos_enu=np.array([50.0, 50.0, -0.1]),
            m_induced=m_ind,
            m_remanent=m_rem,
        )
        coll = DipoleCollection([tgt])
        env = MagneticEnvironment(sources=[earth, coll])

        q = np.array([[50.0, 50.0, 1.0], [50.5, 49.2, 1.0]])
        b_total = env.field_at(q)
        b_expected = earth.field_at(q) + coll.field_at(q)
        np.testing.assert_allclose(b_total, b_expected, atol=1e-12)
        np.testing.assert_allclose(
            env.total_intensity_at(q), np.linalg.norm(b_expected, axis=1), atol=1e-12
        )


class TestScenarioGeneratorAndGroundTruth(unittest.TestCase):
    """Verify reproducible easy/medium/hard scenarios and CSV export/import."""

    def test_reproducibility_and_physics_constraints(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        s1 = generate_scenario(
            "medium",
            b0_vec=earth.B0_vec,
            rng=np.random.default_rng(12345),
        )
        s2 = generate_scenario(
            "medium",
            b0_vec=earth.B0_vec,
            rng=np.random.default_rng(12345),
        )
        np.testing.assert_array_equal(s1.positions_enu, s2.positions_enu)
        np.testing.assert_array_equal(s1.moments_am2, s2.moments_am2)

        # Verify mine induced moments are strictly parallel to b0_hat
        for mine in s1.mines:
            self.assertLessEqual(mine.pos_enu[AXIS_U], 0.0)
            cross_norm = float(np.linalg.norm(np.cross(mine.m_induced, earth.b0_hat)))
            self.assertLess(cross_norm, 1e-12)

        # Verify clutter depth in [-0.1, 0] and pure remanent moments in [1e-3, 3e-2]
        self.assertEqual(len(s1.clutter), int(round(0.15 * 100.0 * 100.0)))
        for item in s1.clutter:
            self.assertGreaterEqual(item.pos_enu[AXIS_U], -0.10 - 1e-12)
            self.assertLessEqual(item.pos_enu[AXIS_U], 0.0)
            np.testing.assert_array_equal(item.m_induced, [0.0, 0.0, 0.0])
            self.assertGreaterEqual(item.m_mag, 1.0e-3 - 1e-12)
            self.assertLessEqual(item.m_mag, 3.0e-2 + 1e-12)

        # Verify minimum mine separation
        mine_xy = np.vstack([m.pos_enu[:2] for m in s1.mines])
        diff = mine_xy[:, None, :] - mine_xy[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dists, np.inf)
        self.assertGreaterEqual(
            float(np.min(dists)), SCENARIO_PRESETS["medium"].min_mine_spacing_m - 1e-9
        )

    def test_committed_ground_truth_csvs_and_roundtrip(self) -> None:
        for diff in ("easy", "medium", "hard"):
            coll = load_ground_truth(diff)
            expected_mines = sum(SCENARIO_PRESETS[diff].mine_counts.values())
            expected_clutter = int(
                round(SCENARIO_PRESETS[diff].clutter_density_per_m2 * 100.0 * 100.0)
            )
            self.assertEqual(len(coll.mines), expected_mines)
            self.assertEqual(len(coll.clutter), expected_clutter)

        # CSV round-trip preserves field evaluation
        easy = load_ground_truth("easy")
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = easy.to_csv(Path(tmpdir) / "rt.csv")
            reloaded = DipoleCollection.from_csv(csv_path)
            pts = np.array([[20.0, 30.0, 1.0], [60.0, 75.0, 0.5]])
            np.testing.assert_allclose(easy.field_at(pts), reloaded.field_at(pts), rtol=1e-6, atol=1e-9)


class TestUSGSAndPawneePipelines(unittest.TestCase):
    """Verify USGS background extractor pipeline and Pawnee Site 2 calibration artifacts."""

    def test_usgs_extractor_filters_altitude_diurnal_and_sigma_1m(self) -> None:
        rng = np.random.default_rng(99)
        # Create synthetic 120 x 120 m survey grid with base station diurnal drift & altitude outlier
        xs = np.linspace(0.0, 120.0, 41)
        ys = np.linspace(0.0, 120.0, 41)
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        e_pts = X.ravel()
        n_pts = Y.ravel()
        n_samples = len(e_pts)
        t_pts = np.linspace(0.0, 600.0, n_samples)

        # Smooth geological background (wavelength ~ 30 m, +/- 25 nT)
        true_bg = 25.0 * np.sin(2.0 * np.pi * e_pts / 60.0) * np.cos(2.0 * np.pi * n_pts / 60.0)
        # Diurnal drift (+12 nT over 10 min)
        diurnal = 12.0 * np.sin(2.0 * np.pi * t_pts / 1200.0)
        # High-frequency carrier noise
        hf_noise = rng.normal(0.0, 1.2, size=n_samples)
        alt = rng.normal(5.0, 0.25, size=n_samples)
        tmi = 50_200.0 + true_bg + diurnal + hf_noise

        # Inject 25 gross altitude outliers (takeoff/landing) with huge bogus magnetic spike
        outlier_idx = np.arange(0, 25)
        alt[outlier_idx] = 15.0  # > median + 2 m -> must be filtered out
        tmi[outlier_idx] += 5_000.0

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            survey_csv = tmp / "usgs_survey.csv"
            base_csv = tmp / "usgs_base.csv"

            with survey_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time_s", "easting", "northing", "altitude", "tmi"])
                for i in range(n_samples):
                    w.writerow([t_pts[i], e_pts[i], n_pts[i], alt[i], tmi[i]])

            with base_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time_s", "base_nt"])
                for i in range(0, n_samples, 5):
                    w.writerow([t_pts[i], 50_200.0 + diurnal[i]])

            field_data = process_usgs_survey(
                survey_csv=survey_csv,
                base_station_csv=base_csv,
                grid_step_m=1.0,
                alt_tolerance_m=2.0,
                gaussian_sigma_m=1.0,
                preset="pawnee_ok",
            )
            out_npz = save_field(tmp / "field_v1_usgs.npz", field_data)
            reloaded = load_field(out_npz)

            with np.load(out_npz, allow_pickle=False) as arc:
                for key in FIELD_NPZ_REQUIRED_KEYS:
                    self.assertIn(key, arc.files)

            self.assertEqual(reloaded.X.shape, (101, 101))
            self.assertEqual(reloaded.B_bg_anomaly.shape, (101, 101, 3))
            # Bogus +5000 nT outlier must be completely rejected by altitude filter
            self.assertLess(float(np.max(np.abs(reloaded.B_bg_anomaly))), 40.0)
            # Smooth geological signal preserved (~12.5 nT RMS) and high-freq residual separated
            bg_mag_rms = float(np.sqrt(np.mean(np.sum(reloaded.B_bg_anomaly**2, axis=-1))))
            self.assertGreater(bg_mag_rms, 8.0)
            self.assertGreater(float(np.std(reloaded.noise_residual)), 0.1)

    def test_pawnee_catalog_and_processed_artifacts(self) -> None:
        catalog = load_catalog()
        for key in TARGET_CATALOG:
            self.assertIn(key, catalog["targets"])

        cal = catalog.get("pawnee_site2_calibration", {})
        self.assertIn("flights", cal)
        if cal["flights"]:
            for name in (
                "magnimbus_1m",
                "magnimbus_50cm",
                "magnimbus_20cm",
                "magdrone_1m",
                "magdrone_50cm",
            ):
                self.assertIn(name, cal["flights"])
                fl = load_flight(f"pawnee_{name}")
                self.assertAlmostEqual(float(np.median(fl["tmi_nt"])), 50_200.0, delta=300.0)
                self.assertIn("roll_deg", fl)
                self.assertIn("pitch_deg", fl)
                self.assertIn("velocity_mps", fl)
                if name.startswith("magdrone"):
                    self.assertEqual(fl["b_vec_nt"].shape[1], 3)

        # Entire processed directory stays lightweight (< 5 MB total)
        total_bytes = sum(p.stat().st_size for p in PROCESSED_DATA_DIR.glob("*") if p.is_file())
        self.assertLess(total_bytes, 5 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
