"""Phase 1 verification suite: Earth field, continuous ENU world, loader, and speed."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import (
    PROCESSED_DATA_DIR,
    FieldData,
    load_field,
    load_flight,
    save_field,
)
from src.env.constants import (
    AXIS_E,
    AXIS_N,
    AXIS_U,
    FIELD_NPZ_REQUIRED_KEYS,
    SOCCER_PITCH_SIZE_M,
    enu_to_fid,
    fid_to_enu,
)
from src.env.earth import BackgroundFieldSource, DiurnalDriftSource, UniformEarthField
from src.env.world import FieldSource, MagneticEnvironment


class _ConstantOffsetSource(FieldSource):
    """Test helper source returning a fixed ENU vector."""

    def __init__(self, vec_nt: np.ndarray, name: str = "const_offset") -> None:
        super().__init__(name=name)
        self._vec = np.asarray(vec_nt, dtype=np.float64)

    def field_at(self, pos_enu: np.ndarray, t: float = 0.0) -> np.ndarray:
        out = np.empty((pos_enu.shape[0], 3), dtype=np.float64)
        out[:] = self._vec
        return out


class TestLayerSeparation(unittest.TestCase):
    """Verify strict layer separation: zero matplotlib imports in src/env/."""

    def test_no_matplotlib_in_env_source_files(self) -> None:
        env_dir = PROJECT_ROOT / "src" / "env"
        py_files = sorted(env_dir.glob("*.py"))
        self.assertGreater(len(py_files), 0)

        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(
                            "matplotlib",
                            alias.name,
                            f"Forbidden matplotlib import in {path}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(
                        "matplotlib",
                        node.module,
                        f"Forbidden matplotlib import in {path}",
                    )

    def test_matplotlib_not_loaded_by_env(self) -> None:
        self.assertNotIn("matplotlib", sys.modules)


class TestEarthFieldPhysics(unittest.TestCase):
    """Verify Northern Hemisphere ENU physics for Paris-Saclay and Pawnee presets."""

    def test_paris_saclay_preset_physics(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay")
        b0 = earth.B0_vec

        self.assertEqual(b0.shape, (3,))
        self.assertTrue(np.all(np.isfinite(b0)))

        # ||B0|| ≈ 48,100 nT (within ±500 nT if IGRF-14 is active, exact on fallback)
        self.assertAlmostEqual(earth.B0_mag, 48_100.0, delta=500.0)
        if earth.source_model == "analytical-fid":
            self.assertAlmostEqual(earth.B0_mag, 48_100.0, places=6)

        # Northern Hemisphere ENU signs: B_N > 0, B_U < 0 (downward dip ~64.2 deg)
        self.assertGreater(b0[AXIS_N], 0.0)
        self.assertLess(b0[AXIS_U], 0.0)
        self.assertGreater(b0[AXIS_E], 0.0)  # East declination ~1.8 deg

        self.assertAlmostEqual(earth.inclination_deg, 64.2, delta=1.5)
        self.assertAlmostEqual(earth.declination_deg, 1.8, delta=1.5)
        self.assertAlmostEqual(float(np.linalg.norm(earth.b0_hat)), 1.0, places=12)

    def test_pawnee_preset_physics(self) -> None:
        earth = UniformEarthField.from_preset("pawnee_ok", use_igrf=False)
        self.assertAlmostEqual(earth.B0_mag, 50_200.0, places=6)
        self.assertGreater(earth.B0_vec[AXIS_N], 0.0)
        self.assertLess(earth.B0_vec[AXIS_U], 0.0)
        self.assertAlmostEqual(earth.inclination_deg, 64.5, places=6)

    def test_fid_enu_roundtrip(self) -> None:
        for f_nt, inc_deg, dec_deg in [
            (48_100.0, 64.2, 1.8),
            (50_200.0, 64.5, 2.8),
            (35_000.0, -45.0, -12.3),
        ]:
            vec = fid_to_enu(f_nt, inc_deg, dec_deg)
            f2, inc2, dec2 = enu_to_fid(vec)
            self.assertAlmostEqual(f2, f_nt, places=9)
            self.assertAlmostEqual(inc2, inc_deg, places=9)
            self.assertAlmostEqual(dec2, dec_deg, places=9)


class TestMagneticEnvironmentAPI(unittest.TestCase):
    """Verify continuous 3D+time vectorized API and vector-first summation."""

    def test_vector_first_summation_not_scalar_addition(self) -> None:
        env = MagneticEnvironment()
        # Orthogonal vectors: [30000, 0, 0] + [0, 40000, 0] -> norm is 50000, not 70000
        env.add_source(_ConstantOffsetSource(np.array([30_000.0, 0.0, 0.0]), name="s1"))
        env.add_source(_ConstantOffsetSource(np.array([0.0, 40_000.0, 0.0]), name="s2"))

        pts = np.array([[10.0, 20.0, 1.0], [50.0, 50.0, 0.5]], dtype=np.float64)
        b_vec = env.field_at(pts, t=0.0)
        b_mag = env.total_intensity_at(pts, t=0.0)

        self.assertEqual(b_vec.shape, (2, 3))
        self.assertEqual(b_mag.shape, (2,))
        np.testing.assert_allclose(b_vec, [[30_000.0, 40_000.0, 0.0]] * 2)
        np.testing.assert_allclose(b_mag, [50_000.0, 50_000.0])

    def test_invalid_position_shape_raises(self) -> None:
        env = MagneticEnvironment(sources=[UniformEarthField.from_preset("paris_saclay")])
        with self.assertRaises(ValueError):
            env.field_at(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            env.field_at(np.zeros((5, 2)))

    def test_extensible_soccer_pitch_bounds(self) -> None:
        env = MagneticEnvironment(bounds_m=SOCCER_PITCH_SIZE_M)
        env.add_source(UniformEarthField.from_preset("paris_saclay"))
        sample = env.sample_plane(z=1.0, step=1.0)
        self.assertEqual(sample.X.shape, (69, 106))
        self.assertAlmostEqual(float(sample.X[0, -1]), 105.0)
        self.assertAlmostEqual(float(sample.Y[-1, 0]), 68.0)


class TestBackgroundAndDiurnalSources(unittest.TestCase):
    """Verify toggleable BackgroundFieldSource and DiurnalDriftSource behavior."""

    def test_synthetic_background_reproducibility_and_toggle(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        bg1 = BackgroundFieldSource.synthetic(
            b0_vec=earth.B0_vec, rng=np.random.default_rng(42)
        )
        bg2 = BackgroundFieldSource.synthetic(
            b0_vec=earth.B0_vec, rng=np.random.default_rng(42)
        )
        pts = np.array(
            [
                [0.0, 0.0, 1.0],
                [12.34, 56.78, 0.5],
                [100.0, 100.0, 2.0],
                [-5.0, 105.0, 1.0],  # out-of-bounds clamp must remain finite
            ],
            dtype=np.float64,
        )
        out1 = bg1.field_at(pts)
        out2 = bg2.field_at(pts)
        np.testing.assert_array_equal(out1, out2)
        self.assertTrue(np.all(np.isfinite(out1)))

        # Exact match at grid nodes
        node_pos = np.array([[bg1.X[10, 20], bg1.Y[10, 20], 1.5]])
        np.testing.assert_allclose(bg1.field_at(node_pos)[0], bg1.B_bg_grid[10, 20], atol=1e-12)

        # Toggle off removes background contribution cleanly
        env = MagneticEnvironment(sources=[earth, bg1])
        b_with_bg = env.field_at(pts)
        bg1.enabled = False
        b_without_bg = env.field_at(pts)
        np.testing.assert_allclose(b_without_bg, earth.field_at(pts))
        self.assertGreater(float(np.max(np.abs(b_with_bg - b_without_bg))), 1.0)

    def test_scalar_2d_background_projection_and_zero_bounds(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        xs = np.linspace(0.0, 10.0, 11)
        ys = np.linspace(0.0, 10.0, 11)
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        scalar_anom = np.full((11, 11), 20.0, dtype=np.float64)

        bg = BackgroundFieldSource.from_grid(
            X, Y, scalar_anom, B0_vec=earth.B0_vec, bounds_mode="zero"
        )
        inside = bg.field_at(np.array([[5.25, 4.75, 1.0]]))
        outside = bg.field_at(np.array([[15.0, 5.0, 1.0]]))
        np.testing.assert_allclose(inside[0], 20.0 * earth.b0_hat, atol=1e-12)
        np.testing.assert_allclose(outside[0], [0.0, 0.0, 0.0], atol=1e-12)

    def test_diurnal_drift_time_dependence_and_toggle(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        diurnal = DiurnalDriftSource(
            amplitude_nt=20.0,
            period_s=86_400.0,
            phase_rad=0.0,
            direction_enu=earth.b0_hat,
        )
        env = MagneticEnvironment(sources=[earth, diurnal])
        pts = np.array([[50.0, 50.0, 1.0]])

        b_t0 = env.field_at(pts, t=0.0)
        b_t6h = env.field_at(pts, t=21_600.0)  # quarter period -> +20 nT along b0_hat
        np.testing.assert_allclose(b_t0[0], earth.B0_vec, atol=1e-12)
        np.testing.assert_allclose(b_t6h[0] - b_t0[0], 20.0 * earth.b0_hat, atol=1e-12)

        diurnal.enabled = False
        np.testing.assert_allclose(env.field_at(pts, t=21_600.0)[0], earth.B0_vec, atol=1e-12)


class TestPerformanceAndDataPipeline(unittest.TestCase):
    """Verify < 20 ms plane sampling speed and v0 data loader contract."""

    def test_load_v0_mock_field_contract_and_size(self) -> None:
        v0_path = PROCESSED_DATA_DIR / "field_v0_mock.npz"
        self.assertTrue(v0_path.exists(), f"Expected baseline v0 artifact at {v0_path}")
        self.assertLess(v0_path.stat().st_size, 5 * 1024 * 1024, "Processed artifact must be < 5 MB")

        with np.load(v0_path, allow_pickle=False) as archive:
            for key in FIELD_NPZ_REQUIRED_KEYS:
                self.assertIn(key, archive.files)

        field_data = load_field("v0")
        self.assertEqual(field_data.X.shape, (201, 201))
        self.assertEqual(field_data.Y.shape, (201, 201))
        self.assertEqual(field_data.B_bg_anomaly.shape, (201, 201, 3))
        self.assertEqual(field_data.noise_residual.shape, (201, 201))
        self.assertAlmostEqual(field_data.grid_step_m, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(field_data.B0_vec)), 48_100.0, delta=500.0)

        env = field_data.to_environment(include_background=True, include_diurnal=True)
        sample = env.sample_plane(z=1.0, step=0.5, t=600.0)
        self.assertEqual(sample.B_vec.shape, (201, 201, 3))
        self.assertEqual(sample.B_mag.shape, (201, 201))
        self.assertFalse(np.any(np.isnan(sample.B_vec)))
        self.assertFalse(np.any(np.isnan(sample.B_mag)))

    def test_plane_sampling_201x201_under_20ms(self) -> None:
        field_data = load_field("v0")
        env = field_data.to_environment(include_background=True, include_diurnal=True)

        # Warmup call
        sample = env.sample_plane(z=1.0, step=0.5, t=0.0)
        self.assertEqual(sample.B_mag.shape, (201, 201))
        self.assertFalse(np.any(np.isnan(sample.B_vec)))

        timings_ms: list[float] = []
        for _ in range(7):
            t0 = time.perf_counter()
            sample = env.sample_plane(z=1.0, step=0.5, t=123.4)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        median_ms = float(np.median(timings_ms))
        self.assertLess(
            median_ms,
            20.0,
            f"201x201 plane sampling too slow: median={median_ms:.2f} ms (all={timings_ms})",
        )

    def test_save_load_field_and_flight_roundtrip(self) -> None:
        field_data = load_field("v0")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_npz = save_field(tmp / "test_field.npz", field_data)
            reloaded = load_field(out_npz)
            np.testing.assert_allclose(reloaded.B0_vec, field_data.B0_vec)
            np.testing.assert_allclose(reloaded.B_bg_anomaly, field_data.B_bg_anomaly)

            # Verify load_flight on both .npz and .csv
            flight_npz = tmp / "flight.npz"
            np.savez_compressed(flight_npz, t=np.array([0.0, 0.1]), b_opm=np.array([48100.0, 48101.0]))
            loaded_npz = load_flight(flight_npz)
            np.testing.assert_allclose(loaded_npz["b_opm"], [48100.0, 48101.0])

            flight_csv = tmp / "flight.csv"
            flight_csv.write_text("t,x,y,z\n0.0,1.0,2.0,1.5\n0.5,2.0,2.0,1.5\n", encoding="utf-8")
            loaded_csv = load_flight(flight_csv)
            np.testing.assert_allclose(loaded_csv["z"], [1.5, 1.5])


if __name__ == "__main__":
    unittest.main()
