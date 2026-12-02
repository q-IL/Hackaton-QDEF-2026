"""Tests for the pluggable MagneticSensor interface and SensorTestBench."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env import (
    BenchmarkFluxgateSensor,
    BenchmarkOPMSensor,
    CallableSensor,
    DipoleCollection,
    MagneticEnvironment,
    MagneticSensor,
    SensorTestBench,
    UniformEarthField,
    format_comparison_table,
    generate_hover_yaw_trajectory,
)


class _DummyPointScalarSensor(MagneticSensor):
    """Teammate-style minimal single-point scalar sensor."""

    def __init__(self, offset_nt: float = 2.5) -> None:
        super().__init__(name="dummy_scalar", output_type="scalar")
        self.offset_nt = offset_nt

    def read_point(self, b_field_nt: np.ndarray, t: float = 0.0, **context: Any) -> float:
        return float(np.linalg.norm(b_field_nt)) + self.offset_nt


class _DummyPointVectorSensor(MagneticSensor):
    """Teammate-style minimal single-point vector sensor."""

    def __init__(self, bias_nt: np.ndarray) -> None:
        super().__init__(name="dummy_vector", output_type="vector")
        self.bias_nt = np.asarray(bias_nt, dtype=np.float64)

    def read_point(self, b_field_nt: np.ndarray, t: float = 0.0, **context: Any) -> np.ndarray:
        return b_field_nt + self.bias_nt


class TestPluggableSensorInterface(unittest.TestCase):
    """Verify teammate sensors plug in cleanly alongside benchmark OPM & Fluxgate."""

    def setUp(self) -> None:
        self.earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        self.mine = DipoleCollection.from_arrays(
            positions_enu=np.array([[50.0, 50.0, 0.0]]),
            moments_am2=np.array([[0.0, 0.0, 1.0]]),
        )
        self.env = MagneticEnvironment(sources=[self.earth, self.mine])
        self.bench = SensorTestBench(env=self.env)

    def test_single_point_custom_subclass_and_callable(self) -> None:
        s_scalar = _DummyPointScalarSensor(offset_nt=2.5)
        res = self.bench.run_point(s_scalar, pos_enu=(50.0, 50.0, 1.0), t=0.0)
        self.assertAlmostEqual(res["scalar_error_nt"], 2.5, places=10)

        # Plain 1-arg Python function B -> reading
        def plain_fn(b_nt: np.ndarray) -> float:
            return float(np.linalg.norm(b_nt)) - 1.25

        res_fn = self.bench.run_point(plain_fn, pos_enu=(50.0, 50.0, 1.0), t=0.0)
        self.assertAlmostEqual(res_fn["scalar_error_nt"], -1.25, places=10)

        # Plain 2-arg Python function (B, t) -> vector reading
        def plain_vec_fn(b_nt: np.ndarray, t: float) -> np.ndarray:
            return b_nt + np.array([t, 0.0, 0.0])

        res_vec = self.bench.run_point(
            plain_vec_fn, pos_enu=(50.0, 50.0, 1.0), t=3.0, output_type="vector"
        )
        np.testing.assert_allclose(
            res_vec["reading_nt"] - res_vec["b_true_enu_nt"], [3.0, 0.0, 0.0], atol=1e-12
        )

        # Plain function with (B, rng=None) — second param is rng, NOT time t
        def plain_rng_fn(b_nt: np.ndarray, rng: np.random.Generator | None = None) -> float:
            assert rng is not None
            return float(np.linalg.norm(b_nt) + rng.normal(0.0, 1e-6))

        res_rng = self.bench.run_point(
            plain_rng_fn, pos_enu=(50.0, 50.0, 1.0), t=1.5, rng=np.random.default_rng(7)
        )
        self.assertAlmostEqual(res_rng["scalar_error_nt"], 0.0, delta=1e-4)

    def test_trajectory_enu_and_body_frames_with_benchmarks(self) -> None:
        traj = generate_hover_yaw_trajectory(
            pos_enu=(50.0, 50.0, 1.8), duration_s=2.0, sample_rate_hz=50.0
        )
        custom_scalar = _DummyPointScalarSensor(offset_nt=2.5)
        custom_vector = _DummyPointVectorSensor(bias_nt=np.array([1.0, -2.0, 0.5]))
        vectorized_fn = CallableSensor(
            lambda b_arr: np.linalg.norm(b_arr, axis=1) + 0.5,
            name="fast_vec_scalar",
            output_type="scalar",
            vectorized=True,
        )

        # Pure external field (frame='enu')
        res_enu = self.bench.compare(
            [custom_scalar, custom_vector, vectorized_fn],
            traj,
            frame="enu",
            include_benchmarks=True,
            seed=42,
        )
        self.assertIn("dummy_scalar", res_enu)
        self.assertIn("dummy_vector", res_enu)
        self.assertIn("fast_vec_scalar", res_enu)
        self.assertIn("quspin_qtfm_gen2", res_enu)
        self.assertIn("sensys_fgm3d_75", res_enu)

        self.assertAlmostEqual(res_enu["dummy_scalar"].rmse_vs_input_nt, 2.5, places=10)
        self.assertAlmostEqual(res_enu["fast_vec_scalar"].rmse_vs_input_nt, 0.5, places=10)
        # In pure ENU frame, error vs input equals error vs true ENU identically
        self.assertAlmostEqual(
            res_enu["dummy_scalar"].rmse_vs_input_nt,
            res_enu["dummy_scalar"].rmse_vs_true_enu_nt,
            places=10,
        )

        # Drone-mounted frame ('body') adds platform interference -> rmse_vs_true_enu > rmse_vs_input
        res_body = self.bench.compare(
            [custom_scalar],
            traj,
            frame="body",
            include_benchmarks=True,
            seed=42,
        )
        self.assertAlmostEqual(res_body["dummy_scalar"].rmse_vs_input_nt, 2.5, places=10)
        self.assertGreater(res_body["dummy_scalar"].rmse_vs_true_enu_nt, 5.0)

        # Benchmark aliases are MagneticSensor instances
        self.assertIsInstance(BenchmarkOPMSensor.quspin_qtfm_gen2(), MagneticSensor)
        self.assertIsInstance(BenchmarkFluxgateSensor.sensys_fgm3d_75(), MagneticSensor)

        table = format_comparison_table(res_enu)
        self.assertIn("quspin_qtfm_gen2", table)
        self.assertIn("sensys_fgm3d_75", table)
        self.assertIn("dummy_scalar", table)


if __name__ == "__main__":
    unittest.main()
