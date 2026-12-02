"""Phase 3 verification suite: DroneSimulator, OPMSensor, FluxgateSensor, and HybridSuite."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.loader import load_field, load_flight, load_ground_truth
from src.env.earth import DiurnalDriftSource, UniformEarthField
from src.env.platform import (
    DroneMagneticModel,
    DroneSimulator,
    euler_zyx_to_rot_body_to_enu,
    euler_zyx_to_rot_enu_to_body,
    generate_figure8_calibration_trajectory,
    generate_hover_yaw_trajectory,
    generate_lawnmower_trajectory,
)
from src.env.sensors import FluxgateSensor, HybridSensorSuite, OPMSensor
from src.env.world import MagneticEnvironment


class TestDronePlatformPhysics(unittest.TestCase):
    """Verify rotations, lever arm geometry, hover 360-deg yaw, and ESC steps."""

    def test_rotation_matrices_are_special_orthogonal(self) -> None:
        rng = np.random.default_rng(7)
        roll = rng.uniform(-math.pi, math.pi, size=50)
        pitch = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=50)
        yaw = rng.uniform(-math.pi, math.pi, size=50)

        r_b2e = euler_zyx_to_rot_body_to_enu(roll, pitch, yaw)
        r_e2b = euler_zyx_to_rot_enu_to_body(roll, pitch, yaw)

        eye = np.broadcast_to(np.eye(3), (50, 3, 3))
        np.testing.assert_allclose(r_e2b @ r_b2e, eye, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(r_b2e), np.ones(50), atol=1e-12)

    def test_lever_arm_offset_transforms_with_yaw(self) -> None:
        traj = generate_hover_yaw_trajectory(
            pos_enu=(50.0, 50.0, 2.0),
            duration_s=4.0,
            sample_rate_hz=10.0,  # 41 samples -> idx 10 is yaw = pi/2
            n_rotations=1.0,
        )
        arm = np.array([0.5, 0.0, -0.8], dtype=np.float64)
        drone = DroneSimulator(DroneMagneticModel.clean(lever_arm_body_m=arm))
        pos_s = drone.sensor_positions_enu(traj)

        # yaw = 0: sensor at (50.5, 50.0, 1.2)
        np.testing.assert_allclose(pos_s[0], [50.5, 50.0, 1.2], atol=1e-12)
        # yaw = pi/2: body +x points along ENU +N -> sensor at (50.0, 50.5, 1.2)
        np.testing.assert_allclose(pos_s[10], [50.0, 50.5, 1.2], atol=1e-12)
        # yaw = pi: body +x points along ENU -E -> sensor at (49.5, 50.0, 1.2)
        np.testing.assert_allclose(pos_s[20], [49.5, 50.0, 1.2], atol=1e-12)

    def test_hover_360_yaw_constant_enu_shifted_ellipse_and_esc_step(self) -> None:
        """Brief verification test:
        Hovering 360-deg yaw with no mines keeps ||B_ENU|| constant while raw
        fluxgate traces a shifted ellipse and ESC current spikes create clean step offsets.
        """
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        env = MagneticEnvironment(sources=[earth])

        traj_base = generate_hover_yaw_trajectory(
            pos_enu=(50.0, 50.0, 1.8),
            duration_s=10.0,
            sample_rate_hz=250.0,
            n_rotations=1.0,
            base_current_a=25.0,
            current_step_a=0.0,
        )
        traj_step = generate_hover_yaw_trajectory(
            pos_enu=(50.0, 50.0, 1.8),
            duration_s=10.0,
            sample_rate_hz=250.0,
            n_rotations=1.0,
            base_current_a=25.0,
            current_step_a=20.0,
            step_window_s=(4.0, 7.0),
        )

        # Exaggerate soft-iron slightly or use typical model + typical fluxgate
        model = DroneMagneticModel.typical_uav()
        drone = DroneSimulator(model)
        plat_base = drone.sample_trajectory(env, traj_base, compute_gradient=False)
        plat_step = drone.sample_trajectory(env, traj_step, compute_gradient=False)

        # 1. ||B_ENU|| must stay strictly constant across the full 360-deg hover
        b_enu_norm = plat_base.B_true_scalar_nt
        self.assertLess(float(np.max(np.abs(b_enu_norm - earth.B0_mag))), 1e-10)

        # True rotated horizontal trace is an exact circle centered at (0, 0)
        h_true = math.hypot(earth.B0_vec[0], earth.B0_vec[1])
        r_ext = np.hypot(plat_base.B_ext_body[:, 0], plat_base.B_ext_body[:, 1])
        self.assertLess(float(np.max(np.abs(r_ext - h_true))), 1e-10)

        # 2. Raw fluxgate (Bx, By) traces a shifted ellipse (nonzero center & non-circular radii)
        fg = FluxgateSensor(
            white_noise_pt_per_rthz=0.0,
            pink_corner_hz=0.0,
            default_temp_ramp_k_per_min=0.0,
        )
        fg_base = fg.measure(plat_base, seed=1)
        fg_step = fg.measure(plat_step, seed=1)

        # Drop duplicate endpoint (yaw=2pi == yaw=0) for unbiased centroid/radius stats
        bx = fg_base.b_vec_nt[:-1, 0]
        by = fg_base.b_vec_nt[:-1, 1]
        cx, cy = float(np.mean(bx)), float(np.mean(by))
        # Center shifted away from (0, 0) by permanent + ESC + fluxgate zero bias + cross-coupling from B_U
        self.assertGreater(math.hypot(cx, cy), 10.0)

        # Centered trace is non-circular (ellipse with distinct major and minor semi-axes)
        radii = np.hypot(bx - cx, by - cy)
        axis_ratio = float(np.max(radii) / np.min(radii))
        self.assertGreater(axis_ratio, 1.005)

        # 3. ESC current spike (+20 A in [4s, 7s]) creates an exact clean step offset
        in_step = (traj_step.t_s >= 4.0) & (traj_step.t_s <= 7.0)
        out_step = ~in_step
        expected_body_step = 20.0 * model.esc_coupling_nt_per_a
        diff_body = plat_step.B_body_total - plat_base.B_body_total

        np.testing.assert_allclose(
            diff_body[in_step],
            np.broadcast_to(expected_body_step, diff_body[in_step].shape),
            atol=1e-12,
        )
        np.testing.assert_allclose(diff_body[out_step], 0.0, atol=1e-12)

        expected_fg_step = fg.calibration_matrix_A @ expected_body_step
        diff_fg = fg_step.b_vec_nt - fg_base.b_vec_nt
        np.testing.assert_allclose(
            diff_fg[in_step],
            np.broadcast_to(expected_fg_step, diff_fg[in_step].shape),
            atol=1e-12,
        )
        np.testing.assert_allclose(diff_fg[out_step], 0.0, atol=1e-12)


class TestSensorModelsAndHybridIdentity(unittest.TestCase):
    """Verify OPM & Fluxgate datasheet noise, dead zones, thermal drift, and coupling."""

    def test_opm_white_noise_dead_zone_and_magarrow_preset(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        env = MagneticEnvironment(sources=[earth])

        # Stationary flight with clean drone so B_body == B0_vec
        traj = generate_hover_yaw_trajectory(
            duration_s=100.0, sample_rate_hz=250.0, n_rotations=0.0
        )
        plat = DroneSimulator(DroneMagneticModel.clean()).sample_trajectory(
            env, traj, compute_gradient=False
        )

        # Optical axis perpendicular to B0 -> 0% dead zone, exact white noise floor
        perp_axis = np.cross(earth.b0_hat, np.array([1.0, 0.0, 0.0]))
        qtfm = OPMSensor.quspin_qtfm_gen2(optical_axis_body=perp_axis)
        reading = qtfm.measure(plat, rng=np.random.default_rng(42))

        self.assertFalse(np.any(reading.dead_zone_mask))
        self.assertTrue(np.all(np.isfinite(reading.b_scalar_nt)))
        expected_std = 0.003 * math.sqrt(250.0 / 2.0)  # 3 pT/sqrt(Hz) * sqrt(125 Hz)
        measured_std = float(np.std(reading.b_scalar_nt - reading.b_true_scalar_nt))
        self.assertAlmostEqual(measured_std, expected_std, delta=0.15 * expected_std)

        # Optical axis aligned with B0 -> 100% axial dead zone -> NaN masked
        qtfm_dead = OPMSensor.quspin_qtfm_gen2(optical_axis_body=earth.b0_hat)
        dead_reading = qtfm_dead.measure(plat, rng=np.random.default_rng(42))
        self.assertTrue(np.all(dead_reading.dead_zone_mask))
        self.assertTrue(np.all(np.isnan(dead_reading.b_scalar_nt)))

        # MagArrow II dual-cell has zero dead zone even along B0 and +/-5 nT heading error
        magarrow = OPMSensor.magarrow_ii()
        ma_reading = magarrow.measure(plat, rng=np.random.default_rng(42))
        self.assertFalse(np.any(ma_reading.dead_zone_mask))
        self.assertTrue(np.all(np.isfinite(ma_reading.b_scalar_nt)))

    def test_fluxgate_hybrid_calibration_identity_and_pink_noise(self) -> None:
        earth = UniformEarthField.from_preset("paris_saclay", use_igrf=False)
        env = MagneticEnvironment(sources=[earth])
        traj = generate_figure8_calibration_trajectory(duration_s=16.0, sample_rate_hz=250.0)
        plat = DroneSimulator(DroneMagneticModel.typical_uav()).sample_trajectory(
            env, traj, compute_gradient=False
        )

        # 1. Exact noise-free hybrid coupling identity: ||A^-1 (B_FG - b)|| == B_OPM
        fg_cal = FluxgateSensor(
            white_noise_pt_per_rthz=0.0,
            pink_corner_hz=0.0,
            default_temp_ramp_k_per_min=0.0,
        )
        opm_clean = OPMSensor(
            white_noise_pt_per_rthz=0.0,
            dead_zone_half_angle_deg=0.0,
            heading_error_nt=0.0,
        )
        fg_r = fg_cal.measure(plat, seed=0)
        opm_r = opm_clean.measure(plat, seed=0)

        a_inv = np.linalg.inv(fg_cal.calibration_matrix_A)
        b_recovered = (fg_r.b_vec_nt - fg_cal.bias_vec_nt[None, :]) @ a_inv.T
        np.testing.assert_allclose(
            np.linalg.norm(b_recovered, axis=1), opm_r.b_scalar_nt, atol=1e-10
        )

        # 2. Verify 1/f pink noise corner elevates low-frequency PSD above high-frequency floor
        traj_long = generate_hover_yaw_trajectory(
            duration_s=40.0, sample_rate_hz=250.0, n_rotations=0.0
        )
        plat_clean = DroneSimulator(DroneMagneticModel.clean()).sample_trajectory(
            env, traj_long, compute_gradient=False
        )
        fg_noisy = FluxgateSensor(
            white_noise_pt_per_rthz=20.0,
            pink_corner_hz=1.25,
            thermal_drift_nt_per_k=np.zeros(3),
            zero_bias_nt=np.zeros(3),
            gain_scale=(1.0, 1.0, 1.0),
            non_orthogonality_deg=(0.0, 0.0, 0.0),
        )
        noisy_r = fg_noisy.measure(plat_clean, rng=np.random.default_rng(101))
        err = noisy_r.b_vec_nt - noisy_r.b_true_body_nt  # pure noise (N, 3)

        freqs = np.fft.rfftfreq(err.shape[0], d=1.0 / 250.0)
        psd = (2.0 / (250.0 * err.shape[0])) * np.mean(np.abs(np.fft.rfft(err, axis=0)) ** 2, axis=1)
        low_band = (freqs >= 0.05) & (freqs <= 0.5)
        high_band = (freqs >= 30.0) & (freqs <= 100.0)

        low_psd = float(np.mean(psd[low_band]))
        high_psd = float(np.mean(psd[high_band]))
        self.assertGreater(low_psd, 3.0 * high_psd)
        # High-frequency ASD should match ~20 pT/sqrt(Hz) = 0.020 nT/sqrt(Hz)
        self.assertAlmostEqual(math.sqrt(high_psd), 0.020, delta=0.004)

    def test_hybrid_suite_lawnmower_survey_and_npz_export(self) -> None:
        fd = load_field("v0")
        dip = load_ground_truth("easy").mines_only()
        diurnal = DiurnalDriftSource(amplitude_nt=15.0, direction_enu=fd.B0_vec)
        env = fd.to_environment(
            include_background=True,
            diurnal_source=diurnal,
            dipoles=dip,
        )

        traj = generate_lawnmower_trajectory(
            x_bounds=(10.0, 14.0),
            y_bounds=(10.0, 20.0),
            line_spacing_m=2.0,
            altitude_m=1.8,
            speed_mps=2.0,
            sample_rate_hz=100.0,
            agl_jitter_std_m=0.15,
            rng=np.random.default_rng(55),
        )
        # Verify AGL jitter std matches ~0.15 m
        self.assertAlmostEqual(float(np.std(traj.pos_enu[:, 2])), 0.15, delta=0.02)

        suite = HybridSensorSuite(
            opm_lever_arm_body_m=np.array([0.0, 0.0, -0.8]),
            fluxgate_lever_arm_body_m=np.array([0.0, 0.0, -0.5]),
        )
        result = suite.simulate_flight(env, traj, rng=np.random.default_rng(77))
        self.assertEqual(result.opm.b_scalar_nt.shape, (traj.n_samples,))
        self.assertEqual(result.fluxgate.b_vec_nt.shape, (traj.n_samples, 3))

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = result.to_npz(Path(tmpdir) / "sim_flight.npz")
            reloaded = load_flight(npz_path)
            self.assertIn("b_opm_scalar_nt", reloaded)
            self.assertIn("b_fg_vec_nt", reloaded)
            np.testing.assert_allclose(reloaded["b_fg_vec_nt"], result.fluxgate.b_vec_nt)


if __name__ == "__main__":
    unittest.main()
