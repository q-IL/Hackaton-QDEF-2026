"""Datasheet-parameterized Atomic OPM and 3-axis Fluxgate sensor models (Phase 3).

Models real hardware specifications from Section 3:
    - QuSpin QTFM Gen-2 (Alkali Rb OPM — MagNIMBUS):
        Scalar |B|, ~3 pT/sqrt(Hz) white noise, negligible thermal/1/f drift,
        axial dead zone +/- 5 deg (< +/- 7 deg), 30,000 nT/m gradient tolerance, up to 1000 Hz.
    - Geometrics MagArrow II (Cs OPM):
        Scalar |B|, ~5 pT/sqrt(Hz) white noise, dual-cell (no dead zone),
        +/- 5 nT heading error, up to 1000 Hz.
    - SENSYS FGM3D/75 (3-axis Fluxgate — MagDrone R1):
        Vector (Bx, By, Bz), 10-30 pT/sqrt(Hz) + 1/f corner ~1-1.5 Hz,
        thermal drift up to +/- 0.3 nT/K, zero bias up to +/- 5 nT,
        non-orthogonality 0.5-1.0 deg, no dead zone.

Strict layer separation: zero matplotlib imports. All stochastic terms take an
explicit ``np.random.Generator`` (or seed) for exact reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from .platform import DroneSimulator, FlightTrajectory, PlatformSample
from .sensor_interface import MagneticSensor
from .world import MagneticEnvironment


def _generate_white_plus_pink_noise(
    n_samples: int,
    n_channels: int,
    sample_rate_hz: float,
    white_asd_nt_per_rthz: float,
    f_corner_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate zero-mean noise with one-sided PSD S(f) = S_w^2 * (1 + f_corner / f).

    Args:
        n_samples: Number of time samples N.
        n_channels: Number of independent channels (1 for scalar, 3 for vector).
        sample_rate_hz: Sampling frequency f_s [Hz].
        white_asd_nt_per_rthz: High-frequency white noise floor S_w [nT/sqrt(Hz)].
        f_corner_hz: 1/f knee frequency f_c [Hz] (0.0 yields pure white noise).
        rng: Explicit np.random.Generator.

    Returns:
        Noise array of shape (N, n_channels) in nT.
    """
    if white_asd_nt_per_rthz <= 0.0:
        return np.zeros((n_samples, n_channels), dtype=np.float64)

    sigma_sample = float(white_asd_nt_per_rthz) * math.sqrt(float(sample_rate_hz) / 2.0)
    white = rng.normal(0.0, sigma_sample, size=(n_samples, n_channels))
    if f_corner_hz <= 0.0 or n_samples < 4:
        return white

    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate_hz))
    shaping = np.ones_like(freqs)
    shaping[0] = 0.0  # Keep DC offset strictly governed by explicit bias/drift terms
    shaping[1:] = np.sqrt(1.0 + float(f_corner_hz) / freqs[1:])

    spec = np.fft.rfft(white, axis=0)
    colored = np.fft.irfft(spec * shaping[:, None], n=n_samples, axis=0)
    return colored


def build_fluxgate_calibration_matrix(
    gain_scale: tuple[float, float, float] = (1.004, 0.996, 1.003),
    non_orthogonality_deg: tuple[float, float, float] = (0.7, -0.6, 0.8),
) -> np.ndarray:
    """Build the 3x3 forward affine distortion matrix A for a 3-axis fluxgate.

    Forward measurement model:
        B_FG = A @ B_true_body + zero_bias + thermal_drift + noise

    So ideal noise-free inversion recovers:
        ||A^-1 @ (B_FG - zero_bias)|| == ||B_true_body|| == B_OPM
    """
    gx, gy, gz = (float(gain_scale[0]), float(gain_scale[1]), float(gain_scale[2]))
    a_xy, a_xz, a_yz = (
        math.radians(float(non_orthogonality_deg[0])),
        math.radians(float(non_orthogonality_deg[1])),
        math.radians(float(non_orthogonality_deg[2])),
    )

    u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_y = np.array([math.sin(a_xy), math.cos(a_xy), 0.0], dtype=np.float64)
    z_x = math.sin(a_xz)
    z_y = math.sin(a_yz) * math.cos(a_xz)
    z_z_sq = max(1.0 - z_x * z_x - z_y * z_y, 1e-12)
    u_z = np.array([z_x, z_y, math.sqrt(z_z_sq)], dtype=np.float64)

    return np.vstack((gx * u_x, gy * u_y, gz * u_z))


@dataclass(frozen=True)
class OPMReading:
    """Simulated scalar Atomic OPM time-series output."""

    t_s: np.ndarray  # (N,) timestamps [s]
    b_scalar_nt: np.ndarray  # (N,) measured scalar |B| [nT] (NaN inside dead zone if enabled)
    b_true_scalar_nt: np.ndarray  # (N,) noise-free ||B_body_total|| [nT]
    dead_zone_mask: np.ndarray  # (N,) True where sensor is inside axial dead zone
    gradient_overload_mask: np.ndarray  # (N,) True where |dB/ds| > max_gradient
    optical_angle_deg: np.ndarray  # (N,) acute angle [0, 90] deg between B_body and optical axis
    sample_rate_hz: float


@dataclass
class OPMSensor(MagneticSensor):
    """Reference benchmark Atomic OPM scalar sensor model (implements MagneticSensor)."""

    name: str = "quspin_qtfm_gen2"
    white_noise_pt_per_rthz: float = 3.0  # 3 pT/sqrt(Hz) for QuSpin QTFM Gen-2
    dead_zone_half_angle_deg: float = 5.0  # < +/- 7 deg (typ. +/- 5 deg)
    optical_axis_body: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    heading_error_nt: float = 0.0  # +/- 5 nT for MagArrow II; ~0 for QTFM
    max_gradient_nt_per_m: float = 30_000.0
    max_sample_rate_hz: float = 1_000.0
    mask_dead_zone_with_nan: bool = True

    def __post_init__(self) -> None:
        super().__init__(name=self.name, output_type="scalar")
        axis = np.asarray(self.optical_axis_body, dtype=np.float64)
        if axis.shape != (3,) or np.linalg.norm(axis) <= 0.0:
            raise ValueError("optical_axis_body must be a non-zero (3,) vector")
        self.optical_axis_body = axis / float(np.linalg.norm(axis))
        if self.white_noise_pt_per_rthz < 0.0:
            raise ValueError("white_noise_pt_per_rthz must be >= 0")
        if not (0.0 <= self.dead_zone_half_angle_deg < 90.0):
            raise ValueError("dead_zone_half_angle_deg must be in [0, 90)")

    @classmethod
    def quspin_qtfm_gen2(
        cls,
        *,
        optical_axis_body: np.ndarray | None = None,
        dead_zone_half_angle_deg: float = 5.0,
        white_noise_pt_per_rthz: float = 3.0,
    ) -> OPMSensor:
        """QuSpin QTFM Gen-2 (Alkali Rb OPM — MagNIMBUS datasheet preset)."""
        return cls(
            name="quspin_qtfm_gen2",
            white_noise_pt_per_rthz=white_noise_pt_per_rthz,
            dead_zone_half_angle_deg=dead_zone_half_angle_deg,
            optical_axis_body=(
                np.array([1.0, 0.0, 0.0], dtype=np.float64)
                if optical_axis_body is None
                else np.asarray(optical_axis_body, dtype=np.float64)
            ),
            heading_error_nt=0.0,
            max_gradient_nt_per_m=30_000.0,
            max_sample_rate_hz=1_000.0,
        )

    @classmethod
    def magarrow_ii(
        cls,
        *,
        heading_error_nt: float = 5.0,
        white_noise_pt_per_rthz: float = 5.0,
    ) -> OPMSensor:
        """Geometrics MagArrow II (Cs dual-cell OPM — no dead zone, +/-5 nT heading error)."""
        return cls(
            name="magarrow_ii",
            white_noise_pt_per_rthz=white_noise_pt_per_rthz,
            dead_zone_half_angle_deg=0.0,
            optical_axis_body=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            heading_error_nt=heading_error_nt,
            max_gradient_nt_per_m=30_000.0,
            max_sample_rate_hz=1_000.0,
        )

    def measure(
        self,
        platform_sample: PlatformSample,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> OPMReading:
        """Sample scalar |B| from a body-frame PlatformSample with OPM physics & defects."""
        if platform_sample.sample_rate_hz > self.max_sample_rate_hz + 1e-6:
            raise ValueError(
                f"Sample rate {platform_sample.sample_rate_hz} Hz exceeds "
                f"{self.name} max_sample_rate_hz={self.max_sample_rate_hz} Hz"
            )
        generator = rng if rng is not None else np.random.default_rng(seed)

        b_body = platform_sample.B_body_total  # (N, 3)
        n = b_body.shape[0]
        # Vector-first: scalar norm taken only at final scalar-sensor stage
        b_true_scalar = np.linalg.norm(b_body, axis=1)

        # Acute angle [0, 90 deg] between magnetic field vector and OPM optical axis
        safe_norm = np.maximum(b_true_scalar, 1e-12)
        cos_theta = np.clip(
            np.abs(b_body @ self.optical_axis_body) / safe_norm, 0.0, 1.0
        )
        optical_angle_deg = np.rad2deg(np.arccos(cos_theta))

        dead_zone_mask = (
            optical_angle_deg < self.dead_zone_half_angle_deg
            if self.dead_zone_half_angle_deg > 0.0
            else np.zeros(n, dtype=bool)
        )
        gradient_overload_mask = (
            platform_sample.grad_norm_nt_per_m > self.max_gradient_nt_per_m
        )

        # Optional heading error (e.g. MagArrow II +/- 5 nT cos(2*theta))
        heading_err = (
            self.heading_error_nt * np.cos(2.0 * np.deg2rad(optical_angle_deg))
            if self.heading_error_nt != 0.0
            else 0.0
        )

        white_asd_nt = self.white_noise_pt_per_rthz * 1.0e-3  # pT -> nT
        noise = _generate_white_plus_pink_noise(
            n_samples=n,
            n_channels=1,
            sample_rate_hz=platform_sample.sample_rate_hz,
            white_asd_nt_per_rthz=white_asd_nt,
            f_corner_hz=0.0,  # OPM is free of 1/f noise in 0.2-3 Hz band
            rng=generator,
        )[:, 0]

        measured = b_true_scalar + heading_err + noise
        if self.mask_dead_zone_with_nan and np.any(dead_zone_mask):
            measured = measured.copy()
            measured[dead_zone_mask] = np.nan

        return OPMReading(
            t_s=platform_sample.t_s.copy(),
            b_scalar_nt=measured,
            b_true_scalar_nt=b_true_scalar,
            dead_zone_mask=dead_zone_mask,
            gradient_overload_mask=gradient_overload_mask,
            optical_angle_deg=optical_angle_deg,
            sample_rate_hz=platform_sample.sample_rate_hz,
        )

    def read_batch(
        self,
        b_fields_nt: np.ndarray,
        t_s: np.ndarray | None = None,
        **context: Any,
    ) -> np.ndarray:
        """MagneticSensor interface: map (N, 3) input magnetic vectors to (N,) scalar readings."""
        b_arr = np.asarray(b_fields_nt, dtype=np.float64)
        if b_arr.ndim != 2 or b_arr.shape[1] != 3:
            raise ValueError(f"b_fields_nt must have shape (N, 3), got {b_arr.shape}")
        n = b_arr.shape[0]
        fs = float(context.get("sample_rate_hz", 250.0))
        if fs > self.max_sample_rate_hz + 1e-6:
            raise ValueError(
                f"Sample rate {fs} Hz exceeds {self.name} max_sample_rate_hz={self.max_sample_rate_hz} Hz"
            )
        rng = context.get("rng")
        seed = context.get("seed")
        generator = rng if rng is not None else np.random.default_rng(seed)

        b_true_scalar = np.linalg.norm(b_arr, axis=1)
        safe_norm = np.maximum(b_true_scalar, 1e-12)
        cos_theta = np.clip(np.abs(b_arr @ self.optical_axis_body) / safe_norm, 0.0, 1.0)
        optical_angle_deg = np.rad2deg(np.arccos(cos_theta))
        dead_zone_mask = (
            optical_angle_deg < self.dead_zone_half_angle_deg
            if self.dead_zone_half_angle_deg > 0.0
            else np.zeros(n, dtype=bool)
        )
        heading_err = (
            self.heading_error_nt * np.cos(2.0 * np.deg2rad(optical_angle_deg))
            if self.heading_error_nt != 0.0
            else 0.0
        )
        noise = _generate_white_plus_pink_noise(
            n_samples=n,
            n_channels=1,
            sample_rate_hz=fs,
            white_asd_nt_per_rthz=self.white_noise_pt_per_rthz * 1.0e-3,
            f_corner_hz=0.0,
            rng=generator,
        )[:, 0]
        measured = b_true_scalar + heading_err + noise
        if self.mask_dead_zone_with_nan and np.any(dead_zone_mask):
            measured = measured.copy()
            measured[dead_zone_mask] = np.nan
        return measured

    def read_point(
        self,
        b_field_nt: np.ndarray,
        t: float = 0.0,
        **context: Any,
    ) -> float:
        """MagneticSensor interface: single-point scalar OPM measurement [nT]."""
        vec = np.asarray(b_field_nt, dtype=np.float64).reshape(1, 3)
        return float(self.read_batch(vec, t_s=np.array([float(t)]), **context)[0])


@dataclass(frozen=True)
class FluxgateReading:
    """Simulated 3-axis Fluxgate vector magnetometer output."""

    t_s: np.ndarray  # (N,) timestamps [s]
    b_vec_nt: np.ndarray  # (N, 3) raw measured (Bx, By, Bz) in sensor frame [nT]
    b_true_body_nt: np.ndarray  # (N, 3) true body-frame field before sensor defects [nT]
    b_mag_nt: np.ndarray  # (N,) raw scalar norm ||b_vec_nt|| [nT]
    temperature_delta_k: np.ndarray  # (N,) temperature excursion [K]
    sample_rate_hz: float


@dataclass
class FluxgateSensor(MagneticSensor):
    """Reference benchmark 3-axis Fluxgate vector sensor model (implements MagneticSensor)."""

    name: str = "sensys_fgm3d_75"
    white_noise_pt_per_rthz: float = 20.0  # 10-30 pT/sqrt(Hz)
    pink_corner_hz: float = 1.25  # 1.0-1.5 Hz 1/f noise corner
    thermal_drift_nt_per_k: np.ndarray = field(
        default_factory=lambda: np.array([0.25, -0.20, 0.30], dtype=np.float64)
    )
    zero_bias_nt: np.ndarray = field(
        default_factory=lambda: np.array([3.5, -4.2, 2.8], dtype=np.float64)
    )
    gain_scale: tuple[float, float, float] = (1.004, 0.996, 1.003)
    non_orthogonality_deg: tuple[float, float, float] = (0.7, -0.6, 0.8)
    default_temp_ramp_k_per_min: float = 0.25

    def __post_init__(self) -> None:
        super().__init__(name=self.name, output_type="vector")
        self.thermal_drift_nt_per_k = np.asarray(
            self.thermal_drift_nt_per_k, dtype=np.float64
        ).copy()
        self.zero_bias_nt = np.asarray(self.zero_bias_nt, dtype=np.float64).copy()
        if self.thermal_drift_nt_per_k.shape != (3,):
            raise ValueError("thermal_drift_nt_per_k must have shape (3,)")
        if self.zero_bias_nt.shape != (3,):
            raise ValueError("zero_bias_nt must have shape (3,)")
        if self.white_noise_pt_per_rthz < 0.0:
            raise ValueError("white_noise_pt_per_rthz must be >= 0")
        if self.pink_corner_hz < 0.0:
            raise ValueError("pink_corner_hz must be >= 0")

    @property
    def calibration_matrix_A(self) -> np.ndarray:
        """True 3x3 forward affine matrix A (gains + non-orthogonality)."""
        return build_fluxgate_calibration_matrix(
            gain_scale=self.gain_scale,
            non_orthogonality_deg=self.non_orthogonality_deg,
        )

    @property
    def bias_vec_nt(self) -> np.ndarray:
        """True 3-element zero-offset bias vector b [nT]."""
        return self.zero_bias_nt.copy()

    @classmethod
    def sensys_fgm3d_75(cls) -> FluxgateSensor:
        """SENSYS FGM3D/75 (MagDrone R1 datasheet preset)."""
        return cls()

    @classmethod
    def ideal(cls) -> FluxgateSensor:
        """Noise-free, perfectly calibrated ideal 3-axis vector magnetometer."""
        return cls(
            name="ideal_fluxgate",
            white_noise_pt_per_rthz=0.0,
            pink_corner_hz=0.0,
            thermal_drift_nt_per_k=np.zeros(3, dtype=np.float64),
            zero_bias_nt=np.zeros(3, dtype=np.float64),
            gain_scale=(1.0, 1.0, 1.0),
            non_orthogonality_deg=(0.0, 0.0, 0.0),
            default_temp_ramp_k_per_min=0.0,
        )

    def measure(
        self,
        platform_sample: PlatformSample,
        *,
        temperature_delta_k: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> FluxgateReading:
        """Sample 3-axis vector (Bx, By, Bz) with affine distortion, thermal drift, and 1/f noise."""
        generator = rng if rng is not None else np.random.default_rng(seed)

        b_true_body = platform_sample.B_body_total  # (N, 3)
        n = b_true_body.shape[0]
        t_s = platform_sample.t_s

        if temperature_delta_k is None:
            dt_rel = t_s - t_s[0]
            temp_k = (self.default_temp_ramp_k_per_min / 60.0) * dt_rel
        else:
            temp_k = np.asarray(temperature_delta_k, dtype=np.float64)
            if temp_k.shape != (n,):
                raise ValueError(
                    f"temperature_delta_k must have shape ({n},), got {temp_k.shape}"
                )

        mat_a = self.calibration_matrix_A
        b_distorted = b_true_body @ mat_a.T + self.zero_bias_nt[None, :]
        b_thermal = temp_k[:, None] * self.thermal_drift_nt_per_k[None, :]

        white_asd_nt = self.white_noise_pt_per_rthz * 1.0e-3  # pT -> nT
        noise = _generate_white_plus_pink_noise(
            n_samples=n,
            n_channels=3,
            sample_rate_hz=platform_sample.sample_rate_hz,
            white_asd_nt_per_rthz=white_asd_nt,
            f_corner_hz=self.pink_corner_hz,
            rng=generator,
        )

        b_measured = b_distorted + b_thermal + noise
        b_mag = np.linalg.norm(b_measured, axis=1)

        return FluxgateReading(
            t_s=t_s.copy(),
            b_vec_nt=b_measured,
            b_true_body_nt=b_true_body.copy(),
            b_mag_nt=b_mag,
            temperature_delta_k=temp_k,
            sample_rate_hz=platform_sample.sample_rate_hz,
        )

    def read_batch(
        self,
        b_fields_nt: np.ndarray,
        t_s: np.ndarray | None = None,
        **context: Any,
    ) -> np.ndarray:
        """MagneticSensor interface: map (N, 3) input magnetic vectors to (N, 3) readings."""
        b_arr = np.asarray(b_fields_nt, dtype=np.float64)
        if b_arr.ndim != 2 or b_arr.shape[1] != 3:
            raise ValueError(f"b_fields_nt must have shape (N, 3), got {b_arr.shape}")
        n = b_arr.shape[0]
        fs = float(context.get("sample_rate_hz", 250.0))
        times = np.arange(n, dtype=np.float64) / fs if t_s is None else np.asarray(t_s, dtype=np.float64)
        temp_k = context.get("temperature_delta_k")
        if temp_k is None:
            temp_arr = (self.default_temp_ramp_k_per_min / 60.0) * (times - times[0])
        else:
            temp_arr = np.asarray(temp_k, dtype=np.float64)

        rng = context.get("rng")
        seed = context.get("seed")
        generator = rng if rng is not None else np.random.default_rng(seed)

        mat_a = self.calibration_matrix_A
        b_distorted = b_arr @ mat_a.T + self.zero_bias_nt[None, :]
        b_thermal = temp_arr[:, None] * self.thermal_drift_nt_per_k[None, :]
        noise = _generate_white_plus_pink_noise(
            n_samples=n,
            n_channels=3,
            sample_rate_hz=fs,
            white_asd_nt_per_rthz=self.white_noise_pt_per_rthz * 1.0e-3,
            f_corner_hz=self.pink_corner_hz,
            rng=generator,
        )
        return b_distorted + b_thermal + noise

    def read_point(
        self,
        b_field_nt: np.ndarray,
        t: float = 0.0,
        **context: Any,
    ) -> np.ndarray:
        """MagneticSensor interface: single-point 3-axis Fluxgate measurement [nT]."""
        vec = np.asarray(b_field_nt, dtype=np.float64).reshape(1, 3)
        return self.read_batch(vec, t_s=np.array([float(t)]), **context)[0]


# Explicit benchmark aliases emphasizing these are reference models for team comparison
BenchmarkOPMSensor = OPMSensor
BenchmarkFluxgateSensor = FluxgateSensor


@dataclass(frozen=True)
class HybridFlightResult:
    """Synchronized output of a simulated hybrid OPM + Fluxgate drone flight."""

    trajectory: FlightTrajectory
    opm_platform: PlatformSample
    fluxgate_platform: PlatformSample
    opm: OPMReading
    fluxgate: FluxgateReading

    def to_npz(self, path: str | Path) -> Path:
        """Export flight time series as a compressed .npz readable by load_flight()."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            t_s=self.trajectory.t_s,
            pos_drone_enu=self.trajectory.pos_enu,
            pos_opm_enu=self.opm_platform.pos_sensor_enu,
            pos_fg_enu=self.fluxgate_platform.pos_sensor_enu,
            roll_rad=self.trajectory.roll_rad,
            pitch_rad=self.trajectory.pitch_rad,
            yaw_rad=self.trajectory.yaw_rad,
            esc_current_a=self.trajectory.esc_current_a,
            b_true_enu_opm=self.opm_platform.B_true_enu,
            b_true_enu_fg=self.fluxgate_platform.B_true_enu,
            b_opm_scalar_nt=self.opm.b_scalar_nt,
            b_opm_dead_zone=self.opm.dead_zone_mask,
            b_fg_vec_nt=self.fluxgate.b_vec_nt,
            b_fg_mag_nt=self.fluxgate.b_mag_nt,
            sample_rate_hz=np.float64(self.trajectory.sample_rate_hz),
        )
        return out_path


class HybridSensorSuite:
    """End-to-end synchronized drone platform + Atomic OPM + 3-axis Fluxgate simulator."""

    def __init__(
        self,
        *,
        drone: DroneSimulator | None = None,
        opm: OPMSensor | None = None,
        fluxgate: FluxgateSensor | None = None,
        opm_lever_arm_body_m: np.ndarray | None = None,
        fluxgate_lever_arm_body_m: np.ndarray | None = None,
    ) -> None:
        self.drone: DroneSimulator = drone if drone is not None else DroneSimulator()
        self.opm: OPMSensor = opm if opm is not None else OPMSensor.quspin_qtfm_gen2()
        self.fluxgate: FluxgateSensor = (
            fluxgate if fluxgate is not None else FluxgateSensor.sensys_fgm3d_75()
        )
        self.opm_lever_arm_body_m: np.ndarray | None = (
            None
            if opm_lever_arm_body_m is None
            else np.asarray(opm_lever_arm_body_m, dtype=np.float64)
        )
        self.fluxgate_lever_arm_body_m: np.ndarray | None = (
            None
            if fluxgate_lever_arm_body_m is None
            else np.asarray(fluxgate_lever_arm_body_m, dtype=np.float64)
        )

    def simulate_flight(
        self,
        env: MagneticEnvironment,
        trajectory: FlightTrajectory,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        compute_gradient: bool = True,
    ) -> HybridFlightResult:
        """Simulate synchronized OPM + Fluxgate measurements over a FlightTrajectory."""
        generator = rng if rng is not None else np.random.default_rng(seed)
        opm_rng, fg_rng = generator.spawn(2)

        opm_plat = self.drone.sample_trajectory(
            env,
            trajectory,
            lever_arm_body_m=self.opm_lever_arm_body_m,
            compute_gradient=compute_gradient,
        )
        # Reuse platform sample when OPM and Fluxgate are co-located on the same boom
        co_located = (
            self.opm_lever_arm_body_m is None and self.fluxgate_lever_arm_body_m is None
        ) or (
            self.opm_lever_arm_body_m is not None
            and self.fluxgate_lever_arm_body_m is not None
            and np.allclose(self.opm_lever_arm_body_m, self.fluxgate_lever_arm_body_m)
        )
        if co_located:
            fg_plat = opm_plat
        else:
            fg_plat = self.drone.sample_trajectory(
                env,
                trajectory,
                lever_arm_body_m=self.fluxgate_lever_arm_body_m,
                compute_gradient=False,
            )

        opm_reading = self.opm.measure(opm_plat, rng=opm_rng)
        fg_reading = self.fluxgate.measure(fg_plat, rng=fg_rng)

        return HybridFlightResult(
            trajectory=trajectory,
            opm_platform=opm_plat,
            fluxgate_platform=fg_plat,
            opm=opm_reading,
            fluxgate=fg_reading,
        )
