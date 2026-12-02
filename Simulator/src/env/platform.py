"""Drone platform wrapper: frame rotations, lever arms, Tolles-Lawson & ESC interference (Phase 3).

Strict layer separation:
    - ``MagneticEnvironment`` computes the pure physical field B_ENU(x, y, z, t) [nT].
    - ``DroneSimulator`` sits strictly downstream: it evaluates sensor positions with
      rigid-body lever arms, rotates B_ENU into the drone body frame via R_ENU_to_body,
      and injects permanent, induced, eddy-current, and ESC motor-current interference.
    - Zero matplotlib imports.

Frame convention (right-handed ZYX Euler angles in radians):
    - When roll = pitch = yaw = 0, body axes (+x_b, +y_b, +z_b) align with ENU (+E, +N, +U).
    - R_body_to_ENU = R_z(yaw) @ R_y(pitch) @ R_x(roll)
    - R_ENU_to_body = R_body_to_ENU^T  (strictly orthogonal: det = +1, norm-preserving)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .constants import DEFAULT_FIELD_SIZE_M
from .world import MagneticEnvironment


def euler_zyx_to_rot_body_to_enu(
    roll_rad: np.ndarray,
    pitch_rad: np.ndarray,
    yaw_rad: np.ndarray,
) -> np.ndarray:
    """Compute vectorized rotation matrices R_body_to_ENU of shape (N, 3, 3)."""
    roll = np.asarray(roll_rad, dtype=np.float64)
    pitch = np.asarray(pitch_rad, dtype=np.float64)
    yaw = np.asarray(yaw_rad, dtype=np.float64)
    if not (roll.shape == pitch.shape == yaw.shape and roll.ndim == 1):
        raise ValueError(
            f"roll, pitch, yaw must be 1D arrays of equal length, got "
            f"{roll.shape}, {pitch.shape}, {yaw.shape}"
        )

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    n = roll.shape[0]
    rot = np.empty((n, 3, 3), dtype=np.float64)

    # R = R_z(yaw) @ R_y(pitch) @ R_x(roll)
    rot[:, 0, 0] = cy * cp
    rot[:, 0, 1] = cy * sp * sr - sy * cr
    rot[:, 0, 2] = cy * sp * cr + sy * sr

    rot[:, 1, 0] = sy * cp
    rot[:, 1, 1] = sy * sp * sr + cy * cr
    rot[:, 1, 2] = sy * sp * cr - cy * sr

    rot[:, 2, 0] = -sp
    rot[:, 2, 1] = cp * sr
    rot[:, 2, 2] = cp * cr
    return rot


def euler_zyx_to_rot_enu_to_body(
    roll_rad: np.ndarray,
    pitch_rad: np.ndarray,
    yaw_rad: np.ndarray,
) -> np.ndarray:
    """Compute vectorized rotation matrices R_ENU_to_body of shape (N, 3, 3)."""
    return np.ascontiguousarray(
        euler_zyx_to_rot_body_to_enu(roll_rad, pitch_rad, yaw_rad).transpose(0, 2, 1)
    )


@dataclass(frozen=True)
class FlightTrajectory:
    """Time-series drone kinematics and ESC motor current in ENU."""

    t_s: np.ndarray  # (N,) timestamps [s]
    pos_enu: np.ndarray  # (N, 3) drone CoM position in ENU [m]
    roll_rad: np.ndarray  # (N,) roll [rad]
    pitch_rad: np.ndarray  # (N,) pitch [rad]
    yaw_rad: np.ndarray  # (N,) yaw [rad]
    esc_current_a: np.ndarray  # (N,) total motor/ESC current I(t) [A]
    sample_rate_hz: float
    is_turning: np.ndarray  # (N,) bool mask (True during turns)

    def __post_init__(self) -> None:
        n = len(self.t_s)
        if n < 2:
            raise ValueError("FlightTrajectory requires at least 2 samples")
        if self.pos_enu.shape != (n, 3):
            raise ValueError(f"pos_enu must have shape {(n, 3)}, got {self.pos_enu.shape}")
        for name, arr in (
            ("roll_rad", self.roll_rad),
            ("pitch_rad", self.pitch_rad),
            ("yaw_rad", self.yaw_rad),
            ("esc_current_a", self.esc_current_a),
            ("is_turning", self.is_turning),
        ):
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
        if self.sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz}")

    @property
    def n_samples(self) -> int:
        return int(self.t_s.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1] - self.t_s[0])

    @property
    def velocity_enu(self) -> np.ndarray:
        """Numerical drone velocity [m/s], shape (N, 3)."""
        return np.gradient(self.pos_enu, self.t_s, axis=0)

    @property
    def accel_enu(self) -> np.ndarray:
        """Numerical drone acceleration [m/s^2], shape (N, 3)."""
        return np.gradient(self.velocity_enu, self.t_s, axis=0)

    @property
    def R_body_to_enu(self) -> np.ndarray:
        return euler_zyx_to_rot_body_to_enu(self.roll_rad, self.pitch_rad, self.yaw_rad)

    @property
    def R_enu_to_body(self) -> np.ndarray:
        return euler_zyx_to_rot_enu_to_body(self.roll_rad, self.pitch_rad, self.yaw_rad)


@dataclass
class DroneMagneticModel:
    """Physical drone body-frame magnetic interference parameters.

    Total body-frame field at the sensor mount:
        B_body(t) = B_ext_body(t)
                    + permanent_nt
                    + induced_tensor @ B_ext_body(t)
                    + eddy_tensor_s @ d(B_ext_body)/dt
                    + esc_coupling_nt_per_a * I(t)
    """

    lever_arm_body_m: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, -0.8], dtype=np.float64)
    )
    permanent_nt: np.ndarray = field(
        default_factory=lambda: np.array([14.0, -9.5, 18.0], dtype=np.float64)
    )
    induced_tensor: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [3.5e-4, 1.2e-4, -0.8e-4],
                [1.2e-4, -2.5e-4, 0.6e-4],
                [-0.8e-4, 0.6e-4, 4.0e-4],
            ],
            dtype=np.float64,
        )
    )
    eddy_tensor_s: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [2.0e-5, 0.5e-5, -0.3e-5],
                [-0.4e-5, 1.8e-5, 0.4e-5],
                [0.2e-5, -0.3e-5, 2.5e-5],
            ],
            dtype=np.float64,
        )
    )
    esc_coupling_nt_per_a: np.ndarray = field(
        default_factory=lambda: np.array([0.45, -0.25, 0.85], dtype=np.float64)
    )

    def __post_init__(self) -> None:
        self.lever_arm_body_m = np.asarray(self.lever_arm_body_m, dtype=np.float64).copy()
        self.permanent_nt = np.asarray(self.permanent_nt, dtype=np.float64).copy()
        self.induced_tensor = np.asarray(self.induced_tensor, dtype=np.float64).copy()
        self.eddy_tensor_s = np.asarray(self.eddy_tensor_s, dtype=np.float64).copy()
        self.esc_coupling_nt_per_a = np.asarray(
            self.esc_coupling_nt_per_a, dtype=np.float64
        ).copy()

        if self.lever_arm_body_m.shape != (3,):
            raise ValueError("lever_arm_body_m must have shape (3,)")
        if self.permanent_nt.shape != (3,):
            raise ValueError("permanent_nt must have shape (3,)")
        if self.induced_tensor.shape != (3, 3):
            raise ValueError("induced_tensor must have shape (3, 3)")
        if self.eddy_tensor_s.shape != (3, 3):
            raise ValueError("eddy_tensor_s must have shape (3, 3)")
        if self.esc_coupling_nt_per_a.shape != (3,):
            raise ValueError("esc_coupling_nt_per_a must have shape (3,)")

    @classmethod
    def typical_uav(cls) -> DroneMagneticModel:
        """Default multirotor UAV interference profile (e.g. DJI M350 + 0.8 m boom)."""
        return cls()

    @classmethod
    def clean(
        cls, lever_arm_body_m: np.ndarray | None = None
    ) -> DroneMagneticModel:
        """Zero-interference reference drone model (pure frame rotation & lever arm)."""
        arm = (
            np.zeros(3, dtype=np.float64)
            if lever_arm_body_m is None
            else np.asarray(lever_arm_body_m, dtype=np.float64)
        )
        return cls(
            lever_arm_body_m=arm,
            permanent_nt=np.zeros(3, dtype=np.float64),
            induced_tensor=np.zeros((3, 3), dtype=np.float64),
            eddy_tensor_s=np.zeros((3, 3), dtype=np.float64),
            esc_coupling_nt_per_a=np.zeros(3, dtype=np.float64),
        )


@dataclass(frozen=True)
class PlatformSample:
    """Body-frame magnetic fields experienced at a sensor mount along a flight."""

    t_s: np.ndarray  # (N,)
    pos_sensor_enu: np.ndarray  # (N, 3) sensor world position [m]
    R_enu_to_body: np.ndarray  # (N, 3, 3)
    B_true_enu: np.ndarray  # (N, 3) true physical field in ENU [nT]
    B_ext_body: np.ndarray  # (N, 3) rotated true field in body frame [nT]
    B_dot_ext_body: np.ndarray  # (N, 3) time derivative d(B_ext_body)/dt [nT/s]
    B_perm_body: np.ndarray  # (N, 3) permanent interference [nT]
    B_ind_body: np.ndarray  # (N, 3) induced interference [nT]
    B_eddy_body: np.ndarray  # (N, 3) eddy-current interference [nT]
    B_esc_body: np.ndarray  # (N, 3) ESC/motor current interference [nT]
    B_body_total: np.ndarray  # (N, 3) total body-frame field at sensor [nT]
    grad_norm_nt_per_m: np.ndarray  # (N,) spatial field gradient estimate [nT/m]
    sample_rate_hz: float

    @property
    def B_interference_body(self) -> np.ndarray:
        """Total platform-generated interference in body frame [nT]."""
        return self.B_perm_body + self.B_ind_body + self.B_eddy_body + self.B_esc_body

    @property
    def B_true_scalar_nt(self) -> np.ndarray:
        """True external scalar intensity ||B_true_enu|| [nT]."""
        return np.linalg.norm(self.B_true_enu, axis=1)


class DroneSimulator:
    """Transforms true ENU fields into the drone body frame with platform interference."""

    def __init__(self, model: DroneMagneticModel | None = None) -> None:
        self.model: DroneMagneticModel = (
            model if model is not None else DroneMagneticModel.typical_uav()
        )

    def sensor_positions_enu(
        self,
        trajectory: FlightTrajectory,
        lever_arm_body_m: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute world ENU sensor trajectory applying rigid-body lever arm offset."""
        arm = (
            self.model.lever_arm_body_m
            if lever_arm_body_m is None
            else np.asarray(lever_arm_body_m, dtype=np.float64)
        )
        if arm.shape != (3,):
            raise ValueError(f"lever_arm_body_m must have shape (3,), got {arm.shape}")
        r_b2e = trajectory.R_body_to_enu  # (N, 3, 3)
        offset_enu = np.einsum("nij,j->ni", r_b2e, arm)
        return trajectory.pos_enu + offset_enu

    def sample_trajectory(
        self,
        env: MagneticEnvironment,
        trajectory: FlightTrajectory,
        *,
        lever_arm_body_m: np.ndarray | None = None,
        compute_gradient: bool = True,
        gradient_step_m: float = 0.05,
    ) -> PlatformSample:
        """Evaluate the physical field and drone perturbations along a FlightTrajectory."""
        pos_sensor = self.sensor_positions_enu(trajectory, lever_arm_body_m=lever_arm_body_m)
        r_e2b = trajectory.R_enu_to_body  # (N, 3, 3)

        b_true_enu = env.field_at(pos_sensor, t=trajectory.t_s)
        b_ext_body = np.einsum("nij,nj->ni", r_e2b, b_true_enu)
        b_dot_ext_body = np.gradient(b_ext_body, trajectory.t_s, axis=0)

        n = trajectory.n_samples
        b_perm = np.broadcast_to(self.model.permanent_nt, (n, 3)).copy()
        b_ind = b_ext_body @ self.model.induced_tensor.T
        b_eddy = b_dot_ext_body @ self.model.eddy_tensor_s.T
        b_esc = trajectory.esc_current_a[:, None] * self.model.esc_coupling_nt_per_a[None, :]

        b_body_total = b_ext_body + b_perm + b_ind + b_eddy + b_esc

        if compute_gradient:
            # Estimate vertical scalar gradient |d||B||/dz| (dominant dipole gradient)
            dz = float(gradient_step_m)
            pos_up = pos_sensor.copy()
            pos_up[:, 2] += dz
            b_up = env.total_intensity_at(pos_up, t=trajectory.t_s)
            b_now = np.linalg.norm(b_true_enu, axis=1)
            grad_norm = np.abs(b_up - b_now) / dz
        else:
            grad_norm = np.zeros(n, dtype=np.float64)

        return PlatformSample(
            t_s=trajectory.t_s.copy(),
            pos_sensor_enu=pos_sensor,
            R_enu_to_body=r_e2b,
            B_true_enu=b_true_enu,
            B_ext_body=b_ext_body,
            B_dot_ext_body=b_dot_ext_body,
            B_perm_body=b_perm,
            B_ind_body=b_ind,
            B_eddy_body=b_eddy,
            B_esc_body=b_esc,
            B_body_total=b_body_total,
            grad_norm_nt_per_m=grad_norm,
            sample_rate_hz=trajectory.sample_rate_hz,
        )


def generate_hover_yaw_trajectory(
    *,
    pos_enu: tuple[float, float, float] = (50.0, 50.0, 1.8),
    duration_s: float = 12.0,
    sample_rate_hz: float = 250.0,
    n_rotations: float = 1.0,
    base_current_a: float = 25.0,
    current_step_a: float = 0.0,
    step_window_s: tuple[float, float] | None = None,
) -> FlightTrajectory:
    """Generate a stationary 360-deg hover yaw trajectory (with optional ESC current step)."""
    n_samples = max(int(round(duration_s * sample_rate_hz)) + 1, 2)
    t_s = np.linspace(0.0, float(duration_s), n_samples, dtype=np.float64)
    pos = np.broadcast_to(np.asarray(pos_enu, dtype=np.float64), (n_samples, 3)).copy()
    roll = np.zeros(n_samples, dtype=np.float64)
    pitch = np.zeros(n_samples, dtype=np.float64)
    yaw = np.linspace(0.0, 2.0 * math.pi * float(n_rotations), n_samples, dtype=np.float64)

    current = np.full(n_samples, float(base_current_a), dtype=np.float64)
    if current_step_a != 0.0:
        t0, t1 = (
            (0.4 * duration_s, 0.7 * duration_s)
            if step_window_s is None
            else (float(step_window_s[0]), float(step_window_s[1]))
        )
        current[(t_s >= t0) & (t_s <= t1)] += float(current_step_a)

    return FlightTrajectory(
        t_s=t_s,
        pos_enu=pos,
        roll_rad=roll,
        pitch_rad=pitch,
        yaw_rad=yaw,
        esc_current_a=current,
        sample_rate_hz=float(sample_rate_hz),
        is_turning=np.ones(n_samples, dtype=bool),
    )


def generate_figure8_calibration_trajectory(
    *,
    center_xy: tuple[float, float] = (50.0, 50.0),
    radius_m: float = 8.0,
    altitude_m: float = 2.0,
    duration_s: float = 20.0,
    sample_rate_hz: float = 250.0,
    roll_amp_deg: float = 12.0,
    pitch_amp_deg: float = 10.0,
    base_current_a: float = 25.0,
) -> FlightTrajectory:
    """Generate a 3D maneuvering figure-8 flight for in-flight OPM->Fluxgate calibration."""
    n_samples = max(int(round(duration_s * sample_rate_hz)) + 1, 2)
    t_s = np.linspace(0.0, float(duration_s), n_samples, dtype=np.float64)
    omega = 2.0 * math.pi / float(duration_s)

    cx, cy = float(center_xy[0]), float(center_xy[1])
    x = cx + radius_m * np.sin(omega * t_s)
    y = cy + 0.5 * radius_m * np.sin(2.0 * omega * t_s)
    z = float(altitude_m) + 0.4 * np.sin(3.0 * omega * t_s)
    pos = np.column_stack((x, y, z))

    vx = np.gradient(x, t_s)
    vy = np.gradient(y, t_s)
    yaw = np.unwrap(np.arctan2(vy, vx))
    roll = math.radians(roll_amp_deg) * np.sin(2.0 * omega * t_s)
    pitch = math.radians(pitch_amp_deg) * np.cos(3.0 * omega * t_s)

    accel = np.gradient(np.gradient(pos, t_s, axis=0), t_s, axis=0)
    a_mag = np.linalg.norm(accel, axis=1)
    current = float(base_current_a) + 3.5 * a_mag

    return FlightTrajectory(
        t_s=t_s,
        pos_enu=pos,
        roll_rad=roll,
        pitch_rad=pitch,
        yaw_rad=yaw,
        esc_current_a=current,
        sample_rate_hz=float(sample_rate_hz),
        is_turning=np.ones(n_samples, dtype=bool),
    )


def generate_lawnmower_trajectory(
    *,
    x_bounds: tuple[float, float] = (0.0, DEFAULT_FIELD_SIZE_M[0]),
    y_bounds: tuple[float, float] = (0.0, DEFAULT_FIELD_SIZE_M[1]),
    line_spacing_m: float = 1.0,
    altitude_m: float = 1.8,
    speed_mps: float = 1.5,
    sample_rate_hz: float = 250.0,
    agl_jitter_std_m: float = 0.15,
    line_tilt_deg: float = 5.0,
    turn_tilt_deg: float = 15.0,
    base_current_a: float = 25.0,
    accel_current_gain_a_per_mps2: float = 4.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> FlightTrajectory:
    """Generate a realistic lawn-mower drone survey trajectory (Section 3 operational specs).

    Default specs:
        - 1 m line spacing, 1.5 m/s cruise speed, 250 Hz sampling
        - Band-limited AGL jitter sigma_z = 0.15 m
        - Roll/pitch +/- 5 deg on survey lines, +/- 15 deg in U-turns
        - ESC current I(t) coupled to hover thrust + acceleration
    """
    if line_spacing_m <= 0.0:
        raise ValueError(f"line_spacing_m must be positive, got {line_spacing_m}")
    if speed_mps <= 0.0:
        raise ValueError(f"speed_mps must be positive, got {speed_mps}")
    if sample_rate_hz <= 0.0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    generator = rng if rng is not None else np.random.default_rng(seed)

    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    n_lines = max(int(math.floor((x1 - x0) / line_spacing_m)) + 1, 2)
    x_lines = np.linspace(x0, x0 + (n_lines - 1) * line_spacing_m, n_lines, dtype=np.float64)

    dt = 1.0 / float(sample_rate_hz)
    ds = float(speed_mps) * dt
    line_len = max(y1 - y0, 1.0)
    n_per_line = max(int(round(line_len / ds)), 2)

    turn_radius = 0.5 * line_spacing_m
    turn_arc = math.pi * turn_radius
    # Slow down slightly through tight U-turns (min 0.8 s turn duration)
    n_per_turn = max(int(round(max(turn_arc / (0.6 * speed_mps), 0.8) / dt)), 4)

    xs_parts: list[np.ndarray] = []
    ys_parts: list[np.ndarray] = []
    turn_parts: list[np.ndarray] = []

    for idx, x_line in enumerate(x_lines):
        going_north = (idx % 2 == 0)
        y_start, y_end = (y0, y1) if going_north else (y1, y0)
        ys_seg = np.linspace(y_start, y_end, n_per_line, endpoint=(idx == n_lines - 1))
        xs_seg = np.full(ys_seg.shape, x_line, dtype=np.float64)
        xs_parts.append(xs_seg)
        ys_parts.append(ys_seg)
        turn_parts.append(np.zeros(ys_seg.shape, dtype=bool))

        if idx < n_lines - 1:
            x_center = 0.5 * (x_line + x_lines[idx + 1])
            y_center = y_end
            if going_north:
                angles = np.linspace(math.pi, 0.0, n_per_turn, endpoint=False)
            else:
                angles = np.linspace(math.pi, 2.0 * math.pi, n_per_turn, endpoint=False)
            xs_parts.append(x_center + turn_radius * np.cos(angles))
            ys_parts.append(y_center + turn_radius * np.sin(angles))
            turn_parts.append(np.ones(n_per_turn, dtype=bool))

    x_all = np.concatenate(xs_parts)
    y_all = np.concatenate(ys_parts)
    is_turning = np.concatenate(turn_parts)
    n_total = len(x_all)
    t_s = np.arange(n_total, dtype=np.float64) * dt

    # Smooth band-limited AGL jitter (~0.5 Hz bandwidth) with exact target std
    if agl_jitter_std_m > 0.0:
        raw_z = generator.standard_normal(n_total)
        sigma_samples = max(0.35 * sample_rate_hz, 1.0)
        z_smooth = gaussian_filter1d(raw_z, sigma=sigma_samples, mode="reflect")
        z_smooth -= float(np.mean(z_smooth))
        z_std = float(np.std(z_smooth))
        z_jitter = z_smooth * (agl_jitter_std_m / z_std) if z_std > 0.0 else np.zeros(n_total)
    else:
        z_jitter = np.zeros(n_total, dtype=np.float64)
    z_all = np.maximum(float(altitude_m) + z_jitter, 0.05)

    pos = np.column_stack((x_all, y_all, z_all))

    # Heading / yaw from horizontal velocity (smoothed slightly at segment joins)
    vx = np.gradient(x_all, t_s)
    vy = np.gradient(y_all, t_s)
    yaw = np.unwrap(np.arctan2(vy, vx))
    yaw = gaussian_filter1d(yaw, sigma=max(0.08 * sample_rate_hz, 1.0), mode="nearest")

    # Roll & pitch dynamics: +/- line_tilt_deg on lines, +/- turn_tilt_deg in turns
    sigma_att = max(0.25 * sample_rate_hz, 1.0)
    raw_roll = gaussian_filter1d(generator.standard_normal(n_total), sigma=sigma_att, mode="reflect")
    raw_pitch = gaussian_filter1d(generator.standard_normal(n_total), sigma=sigma_att, mode="reflect")
    raw_roll /= max(float(np.max(np.abs(raw_roll))), 1e-9)
    raw_pitch /= max(float(np.max(np.abs(raw_pitch))), 1e-9)

    turn_weight = gaussian_filter1d(
        is_turning.astype(np.float64), sigma=max(0.12 * sample_rate_hz, 1.0), mode="nearest"
    )
    yaw_rate = np.gradient(yaw, t_s)
    turn_sign = np.tanh(yaw_rate)

    roll_rad = (
        math.radians(line_tilt_deg) * raw_roll * (1.0 - turn_weight)
        + math.radians(turn_tilt_deg) * turn_sign * turn_weight
    )
    pitch_rad = (
        math.radians(line_tilt_deg) * raw_pitch * (1.0 - turn_weight)
        + 0.5 * math.radians(turn_tilt_deg) * raw_pitch * turn_weight
    )

    # ESC motor current I(t) coupled to acceleration & vertical thrust
    accel = np.gradient(np.gradient(pos, t_s, axis=0), t_s, axis=0)
    a_horiz = np.hypot(accel[:, 0], accel[:, 1])
    a_up = np.maximum(accel[:, 2], 0.0)
    esc_current = (
        float(base_current_a)
        + float(accel_current_gain_a_per_mps2) * (a_horiz + 1.5 * a_up)
        + 0.25 * generator.standard_normal(n_total)
    )
    esc_current = np.maximum(esc_current, 1.0)

    return FlightTrajectory(
        t_s=t_s,
        pos_enu=pos,
        roll_rad=roll_rad,
        pitch_rad=pitch_rad,
        yaw_rad=yaw,
        esc_current_a=esc_current,
        sample_rate_hz=float(sample_rate_hz),
        is_turning=is_turning,
    )
