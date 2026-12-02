"""Physical constants, ENU coordinate conventions, and geomagnetic site presets.

Coordinate system (ENU):
    - East  = +x (m), default field [0, 100] m
    - North = +y (m), default field [0, 100] m
    - Up    = +z (m), flat ground at z = 0; buried targets z <= 0, drone z > 0

Units:
    - Length: meters (m)
    - Time: seconds (s)
    - Magnetic field: nanoteslas (nT)
    - Magnetic dipole moment: A*m^2
    - Angles: radians internally (degrees at preset/human boundaries)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import numpy as np

# ENU axis indices
AXIS_E: Final[int] = 0
AXIS_N: Final[int] = 1
AXIS_U: Final[int] = 2
ENU_AXES: Final[tuple[str, str, str]] = ("E", "N", "U")

# Default flat testbed geometries (Lx, Ly) in meters
DEFAULT_FIELD_SIZE_M: Final[tuple[float, float]] = (100.0, 100.0)
SOCCER_PITCH_SIZE_M: Final[tuple[float, float]] = (105.0, 68.0)
GROUND_Z_M: Final[float] = 0.0

# Fundamental electromagnetic constants
MU_0: Final[float] = 4.0e-7 * math.pi  # Vacuum permeability [T*m/A]
TESLA_TO_NT: Final[float] = 1.0e9
NT_TO_TESLA: Final[float] = 1.0e-9
# mu_0 / (4 * pi) = 1e-7 T*m/A = 100 nT*m/A
MU_0_OVER_4PI_NT: Final[float] = 100.0
# Numerical regularization clamp for dipole singularity (Phase 2)
DIPOLE_MIN_RADIUS_M: Final[float] = 1.0e-3

# Standardized processed field .npz contract keys
FIELD_NPZ_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "X",
    "Y",
    "B_bg_anomaly",
    "B0_vec",
    "noise_residual",
    "grid_step_m",
)


@dataclass(frozen=True)
class EarthFieldPreset:
    """Reference site metadata and analytical (F, I, D) fallback values."""

    name: str
    description: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    year: float
    intensity_nt: float  # Total intensity F [nT]
    inclination_deg: float  # Dip angle I [deg], positive downward
    declination_deg: float  # Declination D [deg], positive East of true North


EARTH_PRESETS: Final[dict[str, EarthFieldPreset]] = {
    "paris_saclay": EarthFieldPreset(
        name="paris_saclay",
        description="Europe / Paris-Saclay, France (Hackathon baseline)",
        lat_deg=48.711,
        lon_deg=2.207,
        alt_m=160.0,
        year=2026.92,
        intensity_nt=48_100.0,
        inclination_deg=64.2,
        declination_deg=1.8,
    ),
    "pawnee_ok": EarthFieldPreset(
        name="pawnee_ok",
        description="Pawnee Site 2, Oklahoma, USA (OSU / SPH seeded minefield)",
        lat_deg=36.338,
        lon_deg=-96.804,
        alt_m=270.0,
        year=2023.5,
        intensity_nt=50_200.0,
        inclination_deg=64.5,
        declination_deg=2.8,
    ),
}

_PRESET_ALIASES: Final[dict[str, str]] = {
    "paris": "paris_saclay",
    "europe": "paris_saclay",
    "pawnee": "pawnee_ok",
    "oklahoma": "pawnee_ok",
}


def get_earth_preset(name: str) -> EarthFieldPreset:
    """Look up an EarthFieldPreset by canonical name or common alias."""
    key = name.strip().lower().replace("-", "_")
    canonical = _PRESET_ALIASES.get(key, key)
    if canonical not in EARTH_PRESETS:
        valid = ", ".join(sorted(EARTH_PRESETS))
        raise KeyError(f"Unknown Earth field preset {name!r}. Valid presets: {valid}")
    return EARTH_PRESETS[canonical]


def fid_to_enu(
    intensity_nt: float,
    inclination_deg: float,
    declination_deg: float,
) -> np.ndarray:
    """Convert geomagnetic (F, I, D) to an ENU vector [B_E, B_N, B_U] in nT.

    Args:
        intensity_nt: Total field magnitude F >= 0 in nT.
        inclination_deg: Dip angle I in degrees (positive downward).
        declination_deg: Declination D in degrees (positive East of North).

    Returns:
        Array of shape (3,) with dtype float64: [B_E, B_N, B_U] in nT.
    """
    if intensity_nt < 0.0:
        raise ValueError(f"intensity_nt must be non-negative, got {intensity_nt}")
    inc_rad = math.radians(inclination_deg)
    dec_rad = math.radians(declination_deg)
    horizontal = intensity_nt * math.cos(inc_rad)
    b_east = horizontal * math.sin(dec_rad)
    b_north = horizontal * math.cos(dec_rad)
    b_up = -intensity_nt * math.sin(inc_rad)
    return np.array([b_east, b_north, b_up], dtype=np.float64)


def enu_to_fid(b_enu: np.ndarray) -> tuple[float, float, float]:
    """Convert an ENU magnetic vector [B_E, B_N, B_U] (nT) to (F, I_deg, D_deg)."""
    vec = np.asarray(b_enu, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError(f"Expected ENU vector of shape (3,), got {vec.shape}")
    intensity_nt = float(np.linalg.norm(vec))
    horizontal = float(math.hypot(vec[AXIS_E], vec[AXIS_N]))
    inclination_deg = math.degrees(math.atan2(-vec[AXIS_U], horizontal))
    declination_deg = math.degrees(math.atan2(vec[AXIS_E], vec[AXIS_N]))
    return intensity_nt, inclination_deg, declination_deg
