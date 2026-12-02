"""Core continuous 3D+time magnetic field abstractions in ENU coordinates.

Strict layer separation: this module computes pure physical magnetic fields in ENU
(nT) and never imports plotting libraries, drone mechanics, or sensor noise models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .constants import AXIS_E, AXIS_N, AXIS_U, DEFAULT_FIELD_SIZE_M


def validate_positions(pos_enu: np.ndarray) -> np.ndarray:
    """Validate and coerce ENU query coordinates to float64 array of shape (N, 3)."""
    pos = np.asarray(pos_enu, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(
            f"pos_enu must have shape (N, 3) in ENU meters, got {pos.shape}"
        )
    return pos


@dataclass(frozen=True)
class PlaneSample:
    """Result of sampling a MagneticEnvironment on a horizontal z-plane."""

    X: np.ndarray  # East coordinates [m], shape (ny, nx)
    Y: np.ndarray  # North coordinates [m], shape (ny, nx)
    z: float  # Altitude [m] in ENU (+Up)
    t: float  # Sample timestamp [s]
    B_vec: np.ndarray  # Magnetic vector [B_E, B_N, B_U] [nT], shape (ny, nx, 3)
    B_mag: np.ndarray  # Total scalar intensity ||B|| [nT], shape (ny, nx)

    @property
    def B_E(self) -> np.ndarray:
        return self.B_vec[..., AXIS_E]

    @property
    def B_N(self) -> np.ndarray:
        return self.B_vec[..., AXIS_N]

    @property
    def B_U(self) -> np.ndarray:
        return self.B_vec[..., AXIS_U]


class FieldSource(ABC):
    """Abstract base class for any additive physical magnetic field source in ENU."""

    def __init__(self, name: str | None = None, enabled: bool = True) -> None:
        self.name: str = name if name is not None else self.__class__.__name__
        self.enabled: bool = bool(enabled)

    @abstractmethod
    def field_at(
        self, pos_enu: np.ndarray, t: float | np.ndarray = 0.0
    ) -> np.ndarray:
        """Evaluate the 3D ENU magnetic field at positions ``pos_enu`` and time ``t``.

        Args:
            pos_enu: Query coordinates in meters (ENU), shape (N, 3).
            t: Simulation time in seconds (scalar float or 1D array of shape (N,)).

        Returns:
            Magnetic flux density [B_E, B_N, B_U] in nT, shape (N, 3), dtype float64.
        """


class MagneticEnvironment:
    """Continuous 3D+time magnetic world aggregating additive FieldSource objects.

    Vector-first summation rule:
        Every enabled source contributes a 3D ENU vector [B_E, B_N, B_U] in nT.
        Scalar intensity ||B|| is computed only after summing all 3D vectors.
    """

    def __init__(
        self,
        bounds_m: tuple[float, float] = DEFAULT_FIELD_SIZE_M,
        sources: Sequence[FieldSource] | None = None,
    ) -> None:
        lx, ly = float(bounds_m[0]), float(bounds_m[1])
        if lx <= 0.0 or ly <= 0.0:
            raise ValueError(f"bounds_m must be strictly positive, got {bounds_m}")
        self._bounds_m: tuple[float, float] = (lx, ly)
        self._sources: list[FieldSource] = []
        if sources is not None:
            for src in sources:
                self.add_source(src)

    @property
    def bounds_m(self) -> tuple[float, float]:
        """Horizontal domain size (Lx, Ly) in meters: x in [0, Lx], y in [0, Ly]."""
        return self._bounds_m

    @property
    def sources(self) -> tuple[FieldSource, ...]:
        """Immutable view of registered field sources."""
        return tuple(self._sources)

    def add_source(self, source: FieldSource) -> MagneticEnvironment:
        """Register an additive FieldSource and return self for chaining."""
        if not isinstance(source, FieldSource):
            raise TypeError(
                f"Expected a FieldSource instance, got {type(source).__name__}"
            )
        self._sources.append(source)
        return self

    def remove_source(self, name: str) -> FieldSource:
        """Remove and return the first source matching ``name``."""
        for idx, src in enumerate(self._sources):
            if src.name == name:
                return self._sources.pop(idx)
        raise KeyError(f"No FieldSource named {name!r} in environment")

    def get_source(self, name: str) -> FieldSource:
        """Return the first registered source matching ``name``."""
        for src in self._sources:
            if src.name == name:
                return src
        raise KeyError(f"No FieldSource named {name!r} in environment")

    def field_at(
        self, pos_enu: np.ndarray, t: float | np.ndarray = 0.0
    ) -> np.ndarray:
        """Compute total 3D magnetic field [B_E, B_N, B_U] (nT) at pos_enu and t."""
        pos = validate_positions(pos_enu)
        n_pts = pos.shape[0]
        total: np.ndarray | None = None

        for src in self._sources:
            if not src.enabled:
                continue
            contribution = src.field_at(pos, t)
            if contribution.shape != (n_pts, 3):
                raise ValueError(
                    f"Source {src.name!r} returned shape {contribution.shape}, "
                    f"expected {(n_pts, 3)}"
                )
            if total is None:
                total = np.array(contribution, dtype=np.float64, copy=True)
            else:
                total += contribution

        if total is None:
            return np.zeros((n_pts, 3), dtype=np.float64)
        return total

    def total_intensity_at(
        self, pos_enu: np.ndarray, t: float | np.ndarray = 0.0
    ) -> np.ndarray:
        """Compute scalar magnetic field magnitude ||B(pos, t)|| in nT.

        Always sums 3D ENU vectors first and takes the Euclidean norm at the end.
        """
        b_vec = self.field_at(pos_enu, t=t)
        return np.linalg.norm(b_vec, axis=1)

    def sample_plane(
        self,
        z: float,
        step: float = 0.5,
        x_bounds: tuple[float, float] | None = None,
        y_bounds: tuple[float, float] | None = None,
        nx: int | None = None,
        ny: int | None = None,
        t: float = 0.0,
    ) -> PlaneSample:
        """Sample the magnetic field across a regular horizontal plane at altitude z.

        Args:
            z: Altitude in ENU meters (e.g., 1.0 for 1 m AGL).
            step: Grid spacing in meters (used when nx / ny are not explicitly set).
            x_bounds: Optional (x_min, x_max) in meters; defaults to (0, bounds_m[0]).
            y_bounds: Optional (y_min, y_max) in meters; defaults to (0, bounds_m[1]).
            nx: Optional explicit sample count along East (+x).
            ny: Optional explicit sample count along North (+y).
            t: Simulation time in seconds.

        Returns:
            PlaneSample containing meshgrids X, Y, vector field B_vec, and norm B_mag.
        """
        x0, x1 = (0.0, self._bounds_m[0]) if x_bounds is None else (float(x_bounds[0]), float(x_bounds[1]))
        y0, y1 = (0.0, self._bounds_m[1]) if y_bounds is None else (float(y_bounds[0]), float(y_bounds[1]))

        if nx is None:
            if step <= 0.0:
                raise ValueError(f"step must be positive, got {step}")
            nx = int(round((x1 - x0) / step)) + 1
        if ny is None:
            if step <= 0.0:
                raise ValueError(f"step must be positive, got {step}")
            ny = int(round((y1 - y0) / step)) + 1
        if nx < 2 or ny < 2:
            raise ValueError(f"Grid dimensions must be >= 2, got nx={nx}, ny={ny}")

        xs = np.linspace(x0, x1, nx, dtype=np.float64)
        ys = np.linspace(y0, y1, ny, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys, indexing="xy")

        n_pts = ny * nx
        pos = np.empty((n_pts, 3), dtype=np.float64)
        pos[:, AXIS_E] = X.ravel()
        pos[:, AXIS_N] = Y.ravel()
        pos[:, AXIS_U] = float(z)

        b_flat = self.field_at(pos, t=t)
        b_vec = b_flat.reshape(ny, nx, 3)
        b_mag = np.linalg.norm(b_vec, axis=-1)

        return PlaneSample(
            X=X,
            Y=Y,
            z=float(z),
            t=float(t),
            B_vec=b_vec,
            B_mag=b_mag,
        )
