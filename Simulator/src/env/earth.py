"""Earth geomagnetic field sources in ENU coordinates (Phase 1).

Provides:
    - UniformEarthField: constant ambient main field B0_vec (IGRF-14 via ppigrf
      with analytical (F, I, D) fallback).
    - BackgroundFieldSource: toggleable spatially varying geological background
      (synthetic smoothed Gaussian random field or interpolated .npz map).
    - DiurnalDriftSource: toggleable smooth temporal geomagnetic variation.

Strict layer separation: zero matplotlib or plotting imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from .constants import (
    AXIS_E,
    AXIS_N,
    DEFAULT_FIELD_SIZE_M,
    EarthFieldPreset,
    enu_to_fid,
    fid_to_enu,
    get_earth_preset,
)
from .world import FieldSource, validate_positions


def _decimal_year_to_datetime(year: float | datetime) -> datetime:
    """Convert a decimal year (e.g. 2026.92) or datetime to a naive UTC datetime."""
    if isinstance(year, datetime):
        return year
    yr_int = int(math.floor(year))
    frac = float(year) - yr_int
    start = datetime(yr_int, 1, 1)
    next_start = datetime(yr_int + 1, 1, 1)
    return start + timedelta(seconds=frac * (next_start - start).total_seconds())


def _normalize_unit_vector(vec: np.ndarray, name: str = "vector") -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"{name} must be finite with positive norm, got {arr}")
    return arr / norm


class UniformEarthField(FieldSource):
    """Constant ambient main geomagnetic field B0_vec [B_E, B_N, B_U] in nT.

    Over a 100 x 100 m survey area, the core IGRF field varies by < 0.5 nT, so
    computing a single fixed ENU vector at field center is physically exact and
    gives a shared ambient direction b0_hat for induced magnetization and scalar
    anomaly projections.
    """

    def __init__(
        self,
        b0_vec: np.ndarray,
        *,
        source_model: str = "vector",
        metadata: dict[str, Any] | None = None,
        name: str = "uniform_earth",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        vec = np.asarray(b0_vec, dtype=np.float64)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"b0_vec must be a finite (3,) ENU vector, got {b0_vec!r}")
        mag = float(np.linalg.norm(vec))
        if mag <= 0.0:
            raise ValueError("b0_vec must have non-zero magnitude")

        self._b0_vec: np.ndarray = vec.copy()
        self._b0_mag: float = mag
        self._b0_hat: np.ndarray = self._b0_vec / self._b0_mag
        _, inc_deg, dec_deg = enu_to_fid(self._b0_vec)
        self._inclination_deg: float = inc_deg
        self._declination_deg: float = dec_deg
        self.source_model: str = source_model
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    @property
    def B0_vec(self) -> np.ndarray:
        """Ambient Earth magnetic field vector [B_E, B_N, B_U] in nT."""
        return self._b0_vec.copy()

    @property
    def B0_mag(self) -> float:
        """Total scalar ambient intensity ||B0|| in nT."""
        return self._b0_mag

    @property
    def b0_hat(self) -> np.ndarray:
        """Unit vector along B0_vec in ENU."""
        return self._b0_hat.copy()

    @property
    def inclination_deg(self) -> float:
        """Geomagnetic inclination (dip angle) in degrees, positive downward."""
        return self._inclination_deg

    @property
    def declination_deg(self) -> float:
        """Geomagnetic declination in degrees, positive East of true North."""
        return self._declination_deg

    @classmethod
    def from_vector(
        cls,
        b0_vec: np.ndarray,
        *,
        name: str = "uniform_earth",
        enabled: bool = True,
    ) -> UniformEarthField:
        """Build a UniformEarthField directly from an ENU vector in nT."""
        return cls(b0_vec=b0_vec, source_model="vector", name=name, enabled=enabled)

    @classmethod
    def from_fid(
        cls,
        intensity_nt: float,
        inclination_deg: float,
        declination_deg: float,
        *,
        metadata: dict[str, Any] | None = None,
        name: str = "uniform_earth",
        enabled: bool = True,
    ) -> UniformEarthField:
        """Build a UniformEarthField analytically from (F [nT], I [deg], D [deg])."""
        b0_vec = fid_to_enu(intensity_nt, inclination_deg, declination_deg)
        return cls(
            b0_vec=b0_vec,
            source_model="analytical-fid",
            metadata=metadata,
            name=name,
            enabled=enabled,
        )

    @classmethod
    def from_igrf(
        cls,
        lat_deg: float,
        lon_deg: float,
        alt_m: float = 0.0,
        year: float | datetime = 2026.92,
        *,
        fallback_fid: tuple[float, float, float] | None = None,
        use_igrf: bool = True,
        metadata: dict[str, Any] | None = None,
        name: str = "uniform_earth",
        enabled: bool = True,
    ) -> UniformEarthField:
        """Compute B0_vec via IGRF-14 (ppigrf) with analytical (F, I, D) fallback.

        Args:
            lat_deg: Geodetic latitude in degrees North.
            lon_deg: Geodetic longitude in degrees East.
            alt_m: Altitude above sea level in meters.
            year: Decimal year (e.g. 2026.92) or datetime.
            fallback_fid: Optional (F_nT, I_deg, D_deg) used if ppigrf is
                unavailable or use_igrf=False.
            use_igrf: When True, attempts ppigrf.igrf before falling back.
        """
        meta: dict[str, Any] = {
            "lat_deg": float(lat_deg),
            "lon_deg": float(lon_deg),
            "alt_m": float(alt_m),
            "year": year.isoformat() if isinstance(year, datetime) else float(year),
        }
        if metadata:
            meta.update(metadata)

        if use_igrf:
            try:
                import ppigrf  # type: ignore[import-not-found]

                dt = _decimal_year_to_datetime(year)
                be, bn, bu = ppigrf.igrf(
                    float(lon_deg),
                    float(lat_deg),
                    float(alt_m) / 1000.0,
                    dt,
                )
                b0_vec = np.array(
                    [
                        float(np.asarray(be).ravel()[0]),
                        float(np.asarray(bn).ravel()[0]),
                        float(np.asarray(bu).ravel()[0]),
                    ],
                    dtype=np.float64,
                )
                if np.all(np.isfinite(b0_vec)) and np.linalg.norm(b0_vec) > 0.0:
                    return cls(
                        b0_vec=b0_vec,
                        source_model="igrf-14",
                        metadata=meta,
                        name=name,
                        enabled=enabled,
                    )
            except ImportError:
                pass
            except Exception:
                if fallback_fid is None:
                    raise

        if fallback_fid is None:
            raise RuntimeError(
                "ppigrf is not installed and no fallback_fid=(F, I, D) was provided. "
                "Install ppigrf or supply fallback_fid / use UniformEarthField.from_preset()."
            )

        return cls.from_fid(
            intensity_nt=fallback_fid[0],
            inclination_deg=fallback_fid[1],
            declination_deg=fallback_fid[2],
            metadata=meta,
            name=name,
            enabled=enabled,
        )

    @classmethod
    def from_preset(
        cls,
        preset_name: str = "paris_saclay",
        *,
        use_igrf: bool = True,
        name: str = "uniform_earth",
        enabled: bool = True,
    ) -> UniformEarthField:
        """Build a UniformEarthField from a named site preset (e.g. 'paris_saclay')."""
        preset: EarthFieldPreset = get_earth_preset(preset_name)
        return cls.from_igrf(
            lat_deg=preset.lat_deg,
            lon_deg=preset.lon_deg,
            alt_m=preset.alt_m,
            year=preset.year,
            fallback_fid=(
                preset.intensity_nt,
                preset.inclination_deg,
                preset.declination_deg,
            ),
            use_igrf=use_igrf,
            metadata={"preset": preset.name, "description": preset.description},
            name=name,
            enabled=enabled,
        )

    def field_at(self, pos_enu: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Return constant B0_vec for every query position in ENU."""
        pos = validate_positions(pos_enu)
        out = np.empty((pos.shape[0], 3), dtype=np.float64)
        out[:] = self._b0_vec
        return out


class BackgroundFieldSource(FieldSource):
    """Spatially varying geological background magnetic anomaly B_bg(x, y) in ENU.

    Interpolates either a synthetic smoothed Gaussian random field or an external
    processed .npz map (e.g. USGS drone survey) at arbitrary (x, y, z) queries.
    Supports both full 3-component ENU anomaly grids (ny, nx, 3) and scalar
    anomaly grids (ny, nx) projected onto b0_hat.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        B_bg_anomaly: np.ndarray,
        *,
        B0_vec: np.ndarray | None = None,
        bounds_mode: Literal["clamp", "zero"] = "clamp",
        name: str = "background_geology",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        if bounds_mode not in ("clamp", "zero"):
            raise ValueError(f"bounds_mode must be 'clamp' or 'zero', got {bounds_mode!r}")

        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(Y, dtype=np.float64)
        if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape != y_arr.shape:
            raise ValueError(
                f"X and Y must be 2D meshgrids of identical shape, got {x_arr.shape} and {y_arr.shape}"
            )
        ny, nx = x_arr.shape
        if ny < 2 or nx < 2:
            raise ValueError(f"Background grid must be at least 2x2, got {(ny, nx)}")

        xs = x_arr[0, :].copy()
        ys = y_arr[:, 0].copy()
        if not (np.all(np.diff(xs) > 0.0) and np.all(np.diff(ys) > 0.0)):
            raise ValueError("X and Y axes must be strictly increasing along columns/rows")
        if not (np.allclose(x_arr, xs[None, :]) and np.allclose(y_arr, ys[:, None])):
            raise ValueError("X and Y must form a rectilinear indexing='xy' meshgrid")

        bg_raw = np.asarray(B_bg_anomaly, dtype=np.float64)
        if not np.all(np.isfinite(bg_raw)):
            raise ValueError("B_bg_anomaly must not contain NaN or Inf values")

        if bg_raw.shape == (ny, nx, 3):
            bg_vec = np.ascontiguousarray(bg_raw, dtype=np.float64)
        elif bg_raw.shape == (ny, nx):
            if B0_vec is None:
                raise ValueError(
                    "B0_vec is required to project a 2D scalar B_bg_anomaly into 3D ENU"
                )
            b0_hat = _normalize_unit_vector(B0_vec, name="B0_vec")
            bg_vec = np.ascontiguousarray(bg_raw[..., None] * b0_hat[None, None, :])
        else:
            raise ValueError(
                f"B_bg_anomaly must have shape {(ny, nx, 3)} or {(ny, nx)}, got {bg_raw.shape}"
            )

        self._X: np.ndarray = x_arr
        self._Y: np.ndarray = y_arr
        self._xs: np.ndarray = xs
        self._ys: np.ndarray = ys
        self._bg_grid: np.ndarray = bg_vec  # shape (ny, nx, 3)
        self._bounds_mode: Literal["clamp", "zero"] = bounds_mode

        # Fast-path detection for uniform regular grids
        dxs = np.diff(xs)
        dys = np.diff(ys)
        self._is_uniform: bool = bool(
            np.allclose(dxs, dxs[0], rtol=1e-6, atol=1e-9)
            and np.allclose(dys, dys[0], rtol=1e-6, atol=1e-9)
        )
        self._x0: float = float(xs[0])
        self._y0: float = float(ys[0])
        self._x1: float = float(xs[-1])
        self._y1: float = float(ys[-1])
        self._inv_dx: float = 1.0 / float(dxs[0])
        self._inv_dy: float = 1.0 / float(dys[0])
        self._nx: int = nx
        self._ny: int = ny

        self._rgi: RegularGridInterpolator | None = None
        if not self._is_uniform:
            self._rgi = RegularGridInterpolator(
                (self._ys, self._xs),
                self._bg_grid,
                method="linear",
                bounds_error=False,
                fill_value=0.0 if bounds_mode == "zero" else None,
            )

    @property
    def X(self) -> np.ndarray:
        return self._X

    @property
    def Y(self) -> np.ndarray:
        return self._Y

    @property
    def B_bg_grid(self) -> np.ndarray:
        """Underlying 3D ENU background grid of shape (ny, nx, 3) in nT."""
        return self._bg_grid

    @classmethod
    def from_grid(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        B_bg_anomaly: np.ndarray,
        *,
        B0_vec: np.ndarray | None = None,
        bounds_mode: Literal["clamp", "zero"] = "clamp",
        name: str = "background_geology",
        enabled: bool = True,
    ) -> BackgroundFieldSource:
        """Create a BackgroundFieldSource from precomputed grid arrays."""
        return cls(
            X=X,
            Y=Y,
            B_bg_anomaly=B_bg_anomaly,
            B0_vec=B0_vec,
            bounds_mode=bounds_mode,
            name=name,
            enabled=enabled,
        )

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        bounds_mode: Literal["clamp", "zero"] = "clamp",
        name: str = "background_geology",
        enabled: bool = True,
    ) -> BackgroundFieldSource:
        """Load a BackgroundFieldSource directly from a standardized field .npz file."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                X=data["X"],
                Y=data["Y"],
                B_bg_anomaly=data["B_bg_anomaly"],
                B0_vec=data["B0_vec"] if "B0_vec" in data else None,
                bounds_mode=bounds_mode,
                name=name,
                enabled=enabled,
            )

    @classmethod
    def synthetic(
        cls,
        *,
        x_bounds: tuple[float, float] = (0.0, DEFAULT_FIELD_SIZE_M[0]),
        y_bounds: tuple[float, float] = (0.0, DEFAULT_FIELD_SIZE_M[1]),
        step: float = 0.5,
        std_nt: float = 15.0,
        corr_length_m: float = 8.0,
        b0_vec: np.ndarray | None = None,
        vector_mode: Literal["anisotropic", "projected", "isotropic"] = "anisotropic",
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        bounds_mode: Literal["clamp", "zero"] = "clamp",
        name: str = "background_geology",
        enabled: bool = True,
    ) -> BackgroundFieldSource:
        """Generate a reproducible smoothed Gaussian random geological background.

        Args:
            x_bounds: (x_min, x_max) East domain in meters.
            y_bounds: (y_min, y_max) North domain in meters.
            step: Grid resolution in meters.
            std_nt: Target RMS anomaly magnitude in nT.
            corr_length_m: Spatial Gaussian smoothing length sigma in meters.
            b0_vec: Ambient Earth field vector (used for induced alignment).
            vector_mode:
                - 'anisotropic': dominant smooth component along b0_hat plus
                  weaker smooth transverse crustal components (default).
                - 'projected': strictly scalar anomaly projected along b0_hat.
                - 'isotropic': three independent smooth ENU components.
            rng: Explicit np.random.Generator for reproducibility.
            seed: Optional integer seed used only when rng is None.
        """
        if step <= 0.0:
            raise ValueError(f"step must be positive, got {step}")
        if std_nt < 0.0:
            raise ValueError(f"std_nt must be non-negative, got {std_nt}")
        if corr_length_m <= 0.0:
            raise ValueError(f"corr_length_m must be positive, got {corr_length_m}")

        generator = rng if rng is not None else np.random.default_rng(seed)

        nx = int(round((x_bounds[1] - x_bounds[0]) / step)) + 1
        ny = int(round((y_bounds[1] - y_bounds[0]) / step)) + 1
        xs = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float64)
        ys = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys, indexing="xy")

        sigma_px = corr_length_m / step

        def _smooth_unit_field() -> np.ndarray:
            raw = generator.standard_normal((ny, nx))
            smooth = gaussian_filter(raw, sigma=sigma_px, mode="reflect")
            smooth -= float(np.mean(smooth))
            rms = float(np.std(smooth))
            return smooth / rms if rms > 0.0 else np.zeros((ny, nx), dtype=np.float64)

        if vector_mode == "isotropic" or b0_vec is None:
            comps = np.stack([_smooth_unit_field() for _ in range(3)], axis=-1)
            # Scale so vector norm RMS matches std_nt
            bg_vec = comps * (std_nt / math.sqrt(3.0))
        else:
            b0_hat = _normalize_unit_vector(b0_vec, name="b0_vec")
            if vector_mode == "projected":
                bg_vec = (_smooth_unit_field() * std_nt)[..., None] * b0_hat[None, None, :]
            elif vector_mode == "anisotropic":
                # Construct orthonormal basis (b0_hat, u1, u2)
                ref = np.array([1.0, 0.0, 0.0]) if abs(b0_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u1 = np.cross(b0_hat, ref)
                u1 /= np.linalg.norm(u1)
                u2 = np.cross(b0_hat, u1)
                # 85% variance parallel to B0 (induced), 15% split across transverse axes
                c_par = _smooth_unit_field() * (std_nt * math.sqrt(0.85))
                c_t1 = _smooth_unit_field() * (std_nt * math.sqrt(0.075))
                c_t2 = _smooth_unit_field() * (std_nt * math.sqrt(0.075))
                bg_vec = (
                    c_par[..., None] * b0_hat[None, None, :]
                    + c_t1[..., None] * u1[None, None, :]
                    + c_t2[..., None] * u2[None, None, :]
                )
            else:
                raise ValueError(
                    f"Unknown vector_mode {vector_mode!r}; expected 'anisotropic', 'projected', or 'isotropic'"
                )

        return cls(
            X=X,
            Y=Y,
            B_bg_anomaly=bg_vec,
            B0_vec=b0_vec,
            bounds_mode=bounds_mode,
            name=name,
            enabled=enabled,
        )

    def field_at(self, pos_enu: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Interpolate the 3D ENU background anomaly at arbitrary (x, y, z)."""
        pos = validate_positions(pos_enu)
        n_pts = pos.shape[0]
        if n_pts == 0:
            return np.empty((0, 3), dtype=np.float64)

        x = pos[:, AXIS_E]
        y = pos[:, AXIS_N]

        if not self._is_uniform:
            assert self._rgi is not None
            if self._bounds_mode == "clamp":
                xq = np.clip(x, self._x0, self._x1)
                yq = np.clip(y, self._y0, self._y1)
                return np.asarray(self._rgi(np.column_stack((yq, xq))), dtype=np.float64)
            return np.asarray(self._rgi(np.column_stack((y, x))), dtype=np.float64)

        # Ultra-fast vectorized bilinear interpolation on uniform regular grid
        fx = (x - self._x0) * self._inv_dx
        fy = (y - self._y0) * self._inv_dy

        out_of_bounds: np.ndarray | None = None
        if self._bounds_mode == "zero":
            out_of_bounds = (
                (x < self._x0) | (x > self._x1) | (y < self._y0) | (y > self._y1)
            )

        max_ix = self._nx - 1
        max_iy = self._ny - 1
        fx_c = np.clip(fx, 0.0, float(max_ix))
        fy_c = np.clip(fy, 0.0, float(max_iy))

        ix0 = np.floor(fx_c).astype(np.intp)
        iy0 = np.floor(fy_c).astype(np.intp)
        ix0 = np.minimum(ix0, max_ix - 1)
        iy0 = np.minimum(iy0, max_iy - 1)
        ix1 = ix0 + 1
        iy1 = iy0 + 1

        wx = (fx_c - ix0)[:, None]
        wy = (fy_c - iy0)[:, None]
        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy

        grid = self._bg_grid
        result = (
            w00 * grid[iy0, ix0]
            + w10 * grid[iy0, ix1]
            + w01 * grid[iy1, ix0]
            + w11 * grid[iy1, ix1]
        )

        if out_of_bounds is not None and np.any(out_of_bounds):
            result[out_of_bounds] = 0.0

        return result


class DiurnalDriftSource(FieldSource):
    """Spatially uniform, slowly time-varying geomagnetic diurnal variation.

    Models quiet-day Sq solar diurnal variation plus optional linear drift and
    geomagnetic micropulsation harmonics in ENU coordinates (nT).
    """

    def __init__(
        self,
        *,
        amplitude_nt: float = 15.0,
        period_s: float = 86_400.0,
        phase_rad: float = 0.0,
        direction_enu: np.ndarray | None = None,
        linear_drift_nt_per_s: float | np.ndarray = 0.0,
        harmonics: Sequence[tuple[float, float, float]] = (),
        name: str = "diurnal_drift",
        enabled: bool = True,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        if period_s <= 0.0:
            raise ValueError(f"period_s must be positive, got {period_s}")
        self.amplitude_nt: float = float(amplitude_nt)
        self.period_s: float = float(period_s)
        self.phase_rad: float = float(phase_rad)

        if direction_enu is None:
            # Default: horizontal magnetic North variation (typical Sq dominant axis)
            self._dir: np.ndarray = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            self._dir = _normalize_unit_vector(direction_enu, name="direction_enu")

        if np.ndim(linear_drift_nt_per_s) == 0:
            self._linear_drift: np.ndarray = float(linear_drift_nt_per_s) * self._dir
        else:
            ld = np.asarray(linear_drift_nt_per_s, dtype=np.float64)
            if ld.shape != (3,):
                raise ValueError(
                    f"linear_drift_nt_per_s must be scalar or shape (3,), got {ld.shape}"
                )
            self._linear_drift = ld.copy()

        validated_harmonics: list[tuple[float, float, float]] = []
        for amp, per, ph in harmonics:
            if per <= 0.0:
                raise ValueError(f"Harmonic period must be positive, got {per}")
            validated_harmonics.append((float(amp), float(per), float(ph)))
        self._harmonics: tuple[tuple[float, float, float], ...] = tuple(validated_harmonics)

    @classmethod
    def synthetic(
        cls,
        *,
        b0_vec: np.ndarray | None = None,
        amplitude_nt: float = 15.0,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        name: str = "diurnal_drift",
        enabled: bool = True,
    ) -> DiurnalDriftSource:
        """Create a reproducible synthetic quiet-day diurnal + Pc5 pulsation source."""
        generator = rng if rng is not None else np.random.default_rng(seed)
        phase_rad = float(generator.uniform(0.0, 2.0 * math.pi))
        # Subtle secondary 12 h semidiurnal and ~5 min Pc5 micropulsation terms
        harmonics = (
            (0.25 * amplitude_nt, 43_200.0, float(generator.uniform(0.0, 2.0 * math.pi))),
            (0.5, 300.0, float(generator.uniform(0.0, 2.0 * math.pi))),
        )
        direction = b0_vec if b0_vec is not None else np.array([0.0, 1.0, 0.0])
        return cls(
            amplitude_nt=amplitude_nt,
            period_s=86_400.0,
            phase_rad=phase_rad,
            direction_enu=direction,
            harmonics=harmonics,
            name=name,
            enabled=enabled,
        )

    def drift_vector(self, t: float) -> np.ndarray:
        """Evaluate the spatially uniform 3D ENU diurnal vector [nT] at time t [s]."""
        tf = float(t)
        scalar = self.amplitude_nt * math.sin(2.0 * math.pi * tf / self.period_s + self.phase_rad)
        for amp, per, ph in self._harmonics:
            scalar += amp * math.sin(2.0 * math.pi * tf / per + ph)
        return scalar * self._dir + tf * self._linear_drift

    def field_at(
        self, pos_enu: np.ndarray, t: float | np.ndarray = 0.0
    ) -> np.ndarray:
        """Broadcast the ENU diurnal drift vector at time t to all N positions.

        Supports both scalar ``t`` and a 1D per-sample timestamp array of shape (N,).
        """
        pos = validate_positions(pos_enu)
        n_pts = pos.shape[0]
        if np.ndim(t) == 0:
            drift = self.drift_vector(float(t))
            out = np.empty((n_pts, 3), dtype=np.float64)
            out[:] = drift
            return out

        t_arr = np.asarray(t, dtype=np.float64)
        if t_arr.shape != (n_pts,):
            raise ValueError(
                f"Time array t must have shape ({n_pts},) matching pos_enu, got {t_arr.shape}"
            )
        scalar = self.amplitude_nt * np.sin(
            2.0 * math.pi * t_arr / self.period_s + self.phase_rad
        )
        for amp, per, ph in self._harmonics:
            scalar = scalar + amp * np.sin(2.0 * math.pi * t_arr / per + ph)
        return scalar[:, None] * self._dir[None, :] + t_arr[:, None] * self._linear_drift[None, :]
