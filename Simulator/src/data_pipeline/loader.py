"""Single team entrypoint for loading processed magnetic fields, targets, and flights.

Standardized field .npz keys:
    - X: East coordinates [m], shape (ny, nx)
    - Y: North coordinates [m], shape (ny, nx)
    - B_bg_anomaly: Geological background anomaly [nT], shape (ny, nx, 3) or (ny, nx)
    - B0_vec: Constant ambient Earth field [B_E, B_N, B_U] [nT], shape (3,)
    - noise_residual: High-frequency carrier/sensor residual [nT], shape (ny, nx) or (ny, nx, 3)
    - grid_step_m: Scalar grid spacing [m]
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.env.constants import FIELD_NPZ_REQUIRED_KEYS
from src.env.dipoles import DipoleCollection
from src.env.earth import BackgroundFieldSource, DiurnalDriftSource, UniformEarthField
from src.env.world import MagneticEnvironment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

FIELD_PRESET_FILES: dict[str, str] = {
    "v0": "field_v0_mock.npz",
    "mock": "field_v0_mock.npz",
    "field_v0_mock": "field_v0_mock.npz",
    "v1": "field_v1_usgs.npz",
    "usgs": "field_v1_usgs.npz",
    "field_v1_usgs": "field_v1_usgs.npz",
}

FLIGHT_PRESET_FILES: dict[str, str] = {
    "pawnee_magnimbus_1m": "pawnee_magnimbus_1m.npz",
    "magnimbus_1m": "pawnee_magnimbus_1m.npz",
    "pawnee_magnimbus_50cm": "pawnee_magnimbus_50cm.npz",
    "magnimbus_50cm": "pawnee_magnimbus_50cm.npz",
    "pawnee_magnimbus_20cm": "pawnee_magnimbus_20cm.npz",
    "magnimbus_20cm": "pawnee_magnimbus_20cm.npz",
    "pawnee_magdrone_1m": "pawnee_magdrone_1m.npz",
    "magdrone_1m": "pawnee_magdrone_1m.npz",
    "pawnee_magdrone_50cm": "pawnee_magdrone_50cm.npz",
    "magdrone_50cm": "pawnee_magdrone_50cm.npz",
}

GROUND_TRUTH_PRESET_FILES: dict[str, str] = {
    "easy": "gt_easy.csv",
    "gt_easy": "gt_easy.csv",
    "medium": "gt_medium.csv",
    "gt_medium": "gt_medium.csv",
    "hard": "gt_hard.csv",
    "gt_hard": "gt_hard.csv",
}


@dataclass(frozen=True)
class FieldData:
    """Validated processed magnetic background field bundle."""

    X: np.ndarray
    Y: np.ndarray
    B_bg_anomaly: np.ndarray
    B0_vec: np.ndarray
    noise_residual: np.ndarray
    grid_step_m: float
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if self.X.ndim != 2 or self.Y.ndim != 2 or self.X.shape != self.Y.shape:
            raise ValueError(
                f"X and Y must be matching 2D grids, got {self.X.shape} and {self.Y.shape}"
            )
        ny, nx = self.X.shape
        if self.B_bg_anomaly.shape not in ((ny, nx, 3), (ny, nx)):
            raise ValueError(
                f"B_bg_anomaly must have shape {(ny, nx, 3)} or {(ny, nx)}, "
                f"got {self.B_bg_anomaly.shape}"
            )
        if self.B0_vec.shape != (3,):
            raise ValueError(f"B0_vec must have shape (3,), got {self.B0_vec.shape}")
        if self.noise_residual.shape not in ((ny, nx), (ny, nx, 3)):
            raise ValueError(
                f"noise_residual must have shape {(ny, nx)} or {(ny, nx, 3)}, "
                f"got {self.noise_residual.shape}"
            )
        if self.grid_step_m <= 0.0 or not np.isfinite(self.grid_step_m):
            raise ValueError(f"grid_step_m must be finite and positive, got {self.grid_step_m}")

        for name, arr in (
            ("X", self.X),
            ("Y", self.Y),
            ("B_bg_anomaly", self.B_bg_anomaly),
            ("B0_vec", self.B0_vec),
            ("noise_residual", self.noise_residual),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"FieldData.{name} contains NaN or Inf values")

    @property
    def bounds_m(self) -> tuple[float, float]:
        """Horizontal extent (Lx, Ly) in meters inferred from X and Y."""
        return (
            float(self.X[0, -1] - self.X[0, 0]),
            float(self.Y[-1, 0] - self.Y[0, 0]),
        )

    def to_environment(
        self,
        *,
        include_background: bool = True,
        include_diurnal: bool = False,
        diurnal_source: DiurnalDriftSource | None = None,
        dipoles: DipoleCollection | None = None,
        bounds_mode: Literal["clamp", "zero"] = "clamp",
    ) -> MagneticEnvironment:
        """Instantiate a MagneticEnvironment from this processed field dataset."""
        env = MagneticEnvironment(bounds_m=self.bounds_m)
        env.add_source(UniformEarthField.from_vector(self.B0_vec))

        bg_source = BackgroundFieldSource.from_grid(
            X=self.X,
            Y=self.Y,
            B_bg_anomaly=self.B_bg_anomaly,
            B0_vec=self.B0_vec,
            bounds_mode=bounds_mode,
            enabled=include_background,
        )
        env.add_source(bg_source)

        if diurnal_source is not None:
            env.add_source(diurnal_source)
        elif include_diurnal:
            env.add_source(DiurnalDriftSource(direction_enu=self.B0_vec, enabled=True))

        if dipoles is not None:
            env.add_source(dipoles)

        return env


def _resolve_field_path(name_or_path: str | Path) -> Path:
    if isinstance(name_or_path, str):
        key = name_or_path.strip().lower()
        if key in FIELD_PRESET_FILES:
            return PROCESSED_DATA_DIR / FIELD_PRESET_FILES[key]
    return Path(name_or_path)


def save_field(path: str | Path, field_data: FieldData) -> Path:
    """Save a validated FieldData object using the standardized compressed .npz contract."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=np.asarray(field_data.X, dtype=np.float64),
        Y=np.asarray(field_data.Y, dtype=np.float64),
        B_bg_anomaly=np.asarray(field_data.B_bg_anomaly, dtype=np.float64),
        B0_vec=np.asarray(field_data.B0_vec, dtype=np.float64),
        noise_residual=np.asarray(field_data.noise_residual, dtype=np.float64),
        grid_step_m=np.float64(field_data.grid_step_m),
    )
    return out_path


def load_field(name_or_path: str | Path = "v0") -> FieldData:
    """Load and validate a standardized magnetic field .npz artifact.

    Args:
        name_or_path: Preset alias ('v0', 'v1', 'usgs') or explicit path to a .npz file.

    Returns:
        Validated FieldData instance.
    """
    path = _resolve_field_path(name_or_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed field file not found: {path}. "
            "Run `python -m src.data_pipeline.extract_igrf` (v0) or "
            "`python -m src.data_pipeline.extract_usgs` (v1)."
        )

    with np.load(path, allow_pickle=False) as archive:
        missing = [k for k in FIELD_NPZ_REQUIRED_KEYS if k not in archive.files]
        if missing:
            raise KeyError(
                f"Field archive {path} is missing required keys: {missing}. "
                f"Found keys: {sorted(archive.files)}"
            )

        return FieldData(
            X=np.asarray(archive["X"], dtype=np.float64),
            Y=np.asarray(archive["Y"], dtype=np.float64),
            B_bg_anomaly=np.asarray(archive["B_bg_anomaly"], dtype=np.float64),
            B0_vec=np.asarray(archive["B0_vec"], dtype=np.float64),
            noise_residual=np.asarray(archive["noise_residual"], dtype=np.float64),
            grid_step_m=float(np.asarray(archive["grid_step_m"]).ravel()[0]),
            source_path=path,
        )


def load_ground_truth(difficulty_or_path: str | Path = "medium") -> DipoleCollection:
    """Load a ground-truth mine + clutter CSV ('easy', 'medium', 'hard', or explicit path)."""
    if isinstance(difficulty_or_path, str):
        key = difficulty_or_path.strip().lower()
        if key in GROUND_TRUTH_PRESET_FILES:
            path = PROCESSED_DATA_DIR / GROUND_TRUTH_PRESET_FILES[key]
            name = f"scenario_{key.replace('gt_', '')}"
        else:
            path = Path(difficulty_or_path)
            name = path.stem
    else:
        path = Path(difficulty_or_path)
        name = path.stem

    if not path.exists():
        raise FileNotFoundError(
            f"Ground-truth CSV not found: {path}. "
            "Run `python -m src.data_pipeline.generate_scenarios` to generate gt_*.csv."
        )
    return DipoleCollection.from_csv(path, name=name)


def load_catalog(path: str | Path | None = None) -> dict[str, Any]:
    """Load the calibrated target dipole catalog (mine_catalog.json)."""
    catalog_path = PROCESSED_DATA_DIR / "mine_catalog.json" if path is None else Path(path)
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Target catalog not found: {catalog_path}. "
            "Run `python -m src.data_pipeline.extract_pawnee` to build mine_catalog.json."
        )
    return json.loads(catalog_path.read_text(encoding="utf-8"))


def load_flight(name_or_path: str | Path) -> dict[str, np.ndarray]:
    """Load a standardized processed flight dataset (.npz or numeric .csv).

    Supports preset aliases ('pawnee_magnimbus_1m', 'pawnee_magdrone_1m') as well
    as explicit paths to processed .npz or .csv flight logs.
    """
    if isinstance(name_or_path, str):
        key = name_or_path.strip().lower()
        if key in FLIGHT_PRESET_FILES:
            path = PROCESSED_DATA_DIR / FLIGHT_PRESET_FILES[key]
        else:
            path = Path(name_or_path)
    else:
        path = Path(name_or_path)

    if not path.exists():
        candidate = PROCESSED_DATA_DIR / str(name_or_path)
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(
                f"Processed flight dataset not found: {name_or_path}. "
                "Run `python -m src.data_pipeline.extract_pawnee` to extract Pawnee Site 2 flights."
            )

    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {k: np.asarray(archive[k]) for k in archive.files}
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"Flight CSV {path} has no header row")
            columns: dict[str, list[str]] = {col: [] for col in reader.fieldnames}
            for row in reader:
                for col in reader.fieldnames:
                    columns[col].append(row[col])
        result: dict[str, np.ndarray] = {}
        for col, vals in columns.items():
            try:
                result[col] = np.asarray([float(v) for v in vals], dtype=np.float64)
            except ValueError:
                result[col] = np.asarray(vals)
        return result

    raise ValueError(f"Unsupported flight format {suffix!r}; expected '.npz' or '.csv'")
