"""USGS low-altitude drone magnetic survey extractor (field_v1_usgs.npz).

Processes USGS ScienceBase item ``60945ae2d34e791692e6fd69`` (135 x 150 m drone
survey + optional base station CSV) into the standardized Phase 1/2 .npz format:
    1. Filter flight altitude within +/- 2.0 m of median survey altitude.
    2. Remove diurnal drift (base station interpolation or linear trend fallback).
    3. Project coordinates to local ENU and crop/grid to 100 x 100 m (0.5 m step).
    4. Smooth with Gaussian filter (sigma = 1.0 m) to separate geological background
       ``B_bg_anomaly`` (projected into 3D ENU via b0_hat) from high-frequency
       carrier/sensor ``noise_residual``.
    5. Save compressed ``Simulator/data/processed/field_v1_usgs.npz`` (< 5 MB).

Usage:
    python -m src.data_pipeline.extract_usgs --survey data/raw/usgs/survey.csv --base data/raw/usgs/base.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.extract_pawnee import latlon_to_local_enu
from src.data_pipeline.loader import PROCESSED_DATA_DIR, FieldData, save_field
from src.env.constants import DEFAULT_FIELD_SIZE_M
from src.env.earth import UniformEarthField


def _find_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> str | None:
    """Case-insensitive substring/exact column matcher for heterogeneous CSV headers."""
    normalized = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    for cand in candidates:
        for norm, orig in normalized.items():
            if cand in norm:
                return orig
    return None


def _parse_time_value(raw: str) -> float:
    text = raw.strip()
    if not text:
        return math.nan
    if ":" in text:
        parts = text.split(":")
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    return float(text)


def _read_usgs_survey_csv(path: Path) -> dict[str, np.ndarray]:
    """Read raw USGS drone survey CSV into numeric coordinate, altitude, time, and TMI arrays."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"USGS survey CSV {path} has no header")

        fields = reader.fieldnames
        col_e = _find_column(fields, ("easting", "utm_e", "x_m", "east", "x"))
        col_n = _find_column(fields, ("northing", "utm_n", "y_m", "north", "y"))
        col_lat = _find_column(fields, ("latitude", "lat"))
        col_lon = _find_column(fields, ("longitude", "lon", "long"))
        col_alt = _find_column(fields, ("alt_agl", "agl", "altitude", "alt", "height", "z_m", "z"))
        col_tmi = _find_column(fields, ("tmi", "mag_nt", "total_field", "mag", "b_nt", "field"))
        col_t = _find_column(fields, ("time_s", "seconds", "elapsed", "timestamp", "time", "utc", "fid"))

        use_projected = col_e is not None and col_n is not None
        use_latlon = col_lat is not None and col_lon is not None
        if not (use_projected or use_latlon):
            raise KeyError(
                f"Could not identify East/North or Lat/Lon columns in {path}. "
                f"Found headers: {fields}"
            )
        if col_tmi is None:
            raise KeyError(f"Could not identify TMI/magnetic field column in {path}. Found: {fields}")

        xs: list[float] = []
        ys: list[float] = []
        alts: list[float] = []
        tmis: list[float] = []
        times: list[float] = []

        for idx, row in enumerate(reader):
            try:
                tmi_val = float(row[col_tmi])
                if use_projected:
                    assert col_e is not None and col_n is not None
                    x_val = float(row[col_e])
                    y_val = float(row[col_n])
                else:
                    assert col_lat is not None and col_lon is not None
                    x_val = float(row[col_lon])  # temporarily store lon in x
                    y_val = float(row[col_lat])  # temporarily store lat in y
                alt_val = float(row[col_alt]) if (col_alt and row[col_alt].strip()) else 0.0
                t_val = _parse_time_value(row[col_t]) if (col_t and row[col_t].strip()) else float(idx)
            except ValueError:
                continue

            if not (
                math.isfinite(x_val)
                and math.isfinite(y_val)
                and math.isfinite(alt_val)
                and math.isfinite(tmi_val)
                and math.isfinite(t_val)
            ):
                continue

            xs.append(x_val)
            ys.append(y_val)
            alts.append(alt_val)
            tmis.append(tmi_val)
            times.append(t_val)

    if len(tmis) < 16:
        raise ValueError(f"Insufficient valid rows ({len(tmis)}) in USGS survey {path}")

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    alt_arr = np.asarray(alts, dtype=np.float64)
    tmi_arr = np.asarray(tmis, dtype=np.float64)
    t_arr = np.asarray(times, dtype=np.float64)

    if not use_projected:
        east, north, up, _, _ = latlon_to_local_enu(y_arr, x_arr, alt_arr)
    else:
        east, north, up = x_arr, y_arr, alt_arr

    return {"east": east, "north": north, "alt": up, "tmi": tmi_arr, "t": t_arr}


def _read_base_station_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read base station (time, tmi_nt) CSV for diurnal drift subtraction."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Base station CSV {path} has no header")
        col_t = _find_column(
            reader.fieldnames, ("time_s", "seconds", "elapsed", "timestamp", "time", "utc", "fid")
        )
        col_b = _find_column(
            reader.fieldnames, ("base_nt", "tmi", "mag_nt", "base", "mag", "field", "b_nt")
        )
        if col_t is None or col_b is None:
            raise KeyError(
                f"Base station CSV {path} needs time and magnetic columns; found {reader.fieldnames}"
            )
        ts: list[float] = []
        bs: list[float] = []
        for row in reader:
            try:
                t_val = _parse_time_value(row[col_t])
                b_val = float(row[col_b])
            except ValueError:
                continue
            if math.isfinite(t_val) and math.isfinite(b_val):
                ts.append(t_val)
                bs.append(b_val)

    if len(ts) < 2:
        raise ValueError(f"Base station CSV {path} has fewer than 2 valid samples")
    order = np.argsort(ts)
    return np.asarray(ts, dtype=np.float64)[order], np.asarray(bs, dtype=np.float64)[order]


def process_usgs_survey(
    survey_csv: str | Path,
    *,
    base_station_csv: str | Path | None = None,
    bounds_m: tuple[float, float] = DEFAULT_FIELD_SIZE_M,
    grid_step_m: float = 0.5,
    alt_tolerance_m: float = 2.0,
    gaussian_sigma_m: float = 1.0,
    preset: str = "paris_saclay",
    b0_vec: np.ndarray | None = None,
) -> FieldData:
    """Process raw USGS drone survey CSV into a standardized FieldData bundle.

    Args:
        survey_csv: Path to raw USGS drone magnetometry CSV.
        base_station_csv: Optional base-station CSV for diurnal drift removal.
        bounds_m: Target ENU crop size (Lx, Ly) in meters (default 100 x 100 m).
        grid_step_m: Output regular grid spacing in meters (default 0.5 m -> 201x201).
        alt_tolerance_m: Keep samples within +/- alt_tolerance_m of median altitude.
        gaussian_sigma_m: Gaussian smoothing sigma [m] separating geological
            background from high-frequency carrier/sensor residual (default 1.0 m).
        preset: Fallback Earth preset used to supply B0 direction b0_hat if b0_vec is None.
        b0_vec: Optional explicit ambient Earth vector [B_E, B_N, B_U] in nT.
    """
    raw = _read_usgs_survey_csv(Path(survey_csv))
    east, north, alt, tmi, t = raw["east"], raw["north"], raw["alt"], raw["tmi"], raw["t"]

    # 1. Filter flight altitude within +/- 2 m of median survey altitude
    med_alt = float(np.median(alt))
    alt_mask = np.abs(alt - med_alt) <= float(alt_tolerance_m)
    if np.count_nonzero(alt_mask) < 16:
        raise ValueError(
            f"Altitude filter (+/- {alt_tolerance_m} m around median {med_alt:.2f} m) "
            f"left too few points ({np.count_nonzero(alt_mask)})."
        )
    east, north, alt, tmi, t = (
        east[alt_mask],
        north[alt_mask],
        alt[alt_mask],
        tmi[alt_mask],
        t[alt_mask],
    )

    # 2. Remove diurnal drift
    if base_station_csv is not None:
        base_t, base_b = _read_base_station_csv(Path(base_station_csv))
        base_interp = np.interp(t, base_t, base_b)
        diurnal = base_interp - float(np.median(base_b))
        tmi_corr = tmi - diurnal
    else:
        # Linear temporal drift removal fallback preserving ambient level
        t_rel = t - float(np.mean(t))
        if float(np.ptp(t_rel)) > 0.0:
            slope, _ = np.polyfit(t_rel, tmi, 1)
            tmi_corr = tmi - slope * t_rel
        else:
            tmi_corr = tmi.copy()

    # 3. Project to local ENU centered on the requested [0, Lx] x [0, Ly] footprint
    lx, ly = float(bounds_m[0]), float(bounds_m[1])
    cx = 0.5 * (float(np.min(east)) + float(np.max(east)))
    cy = 0.5 * (float(np.min(north)) + float(np.max(north)))
    east_local = east - (cx - 0.5 * lx)
    north_local = north - (cy - 0.5 * ly)

    nx = int(round(lx / grid_step_m)) + 1
    ny = int(round(ly / grid_step_m)) + 1
    xs = np.linspace(0.0, lx, nx, dtype=np.float64)
    ys = np.linspace(0.0, ly, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    ambient_tmi = float(np.median(tmi_corr))
    delta_tmi = tmi_corr - ambient_tmi

    pts_xy = np.column_stack((east_local, north_local))
    grid_lin = griddata(pts_xy, delta_tmi, (X, Y), method="linear")
    if np.any(~np.isfinite(grid_lin)):
        grid_nn = griddata(pts_xy, delta_tmi, (X, Y), method="nearest")
        grid_raw = np.where(np.isfinite(grid_lin), grid_lin, grid_nn)
    else:
        grid_raw = grid_lin

    # 4. Separate geological background (sigma = 1 m) from carrier/sensor residual
    sigma_px = float(gaussian_sigma_m) / float(grid_step_m)
    bg_scalar = gaussian_filter(grid_raw, sigma=sigma_px, mode="reflect")
    noise_residual = grid_raw - bg_scalar

    # 5. Build ambient B0_vec (preserving survey intensity if ambient_tmi looks realistic)
    if b0_vec is None:
        earth = UniformEarthField.from_preset(preset)
        b0_hat = earth.b0_hat
        b0_mag = ambient_tmi if ambient_tmi > 10_000.0 else earth.B0_mag
        b0_resolved = b0_mag * b0_hat
    else:
        b0_resolved = np.asarray(b0_vec, dtype=np.float64)
        b0_hat = b0_resolved / float(np.linalg.norm(b0_resolved))

    # Project scalar geological anomaly along b0_hat -> vector-first (ny, nx, 3) ENU grid
    b_bg_vec = bg_scalar[..., None] * b0_hat[None, None, :]

    return FieldData(
        X=X,
        Y=Y,
        B_bg_anomaly=b_bg_vec,
        B0_vec=b0_resolved,
        noise_residual=noise_residual,
        grid_step_m=float(grid_step_m),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process USGS ScienceBase 60945ae2d34e791692e6fd69 drone survey into field_v1_usgs.npz."
    )
    parser.add_argument(
        "--survey",
        type=Path,
        default=_PROJECT_ROOT / "data" / "raw" / "usgs" / "survey.csv",
        help="Path to raw USGS drone survey CSV.",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=None,
        help="Optional path to USGS base station CSV for diurnal drift subtraction.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_DIR / "field_v1_usgs.npz",
        help="Output standardized .npz path.",
    )
    parser.add_argument("--step", type=float, default=0.5, help="Output grid step [m] (default: 0.5).")
    parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian filter sigma [m] (default: 1.0).")
    parser.add_argument(
        "--alt-tol",
        type=float,
        default=2.0,
        help="Altitude filter half-width around median [m] (default: 2.0).",
    )
    parser.add_argument("--preset", default="pawnee_ok", help="Earth preset for B0 orientation.")
    args = parser.parse_args()

    if not args.survey.exists():
        raise SystemExit(
            f"USGS raw survey CSV not found at {args.survey}.\n"
            "Download ScienceBase item 60945ae2d34e791692e6fd69 into Simulator/data/raw/usgs/ "
            "and re-run with --survey <survey.csv> [--base <base.csv>]."
        )

    field_data = process_usgs_survey(
        survey_csv=args.survey,
        base_station_csv=args.base,
        grid_step_m=args.step,
        alt_tolerance_m=args.alt_tol,
        gaussian_sigma_m=args.sigma,
        preset=args.preset,
    )
    out_path = save_field(args.output, field_data)
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Saved {out_path} ({size_kb:.1f} KiB) | grid={field_data.X.shape} | "
        f"||B0||={np.linalg.norm(field_data.B0_vec):.1f} nT | "
        f"noise_residual std={np.std(field_data.noise_residual):.3f} nT"
    )


if __name__ == "__main__":
    main()
