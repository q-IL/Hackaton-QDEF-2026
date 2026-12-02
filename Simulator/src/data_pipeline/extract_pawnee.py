"""Extract Pawnee Site 2 SPH Engineering flights & calibrate mine_catalog.json.

Reads real Pawnee Site 2 magnetometry CSVs (MagNIMBUS QuSpin QTFM atomic scalar
at 1 m / 0.5 m / 0.2 m AGL and SENSYS MagDrone R1 3-axis fluxgate at 1 m / 0.5 m
AGL) together with their matching ``*-position.csv`` telemetry (Pitch, Roll,
Heading, Velocity) from ``Simulator/data/raw/pawnee`` or the sibling
``Atomic Total-Field vs Fluxgate Magnetometer Oklahoma State University`` folder.

Produces lightweight committed artifacts under ``Simulator/data/processed/`` (< 5 MB total):
    - ``mine_catalog.json``: target dipole catalog calibrated with Pawnee Site 2 stats
    - ``pawnee_magnimbus_1m.npz``   (25 Hz ENU + attitude, MagNIMBUS 1.0 m AGL)
    - ``pawnee_magnimbus_50cm.npz`` (25 Hz ENU + attitude, MagNIMBUS 0.5 m AGL)
    - ``pawnee_magnimbus_20cm.npz`` (25 Hz ENU + attitude, MagNIMBUS 0.2 m AGL)
    - ``pawnee_magdrone_1m.npz``    (25 Hz ENU + attitude + 3-axis B, MagDrone R1 1.0 m AGL)
    - ``pawnee_magdrone_50cm.npz``  (25 Hz ENU + attitude + 3-axis B, MagDrone R1 0.5 m AGL)

Optionally also exports lossless full-rate 250 Hz ``.npz`` files into a gitignored
directory via ``--full-rate-dir data/raw/pawnee_full_250hz``.

Usage:
    python Simulator/src/data_pipeline/extract_pawnee.py
    python Simulator/src/data_pipeline/extract_pawnee.py --full-rate-dir Simulator/data/raw/pawnee_full_250hz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.ndimage import median_filter

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import PROCESSED_DATA_DIR
from src.env.dipoles import catalog_to_dict

EARTH_RADIUS_M = 6_371_000.0


def _parse_hhmmss_to_seconds(time_str: str) -> float:
    """Parse 'HH:MM:SS.mmm' into seconds since midnight."""
    parts = time_str.strip().split(":")
    if len(parts) != 3:
        return math.nan
    return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])


def latlon_to_local_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    origin_lat_deg: float | None = None,
    origin_lon_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Project WGS84 lat/lon/alt arrays into local flat-Earth ENU [m]."""
    lat0 = float(np.nanmedian(lat_deg)) if origin_lat_deg is None else float(origin_lat_deg)
    lon0 = float(np.nanmedian(lon_deg)) if origin_lon_deg is None else float(origin_lon_deg)
    lat0_rad = math.radians(lat0)
    east = np.deg2rad(lon_deg - lon0) * EARTH_RADIUS_M * math.cos(lat0_rad)
    north = np.deg2rad(lat_deg - lat0) * EARTH_RADIUS_M
    up = np.asarray(alt_m, dtype=np.float64)
    return east, north, up, lat0, lon0


def _load_position_telemetry(pos_csv: Path) -> dict[str, np.ndarray] | None:
    """Load Time, Pitch, Roll, Heading, Velocity from an SPH ``*-position.csv`` file."""
    if not pos_csv.exists():
        return None
    t_list: list[float] = []
    pitch_list: list[float] = []
    roll_list: list[float] = []
    vel_list: list[float] = []

    with pos_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            p_str = (row.get("Pitch") or "").strip()
            r_str = (row.get("Roll") or "").strip()
            if not p_str or not r_str:
                continue
            try:
                t_val = _parse_hhmmss_to_seconds(row["Time"])
                p_val = float(p_str)
                r_val = float(r_str)
                v_str = (row.get("Velocity") or "").strip()
                v_val = float(v_str) if v_str else 0.0
            except (KeyError, ValueError):
                continue
            if math.isfinite(t_val) and math.isfinite(p_val) and math.isfinite(r_val):
                t_list.append(t_val)
                pitch_list.append(p_val)
                roll_list.append(r_val)
                vel_list.append(v_val if math.isfinite(v_val) else 0.0)

    if len(t_list) < 2:
        return None
    order = np.argsort(t_list)
    return {
        "t_abs": np.asarray(t_list, dtype=np.float64)[order],
        "pitch_deg": np.asarray(pitch_list, dtype=np.float64)[order],
        "roll_deg": np.asarray(roll_list, dtype=np.float64)[order],
        "velocity_mps": np.asarray(vel_list, dtype=np.float64)[order],
    }


def _find_matching_position_csv(mag_csv: Path) -> Path | None:
    """Locate the sibling ``*-position.csv`` matching a ``*-quspin.csv`` or ``*-sensys.csv``."""
    stem = mag_csv.stem
    for suffix in ("-quspin", "-sensys"):
        if stem.endswith(suffix):
            candidate = mag_csv.with_name(f"{stem[:-len(suffix)]}-position.csv")
            if candidate.exists():
                return candidate
    matches = sorted(mag_csv.parent.glob("*-position.csv"))
    return matches[0] if matches else None


def load_sph_raw_csv(
    csv_path: Path,
    *,
    sensor_type: str,
    decimate: int = 10,
    min_agl_m: float = 0.12,
    rolling_median_window_s: float = 10.0,
) -> dict[str, Any]:
    """Load an SPH Engineering QuSpin (MagNIMBUS) or SENSYS (MagDrone R1) raw CSV.

    Merges Roll, Pitch, and Velocity from the sibling ``*-position.csv`` when present.

    Args:
        csv_path: Path to raw ``*-quspin.csv`` or ``*-sensys.csv`` file.
        sensor_type: ``'quspin'`` or ``'sensys'``.
        decimate: Integer decimation stride (1 = lossless 250 Hz; 10 = compact 25 Hz).
        min_agl_m: Minimum AGL threshold [m] to discard ground-idle samples.
        rolling_median_window_s: Window duration [s] for rolling median detrending
            (10 s matches SPH Appendix A's 2500 fiducials at 250 Hz).

    Returns:
        Dict of compact NumPy arrays and summary statistics.
    """
    t_list: list[float] = []
    lat_list: list[float] = []
    lon_list: list[float] = []
    agl_list: list[float] = []
    hdg_list: list[float] = []
    tmi_list: list[float] = []
    bx_list: list[float] = []
    by_list: list[float] = []
    bz_list: list[float] = []

    stride = max(int(decimate), 1)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader):
            if row_idx % stride != 0:
                continue
            tmi_str = (row.get("TMI") or "").strip()
            lat_str = (row.get("Latitude") or "").strip()
            lon_str = (row.get("Longitude") or "").strip()
            if not tmi_str or not lat_str or not lon_str:
                continue
            if sensor_type == "quspin":
                valid_str = (row.get("Data valid") or "1").strip()
                if valid_str and valid_str != "1":
                    continue
            try:
                t_val = _parse_hhmmss_to_seconds(row["Time"])
                lat_val = float(lat_str)
                lon_val = float(lon_str)
                tmi_val = float(tmi_str)
                agl_str = (row.get("Altitude AGL") or "").strip()
                agl_val = float(agl_str) if agl_str else math.nan
                hdg_str = (row.get("Heading") or "").strip()
                hdg_val = float(hdg_str) if hdg_str else math.nan
            except (KeyError, ValueError):
                continue

            if not (math.isfinite(t_val) and math.isfinite(tmi_val) and tmi_val > 10_000.0):
                continue

            t_list.append(t_val)
            lat_list.append(lat_val)
            lon_list.append(lon_val)
            agl_list.append(agl_val)
            hdg_list.append(hdg_val)
            tmi_list.append(tmi_val)

            if sensor_type == "sensys":
                try:
                    bx_list.append(float(row["Bx"]))
                    by_list.append(float(row["By"]))
                    bz_list.append(float(row["Bz"]))
                except (KeyError, ValueError):
                    bx_list.append(math.nan)
                    by_list.append(math.nan)
                    bz_list.append(math.nan)

    if len(t_list) < 20:
        raise ValueError(f"Insufficient valid rows parsed from {csv_path}")

    t_abs = np.asarray(t_list, dtype=np.float64)
    lat_arr = np.asarray(lat_list, dtype=np.float64)
    lon_arr = np.asarray(lon_list, dtype=np.float64)
    agl_arr = np.asarray(agl_list, dtype=np.float64)
    hdg_arr = np.asarray(hdg_list, dtype=np.float64)
    tmi_arr = np.asarray(tmi_list, dtype=np.float64)

    # Filter to airborne survey segment if AGL is populated
    valid_agl = np.isfinite(agl_arr)
    if np.any(valid_agl):
        airborne = valid_agl & (agl_arr >= min_agl_m)
        if np.count_nonzero(airborne) > 50:
            t_abs = t_abs[airborne]
            lat_arr = lat_arr[airborne]
            lon_arr = lon_arr[airborne]
            agl_arr = agl_arr[airborne]
            hdg_arr = hdg_arr[airborne]
            tmi_arr = tmi_arr[airborne]
            if sensor_type == "sensys":
                bx_list = list(np.asarray(bx_list)[airborne])
                by_list = list(np.asarray(by_list)[airborne])
                bz_list = list(np.asarray(bz_list)[airborne])

    t_arr = t_abs - t_abs[0]
    east, north, up, lat0, lon0 = latlon_to_local_enu(lat_arr, lon_arr, agl_arr)
    east -= float(np.min(east))
    north -= float(np.min(north))

    # Merge Pitch, Roll, Velocity from sibling *-position.csv
    pos_csv = _find_matching_position_csv(csv_path)
    pos_tel = _load_position_telemetry(pos_csv) if pos_csv is not None else None
    if pos_tel is not None:
        pitch_deg = np.interp(t_abs, pos_tel["t_abs"], pos_tel["pitch_deg"])
        roll_deg = np.interp(t_abs, pos_tel["t_abs"], pos_tel["roll_deg"])
        vel_mps = np.interp(t_abs, pos_tel["t_abs"], pos_tel["velocity_mps"])
    else:
        pitch_deg = np.full_like(t_arr, np.nan)
        roll_deg = np.full_like(t_arr, np.nan)
        vel_mps = np.full_like(t_arr, np.nan)

    # Estimate sample rate and apply 10 s rolling median detrending (SPH Appendix A)
    dt_med = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else (stride / 250.0)
    fs_hz = (1.0 / dt_med) if dt_med > 0.0 else (250.0 / stride)
    win = max(5, min(int(round(rolling_median_window_s * fs_hz)), len(tmi_arr) // 3 * 2 + 1))
    if win % 2 == 0:
        win += 1
    baseline = median_filter(tmi_arr, size=win, mode="nearest")
    tmi_anomaly = tmi_arr - baseline

    abs_anom = np.abs(tmi_anomaly)
    agl_med = float(np.nanmedian(up)) if np.any(np.isfinite(up)) else math.nan
    stats: dict[str, Any] = {
        "source_file": csv_path.name,
        "position_file": pos_csv.name if pos_csv is not None else None,
        "sensor_type": sensor_type,
        "sample_count": int(len(t_arr)),
        "sample_rate_hz": round(fs_hz, 2),
        "decimation_stride": stride,
        "duration_s": round(float(t_arr[-1]), 2),
        "origin_lat_deg": round(lat0, 7),
        "origin_lon_deg": round(lon0, 7),
        "extent_x_m": round(float(np.max(east) - np.min(east)), 2),
        "extent_y_m": round(float(np.max(north) - np.min(north)), 2),
        "agl_median_m": round(agl_med, 3) if math.isfinite(agl_med) else None,
        "agl_std_m": round(float(np.nanstd(up)), 3) if np.any(np.isfinite(up)) else None,
        "tmi_median_nt": round(float(np.median(tmi_arr)), 2),
        "anomaly_rms_nt": round(float(np.sqrt(np.mean(tmi_anomaly**2))), 3),
        "anomaly_p90_nt": round(float(np.percentile(abs_anom, 90)), 3),
        "anomaly_p95_nt": round(float(np.percentile(abs_anom, 95)), 3),
        "anomaly_p99_nt": round(float(np.percentile(abs_anom, 99)), 3),
        "anomaly_max_nt": round(float(np.max(abs_anom)), 3),
    }
    if math.isfinite(agl_med) and agl_med > 0.1:
        z_eff = agl_med + 0.08
        stats["equiv_dipole_p99_am2"] = round(
            float(np.percentile(abs_anom, 99) * (z_eff**3) / 200.0), 4
        )
        stats["equiv_dipole_max_am2"] = round(
            float(np.max(abs_anom) * (z_eff**3) / 200.0), 4
        )

    arrays: dict[str, np.ndarray] = {
        "t_s": t_arr.astype(np.float32),
        "x_m": east.astype(np.float32),
        "y_m": north.astype(np.float32),
        "z_m": up.astype(np.float32),
        "roll_deg": roll_deg.astype(np.float32),
        "pitch_deg": pitch_deg.astype(np.float32),
        "heading_deg": hdg_arr.astype(np.float32),
        "velocity_mps": vel_mps.astype(np.float32),
        "tmi_nt": tmi_arr.astype(np.float64),
        "tmi_anomaly_nt": tmi_anomaly.astype(np.float32),
        "sample_rate_hz": np.float64(fs_hz),
        "origin_lat_lon": np.array([lat0, lon0], dtype=np.float64),
    }
    if sensor_type == "sensys":
        arrays["b_vec_nt"] = np.column_stack(
            (
                np.asarray(bx_list, dtype=np.float32),
                np.asarray(by_list, dtype=np.float32),
                np.asarray(bz_list, dtype=np.float32),
            )
        )

    return {"arrays": arrays, "stats": stats}


def find_pawnee_raw_root(explicit_root: Path | None = None) -> Path | None:
    """Locate the local Pawnee Site 2 SPH Engineering dataset folder if available."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(explicit_root)
    candidates.extend(
        [
            _PROJECT_ROOT / "data" / "raw" / "pawnee",
            _PROJECT_ROOT.parent
            / "Atomic Total-Field vs Fluxgate Magnetometer Oklahoma State University",
        ]
    )
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


PAWNEE_FLIGHT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "magnimbus_1m",
        "quspin",
        "Capteur quantique (MagNIMBUS)/MagNIMBUS raw data/MagNIMBUS 1m/*-quspin.csv",
    ),
    (
        "magnimbus_50cm",
        "quspin",
        "Capteur quantique (MagNIMBUS)/MagNIMBUS raw data/MagNIMBUS 50cm/*-quspin.csv",
    ),
    (
        "magnimbus_20cm",
        "quspin",
        "Capteur quantique (MagNIMBUS)/MagNIMBUS raw data/MagNIMBUS 20cm/*-quspin.csv",
    ),
    (
        "magdrone_1m",
        "sensys",
        "Capteur classique (MagDrone R1)/SENSYS MagDrone R1 raw data/R1 1m/*-sensys.csv",
    ),
    (
        "magdrone_50cm",
        "sensys",
        "Capteur classique (MagDrone R1)/SENSYS MagDrone R1 raw data/R1 50cm/*-sensys.csv",
    ),
)


def extract_pawnee_dataset(
    raw_root: Path | None = None,
    *,
    output_dir: Path = PROCESSED_DATA_DIR,
    decimate: int = 10,
    full_rate_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract all 5 Pawnee Site 2 flights and write calibrated ``mine_catalog.json``.

    Args:
        raw_root: Optional explicit path to the raw SPH Engineering dataset folder.
        output_dir: Committed processed directory (default ``Simulator/data/processed``).
        decimate: Stride for compact committed .npz files (default 10 -> 25 Hz, < 2 MB total).
        full_rate_dir: Optional gitignored output directory for lossless 250 Hz .npz files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if full_rate_dir is not None:
        full_rate_dir.mkdir(parents=True, exist_ok=True)

    detected_root = find_pawnee_raw_root(raw_root)

    calibration: dict[str, Any] = {
        "site": "Pawnee Site 2, Oklahoma State University (DRC / SPH Engineering)",
        "reference": "Baur et al. (2023), 131 seeded targets on 25 x 10 m grid (0-20 cm depth)",
        "flights": {},
        "exported_flight_artifacts": [],
    }

    if detected_root is not None:
        for key, sensor_type, glob_pattern in PAWNEE_FLIGHT_SPECS:
            matches = sorted(detected_root.glob(glob_pattern))
            if not matches:
                continue

            parsed = load_sph_raw_csv(
                matches[0], sensor_type=sensor_type, decimate=decimate
            )
            calibration["flights"][key] = parsed["stats"]

            npz_name = f"pawnee_{key}.npz"
            npz_path = output_dir / npz_name
            np.savez_compressed(npz_path, **parsed["arrays"])
            calibration["exported_flight_artifacts"].append(
                {
                    "name": npz_name,
                    "sample_rate_hz": parsed["stats"]["sample_rate_hz"],
                    "size_kib": round(npz_path.stat().st_size / 1024.0, 1),
                }
            )

            if full_rate_dir is not None:
                parsed_full = load_sph_raw_csv(
                    matches[0], sensor_type=sensor_type, decimate=1
                )
                full_path = full_rate_dir / f"pawnee_{key}_250hz.npz"
                np.savez_compressed(full_path, **parsed_full["arrays"])
    else:
        calibration["note"] = (
            "Raw Pawnee Site 2 CSVs not found locally; catalog populated from "
            "engineering specifications and Baur et al. (2023) Appendix B."
        )

    catalog = catalog_to_dict(extra_calibration=calibration)
    catalog_path = output_dir / "mine_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract all 5 Pawnee Site 2 flights and calibrate mine_catalog.json."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional path to raw Pawnee Site 2 dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Compact committed output directory (default: Simulator/data/processed).",
    )
    parser.add_argument(
        "--decimate",
        type=int,
        default=10,
        help="Decimation stride for compact committed .npz files (default: 10 -> 25 Hz).",
    )
    parser.add_argument(
        "--full-rate-dir",
        type=Path,
        default=None,
        help="Optional gitignored directory to also export lossless 250 Hz .npz files.",
    )
    args = parser.parse_args()

    catalog = extract_pawnee_dataset(
        raw_root=args.raw_dir,
        output_dir=args.output_dir,
        decimate=args.decimate,
        full_rate_dir=args.full_rate_dir,
    )
    cal = catalog.get("pawnee_site2_calibration", {})
    flights = cal.get("flights", {})
    print(f"Wrote {args.output_dir / 'mine_catalog.json'} | extracted flights={len(flights)}")
    for name, st in flights.items():
        print(
            f"  - {name}: n={st['sample_count']} ({st['sample_rate_hz']} Hz), "
            f"AGL={st['agl_median_m']} m, TMI={st['tmi_median_nt']} nT, "
            f"anom p95={st['anomaly_p95_nt']} nT, p99={st['anomaly_p99_nt']} nT, "
            f"max={st['anomaly_max_nt']} nT"
        )
    for art in cal.get("exported_flight_artifacts", []):
        print(f"  -> {args.output_dir / art['name']} ({art['size_kib']} KiB)")
    if args.full_rate_dir is not None:
        for p in sorted(args.full_rate_dir.glob("*.npz")):
            print(f"  -> [250 Hz raw] {p} ({p.stat().st_size / 1024.0:.1f} KiB)")


if __name__ == "__main__":
    main()
