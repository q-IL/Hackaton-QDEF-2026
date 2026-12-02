"""Generate baseline mock magnetic field artifact (v0) using IGRF-14 / preset.

Creates ``data/processed/field_v0_mock.npz`` so teammates can integrate
immediately against the standardized .npz contract before raw USGS / Pawnee
datasets are processed in Phase 2.

Usage:
    python -m src.data_pipeline.extract_igrf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import PROCESSED_DATA_DIR, FieldData, save_field
from src.env.constants import DEFAULT_FIELD_SIZE_M
from src.env.earth import BackgroundFieldSource, UniformEarthField


def build_v0_mock_field(
    *,
    preset: str = "paris_saclay",
    bounds_m: tuple[float, float] = DEFAULT_FIELD_SIZE_M,
    grid_step_m: float = 0.5,
    bg_std_nt: float = 15.0,
    bg_corr_length_m: float = 8.0,
    noise_rms_nt: float = 0.5,
    seed: int = 2026,
    use_igrf: bool = True,
) -> FieldData:
    """Build a deterministic 100 x 100 m baseline v0 mock field dataset."""
    rng = np.random.default_rng(seed)

    earth = UniformEarthField.from_preset(preset, use_igrf=use_igrf)
    bg_source = BackgroundFieldSource.synthetic(
        x_bounds=(0.0, bounds_m[0]),
        y_bounds=(0.0, bounds_m[1]),
        step=grid_step_m,
        std_nt=bg_std_nt,
        corr_length_m=bg_corr_length_m,
        b0_vec=earth.B0_vec,
        vector_mode="anisotropic",
        rng=rng,
    )

    # High-frequency carrier/sensor residual separated from sigma >= 1 m background
    raw_noise = rng.standard_normal(bg_source.X.shape)
    sigma_cutoff_px = 1.0 / grid_step_m
    high_pass = raw_noise - gaussian_filter(raw_noise, sigma=sigma_cutoff_px, mode="reflect")
    hp_std = float(np.std(high_pass))
    noise_residual = (high_pass / hp_std * noise_rms_nt) if hp_std > 0.0 else np.zeros_like(raw_noise)

    return FieldData(
        X=bg_source.X,
        Y=bg_source.Y,
        B_bg_anomaly=bg_source.B_bg_grid,
        B0_vec=earth.B0_vec,
        noise_residual=noise_residual,
        grid_step_m=grid_step_m,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate baseline v0 mock magnetic field .npz artifact."
    )
    parser.add_argument(
        "--preset",
        default="paris_saclay",
        help="Earth preset name ('paris_saclay' or 'pawnee_ok').",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.5,
        help="Grid spacing in meters (default: 0.5 -> 201x201 grid).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Deterministic RNG seed (default: 2026).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_DIR / "field_v0_mock.npz",
        help="Output .npz path.",
    )
    parser.add_argument(
        "--no-igrf",
        action="store_true",
        help="Force analytical (F, I, D) fallback even if ppigrf is installed.",
    )
    args = parser.parse_args()

    field_data = build_v0_mock_field(
        preset=args.preset,
        grid_step_m=args.step,
        seed=args.seed,
        use_igrf=not args.no_igrf,
    )
    out_path = save_field(args.output, field_data)
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Saved {out_path} ({size_kb:.1f} KiB) | grid={field_data.X.shape} | "
        f"||B0||={np.linalg.norm(field_data.B0_vec):.1f} nT | "
        f"B_bg std={np.std(field_data.B_bg_anomaly):.2f} nT"
    )


if __name__ == "__main__":
    main()
