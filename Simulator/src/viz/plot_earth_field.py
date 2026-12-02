"""Standalone 2D magnetic field plane plotter (Phase 1).

Strictly decoupled from ``src/env/``: imports matplotlib only here.

Examples:
    python -m src.viz.plot_earth_field --field v0 --z 1.0 --save field_v0_z1m.png
    python -m src.viz.plot_earth_field --preset paris_saclay --z 1.0 --diurnal --show
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import load_field
from src.env.constants import enu_to_fid
from src.env.earth import BackgroundFieldSource, DiurnalDriftSource, UniformEarthField
from src.env.world import MagneticEnvironment, PlaneSample


def _import_matplotlib(headless: bool) -> Any:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required for src/viz scripts. "
            "Install it with: pip install matplotlib"
        ) from exc
    if headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_plane_sample(
    sample: PlaneSample,
    b0_vec: np.ndarray,
    *,
    show_raw: bool = False,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot a 2x2 overview of ||B|| and ENU vector components on a horizontal plane."""
    plt = _import_matplotlib(headless=not show)

    b0_vec = np.asarray(b0_vec, dtype=np.float64)
    b0_mag, inc_deg, dec_deg = enu_to_fid(b0_vec)

    if show_raw:
        panels = [
            (sample.B_mag, r"Total Intensity $\|\mathbf{B}\|$ [nT]", "viridis", False),
            (sample.B_E, r"East Component $B_E$ [nT]", "RdBu_r", False),
            (sample.B_N, r"North Component $B_N$ [nT]", "RdBu_r", False),
            (sample.B_U, r"Up Component $B_U$ [nT]", "RdBu_r", False),
        ]
    else:
        panels = [
            (sample.B_mag - b0_mag, r"Total-Field Anomaly $\|\mathbf{B}\| - \|\mathbf{B}_0\|$ [nT]", "RdBu_r", True),
            (sample.B_E - b0_vec[0], r"East Anomaly $\Delta B_E$ [nT]", "RdBu_r", True),
            (sample.B_N - b0_vec[1], r"North Anomaly $\Delta B_N$ [nT]", "RdBu_r", True),
            (sample.B_U - b0_vec[2], r"Up Anomaly $\Delta B_U$ [nT]", "RdBu_r", True),
        ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), constrained_layout=True)
    extent = [
        float(sample.X[0, 0]),
        float(sample.X[0, -1]),
        float(sample.Y[0, 0]),
        float(sample.Y[-1, 0]),
    ]

    for ax, (grid, label, cmap, symmetric) in zip(axes.ravel(), panels, strict=True):
        kwargs: dict[str, Any] = {
            "origin": "lower",
            "extent": extent,
            "cmap": cmap,
            "aspect": "equal",
        }
        if symmetric:
            vmax = max(float(np.max(np.abs(grid))), 1e-6)
            kwargs["vmin"] = -vmax
            kwargs["vmax"] = vmax

        im = ax.imshow(grid, **kwargs)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("East x [m]")
        ax.set_ylabel("North y [m]")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88)
        cbar.set_label("nT")

    header = title or (
        f"Magnetic Field Plane (z = {sample.z:.2f} m AGL, t = {sample.t:.1f} s) — "
        f"||B0|| = {b0_mag:.1f} nT, I = {inc_deg:.2f}°, D = {dec_deg:.2f}°"
    )
    fig.suptitle(header, fontsize=12.5, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def build_environment_from_args(args: argparse.Namespace) -> tuple[MagneticEnvironment, np.ndarray]:
    """Construct the requested Phase 1 MagneticEnvironment and reference B0_vec."""
    if args.field is not None:
        field_data = load_field(args.field)
        env = field_data.to_environment(
            include_background=not args.no_bg,
            include_diurnal=args.diurnal,
        )
        return env, field_data.B0_vec

    earth = UniformEarthField.from_preset(args.preset)
    env = MagneticEnvironment()
    env.add_source(earth)
    if not args.no_bg:
        env.add_source(
            BackgroundFieldSource.synthetic(
                b0_vec=earth.B0_vec,
                seed=args.seed,
            )
        )
    if args.diurnal:
        env.add_source(DiurnalDriftSource.synthetic(b0_vec=earth.B0_vec, seed=args.seed + 1))
    return env, earth.B0_vec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot a 2D horizontal slice of the Phase 1 Earth magnetic environment."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--field",
        default="v0",
        help="Processed field preset ('v0', 'v1') or path to .npz (default: 'v0').",
    )
    source_group.add_argument(
        "--preset",
        default=None,
        help="Generate fresh synthetic Earth field from preset ('paris_saclay', 'pawnee_ok').",
    )
    parser.add_argument("--z", type=float, default=1.0, help="Altitude AGL in meters (default: 1.0).")
    parser.add_argument("--step", type=float, default=0.5, help="Sampling step in meters (default: 0.5).")
    parser.add_argument("--time", type=float, default=0.0, help="Timestamp t in seconds (default: 0.0).")
    parser.add_argument("--seed", type=int, default=2026, help="RNG seed for --preset mode.")
    parser.add_argument("--no-bg", action="store_true", help="Disable geological background source.")
    parser.add_argument("--diurnal", action="store_true", help="Enable diurnal drift source.")
    parser.add_argument("--raw", action="store_true", help="Plot absolute field instead of anomalies.")
    parser.add_argument("--save", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib window.")
    args = parser.parse_args()

    if args.preset is not None:
        args.field = None

    env, b0_vec = build_environment_from_args(args)
    sample = env.sample_plane(z=args.z, step=args.step, t=args.time)

    save_path = args.save
    if save_path is None and not args.show:
        save_path = Path("earth_field_plane.png")

    plot_plane_sample(
        sample=sample,
        b0_vec=b0_vec,
        show_raw=args.raw,
        save_path=save_path,
        show=args.show,
    )
    if save_path is not None:
        print(f"Saved plot to {save_path}")


if __name__ == "__main__":
    main()
