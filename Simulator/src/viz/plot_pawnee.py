"""Standalone visualizer for extracted Pawnee Site 2 real drone flights.

Displays either a single flight (2D flight track, gridded anomaly map, TMI time
series, and altitude/attitude telemetry) or a side-by-side comparison between
MagNIMBUS (Quantum OPM) and SENSYS MagDrone R1 (Classical Fluxgate).

Strictly decoupled from ``src/env/``: imports matplotlib only here.

Examples:
    python Simulator/src/viz/plot_pawnee.py --flight pawnee_magnimbus_50cm --show
    python Simulator/src/viz/plot_pawnee.py --flight pawnee_magdrone_1m --show
    python Simulator/src/viz/plot_pawnee.py --compare 50cm --show
    python Simulator/src/viz/plot_pawnee.py --compare 1m --save pawnee_compare_1m.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import load_flight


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


def _grid_flight_anomaly(
    x_m: np.ndarray,
    y_m: np.ndarray,
    anom_nt: np.ndarray,
    *,
    cell_m: float = 0.25,
    blanking_dist_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid scattered flight-line anomalies onto a regular 2D map with blanking distance."""
    valid = np.isfinite(x_m) & np.isfinite(y_m) & np.isfinite(anom_nt)
    xv = x_m[valid].astype(np.float64)
    yv = y_m[valid].astype(np.float64)
    av = anom_nt[valid].astype(np.float64)

    x_min, x_max = float(np.min(xv)), float(np.max(xv))
    y_min, y_max = float(np.min(yv)), float(np.max(yv))
    nx = max(int(round((x_max - x_min) / cell_m)) + 1, 10)
    ny = max(int(round((y_max - y_min) / cell_m)) + 1, 10)
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    pts = np.column_stack((xv, yv))
    grid = griddata(pts, av, (X, Y), method="linear")

    # Mask grid cells farther than blanking_dist_m from actual flight tracks
    tree = cKDTree(pts)
    dists, _ = tree.query(np.column_stack((X.ravel(), Y.ravel())))
    grid[dists.reshape(X.shape) > float(blanking_dist_m)] = np.nan
    return X, Y, grid


def plot_single_flight(
    flight_name: str,
    *,
    clip_nt: float = 0.0,
    cell_m: float = 0.25,
    save_path: Path | None = None,
    show: bool = False,
) -> Any:
    """Plot 2x2 diagnostic dashboard for one extracted Pawnee Site 2 flight."""
    plt = _import_matplotlib(headless=not show)
    fl = load_flight(flight_name)

    t_s = fl["t_s"]
    x_m = fl["x_m"]
    y_m = fl["y_m"]
    z_m = fl["z_m"]
    anom = fl["tmi_anomaly_nt"]
    tmi = fl["tmi_nt"]

    vmax = (
        float(clip_nt)
        if clip_nt > 0.0
        else max(float(np.nanpercentile(np.abs(anom), 98)), 5.0)
    )

    X, Y, grid = _grid_flight_anomaly(x_m, y_m, anom, cell_m=cell_m)
    extent = [float(X[0, 0]), float(X[0, -1]), float(Y[0, 0]), float(Y[-1, 0])]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    # 1. Raw flight track colored by anomaly
    ax = axes[0, 0]
    sc = ax.scatter(x_m, y_m, c=anom, s=2, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(sc, ax=ax, label="TMI Anomaly [nT]", shrink=0.86)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Flight Track (Detrended TMI Anomaly)")
    ax.set_xlabel("Local East x [m]")
    ax.set_ylabel("Local North y [m]")

    # 2. Interpolated 2D gridded anomaly map
    ax = axes[0, 1]
    im = ax.imshow(
        grid,
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="equal",
    )
    fig.colorbar(im, ax=ax, label="TMI Anomaly [nT]", shrink=0.86)
    ax.set_title(f"Gridded Magnetic Anomaly Map ({cell_m:.2f} m cell)")
    ax.set_xlabel("Local East x [m]")
    ax.set_ylabel("Local North y [m]")

    # 3. Time series of TMI anomaly (and raw components if present)
    ax = axes[1, 0]
    ax.plot(t_s, anom, lw=0.8, color="#1f77b4", label="TMI Anomaly [nT]")
    ax.set_ylim(-1.2 * vmax, 1.2 * vmax)
    ax.set_title(f"Detrended TMI Time Series (median TMI = {float(np.nanmedian(tmi)):.1f} nT)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Anomaly [nT]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 4. Altitude AGL + Roll / Pitch telemetry
    ax = axes[1, 1]
    ax.plot(t_s, z_m, lw=1.0, color="#2ca02c", label="Laser AGL [m]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Altitude AGL [m]", color="#2ca02c")
    ax.grid(True, alpha=0.3)
    if "roll_deg" in fl and np.any(np.isfinite(fl["roll_deg"])):
        ax2 = ax.twinx()
        ax2.plot(t_s, fl["roll_deg"], lw=0.7, alpha=0.7, color="#d62728", label="Roll [deg]")
        ax2.plot(t_s, fl["pitch_deg"], lw=0.7, alpha=0.7, color="#ff7f0e", label="Pitch [deg]")
        ax2.set_ylabel("Roll / Pitch [deg]", color="#d62728")
        ax2.legend(loc="upper right", fontsize=8.0)
    ax.set_title("Altitude AGL & Drone Attitude Telemetry")

    fs = float(fl["sample_rate_hz"]) if "sample_rate_hz" in fl else 25.0
    fig.suptitle(
        f"Pawnee Site 2 Real Flight: {flight_name} (n={len(t_s)}, {fs:.0f} Hz, "
        f"p95={float(np.nanpercentile(np.abs(anom), 95)):.1f} nT, "
        f"p99={float(np.nanpercentile(np.abs(anom), 99)):.1f} nT)",
        fontsize=12.5,
        fontweight="bold",
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_quantum_vs_fluxgate(
    altitude: str = "50cm",
    *,
    clip_nt: float = 0.0,
    cell_m: float = 0.25,
    save_path: Path | None = None,
    show: bool = False,
) -> Any:
    """Side-by-side comparison of MagNIMBUS (Quantum OPM) vs. MagDrone R1 (Fluxgate)."""
    plt = _import_matplotlib(headless=not show)
    opm = load_flight(f"pawnee_magnimbus_{altitude}")
    fg = load_flight(f"pawnee_magdrone_{altitude}")

    vmax = (
        float(clip_nt)
        if clip_nt > 0.0
        else max(
            float(np.nanpercentile(np.abs(opm["tmi_anomaly_nt"]), 98)),
            float(np.nanpercentile(np.abs(fg["tmi_anomaly_nt"]), 98)),
            5.0,
        )
    )

    X_o, Y_o, G_o = _grid_flight_anomaly(
        opm["x_m"], opm["y_m"], opm["tmi_anomaly_nt"], cell_m=cell_m
    )
    X_f, Y_f, G_f = _grid_flight_anomaly(
        fg["x_m"], fg["y_m"], fg["tmi_anomaly_nt"], cell_m=cell_m
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), constrained_layout=True)

    for ax, X, Y, G, title in (
        (axes[0], X_o, Y_o, G_o, f"Quantum OPM — MagNIMBUS ({altitude})"),
        (axes[1], X_f, Y_f, G_f, f"Classical Fluxgate — MagDrone R1 ({altitude})"),
    ):
        ext = [float(X[0, 0]), float(X[0, -1]), float(Y[0, 0]), float(Y[-1, 0])]
        im = ax.imshow(
            G, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal"
        )
        fig.colorbar(im, ax=ax, label="TMI Anomaly [nT]", shrink=0.84)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Local East x [m]")
        ax.set_ylabel("Local North y [m]")

    # Panel 3: Distribution of |anomaly|
    ax = axes[2]
    bins = np.linspace(0.0, vmax, 60)
    ax.hist(
        np.abs(opm["tmi_anomaly_nt"]),
        bins=bins,
        density=True,
        alpha=0.55,
        label="MagNIMBUS (OPM)",
    )
    ax.hist(
        np.abs(fg["tmi_anomaly_nt"]),
        bins=bins,
        density=True,
        alpha=0.55,
        label="MagDrone R1 (Fluxgate)",
    )
    ax.set_title("|Anomaly| Amplitude Distribution")
    ax.set_xlabel("|TMI Anomaly| [nT]")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle(
        f"Pawnee Site 2 Real Field Comparison ({altitude} AGL): Quantum OPM vs. Classical Fluxgate",
        fontsize=12.5,
        fontweight="bold",
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize extracted Pawnee Site 2 real magnetometer flights."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--flight",
        default="pawnee_magnimbus_50cm",
        help=(
            "Flight preset ('pawnee_magnimbus_1m', 'pawnee_magnimbus_50cm', "
            "'pawnee_magnimbus_20cm', 'pawnee_magdrone_1m', 'pawnee_magdrone_50cm') "
            "or explicit path to any .npz file."
        ),
    )
    group.add_argument(
        "--compare",
        choices=("1m", "50cm"),
        default=None,
        help="Side-by-side Quantum OPM vs Classical Fluxgate comparison at 1m or 50cm.",
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=0.0,
        help="Color scale clip in nT (0 = auto 98th percentile).",
    )
    parser.add_argument("--cell", type=float, default=0.25, help="Grid cell size [m] (default: 0.25).")
    parser.add_argument("--save", type=Path, default=None, help="Save PNG path.")
    parser.add_argument("--show", action="store_true", help="Show interactive matplotlib window.")
    args = parser.parse_args()

    save_path = args.save
    if save_path is None and not args.show:
        tag = f"compare_{args.compare}" if args.compare else Path(args.flight).stem
        save_path = Path(f"pawnee_{tag}.png")

    if args.compare is not None:
        plot_quantum_vs_fluxgate(
            altitude=args.compare,
            clip_nt=args.clip,
            cell_m=args.cell,
            save_path=save_path,
            show=args.show,
        )
    else:
        plot_single_flight(
            flight_name=args.flight,
            clip_nt=args.clip,
            cell_m=args.cell,
            save_path=save_path,
            show=args.show,
        )

    if save_path is not None:
        print(f"Saved plot to {save_path}")


if __name__ == "__main__":
    main()
