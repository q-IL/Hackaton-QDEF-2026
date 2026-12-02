"""Standalone Phase 3 drone flight & hybrid sensor visualizer (OPM + Fluxgate).

Modes:
    - ``hover`` (default): 360-deg hover yaw + ESC current step showing constant
      ||B_ENU||, shifted/tilted Fluxgate (Bx, By) ellipse, and step offset.
    - ``survey``: Mini lawn-mower survey over a Phase 2 minefield showing track,
      true ||B_ENU|| vs. raw OPM and raw Fluxgate readings, and ESC current I(t).

Strictly decoupled from ``src/env/``: imports matplotlib only here.

Examples:
    python Simulator/src/viz/plot_flight.py --mode hover --show
    python Simulator/src/viz/plot_flight.py --mode survey --scenario easy --show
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

from src.data_pipeline.loader import load_field, load_ground_truth
from src.env.earth import UniformEarthField
from src.env.platform import (
    DroneMagneticModel,
    DroneSimulator,
    generate_hover_yaw_trajectory,
    generate_lawnmower_trajectory,
)
from src.env.sensors import FluxgateSensor, HybridSensorSuite, OPMSensor
from src.env.world import MagneticEnvironment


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


def run_hover_demo(
    *,
    save_path: Path | None = None,
    show: bool = False,
) -> Any:
    """Plot 360-deg hover yaw verification with ESC current step."""
    plt = _import_matplotlib(headless=not show)

    earth = UniformEarthField.from_preset("paris_saclay")
    env = MagneticEnvironment(sources=[earth])
    traj = generate_hover_yaw_trajectory(
        pos_enu=(50.0, 50.0, 1.8),
        duration_s=12.0,
        sample_rate_hz=250.0,
        base_current_a=25.0,
        current_step_a=15.0,
        step_window_s=(5.0, 8.0),
    )

    suite = HybridSensorSuite(
        drone=DroneSimulator(DroneMagneticModel.typical_uav()),
        opm=OPMSensor.quspin_qtfm_gen2(),
        fluxgate=FluxgateSensor.sensys_fgm3d_75(),
    )
    res = suite.simulate_flight(env, traj, seed=2026)

    b_true_norm = res.opm_platform.B_true_scalar_nt
    b_ext_body = res.opm_platform.B_ext_body
    b_fg = res.fluxgate.b_vec_nt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel 1: Ideal circle vs raw Fluxgate shifted ellipse in (Bx, By)
    ax = axes[0]
    ax.plot(b_ext_body[:, 0], b_ext_body[:, 1], "--", lw=1.6, label="True rotated B_ext (circle)")
    ax.plot(b_fg[:, 0], b_fg[:, 1], lw=1.4, label="Raw Fluxgate (shifted ellipse + step)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Body-Frame Horizontal Trace (360° Yaw)")
    ax.set_xlabel("Body Bx [nT]")
    ax.set_ylabel("Body By [nT]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Constant ||B_ENU|| vs raw OPM & raw Fluxgate scalar magnitude
    ax = axes[1]
    b0_mag = earth.B0_mag
    ax.plot(traj.t_s, b_true_norm - b0_mag, "k--", lw=1.8, label="True ||B_ENU|| - ||B0|| (constant)")
    ax.plot(traj.t_s, res.opm.b_scalar_nt - b0_mag, lw=1.3, label="Raw OPM (QTFM Gen-2)")
    ax.plot(traj.t_s, res.fluxgate.b_mag_nt - b0_mag, lw=1.1, alpha=0.85, label="Raw Fluxgate ||B_FG||")
    ax.set_title("Scalar Field Perturbation During 360° Hover")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Anomaly vs ||B0|| [nT]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: ESC current step I(t)
    ax = axes[2]
    ax.plot(traj.t_s, traj.esc_current_a, color="#d62728", lw=1.6)
    ax.set_title("Motor / ESC Current I(t)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Current [A]")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Phase 3 Hover Verification: Constant ||B_ENU||, Fluxgate Ellipse & ESC Step Offset",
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


def run_survey_demo(
    *,
    scenario: str = "easy",
    field_name: str = "v0",
    save_path: Path | None = None,
    show: bool = False,
) -> Any:
    """Fly a 20 x 20 m lawn-mower patch over a Phase 2 minefield and plot hybrid telemetry."""
    plt = _import_matplotlib(headless=not show)

    field_data = load_field(field_name)
    dipoles = load_ground_truth(scenario)
    env = field_data.to_environment(include_background=True, include_diurnal=True, dipoles=dipoles)

    # Center a 20 x 20 m patch around the first AT mine so a strong target is crossed cleanly
    ref_mine = dipoles.mines[0].pos_enu
    x0 = float(np.clip(ref_mine[0] - 10.0, 0.0, 80.0))
    y0 = float(np.clip(ref_mine[1] - 10.0, 0.0, 80.0))

    traj = generate_lawnmower_trajectory(
        x_bounds=(x0, x0 + 20.0),
        y_bounds=(y0, y0 + 20.0),
        line_spacing_m=2.0,
        altitude_m=1.8,  # with -0.8 m boom -> ~1.0 m sensor AGL
        speed_mps=2.0,
        sample_rate_hz=100.0,
        seed=2026,
    )
    suite = HybridSensorSuite()
    res = suite.simulate_flight(env, traj, seed=2027)

    b0_mag = float(np.linalg.norm(field_data.B0_vec))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)

    # Panel 1: 2D survey track & mines in patch
    ax = axes[0]
    pos_s = res.opm_platform.pos_sensor_enu
    sc = ax.scatter(
        pos_s[:, 0],
        pos_s[:, 1],
        c=res.opm_platform.B_true_scalar_nt - b0_mag,
        s=3,
        cmap="RdBu_r",
        vmin=-40.0,
        vmax=40.0,
    )
    fig.colorbar(sc, ax=ax, label="True Δ||B|| [nT]", shrink=0.85)
    mines_in_patch = [
        m.pos_enu
        for m in dipoles.mines
        if x0 - 1 <= m.pos_enu[0] <= x0 + 21 and y0 - 1 <= m.pos_enu[1] <= y0 + 21
    ]
    if mines_in_patch:
        m_arr = np.vstack(mines_in_patch)
        ax.scatter(
            m_arr[:, 0], m_arr[:, 1], s=70, facecolors="none", edgecolors="lime", lw=1.8, label="Mines"
        )
        ax.legend(fontsize=8.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Lawn-Mower Sensor Track (20 × 20 m Patch)")
    ax.set_xlabel("East x [m]")
    ax.set_ylabel("North y [m]")

    # Panel 2: True ||B_ENU|| vs Raw OPM vs Raw Fluxgate
    ax = axes[1]
    ax.plot(traj.t_s, res.opm_platform.B_true_scalar_nt - b0_mag, "k-", lw=1.2, label="True ||B_ENU||")
    ax.plot(traj.t_s, res.opm.b_scalar_nt - b0_mag, lw=1.0, alpha=0.85, label="Raw OPM (QTFM)")
    ax.plot(traj.t_s, res.fluxgate.b_mag_nt - b0_mag, lw=0.9, alpha=0.75, label="Raw Fluxgate ||B||")
    ax.set_title("Uncompensated Sensor Time Series")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Anomaly vs ||B0|| [nT]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 3: Sensor altitude AGL & ESC current
    ax = axes[2]
    ax.plot(traj.t_s, pos_s[:, 2], color="#1f77b4", lw=1.1, label="Sensor AGL [m]")
    ax.set_ylabel("Sensor AGL [m]", color="#1f77b4")
    ax.set_xlabel("Time [s]")
    ax.set_title("AGL Jitter & Motor/ESC Current")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(traj.t_s, traj.esc_current_a, color="#d62728", lw=0.9, alpha=0.75, label="ESC I(t) [A]")
    ax2.set_ylabel("ESC Current [A]", color="#d62728")

    fig.suptitle(
        f"Phase 3 Hybrid Survey Demo (scenario='{scenario}', {traj.duration_s:.1f} s)",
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
        description="Visualize Phase 3 drone platform & hybrid OPM/Fluxgate sensor simulations."
    )
    parser.add_argument(
        "--mode",
        choices=("hover", "survey"),
        default="hover",
        help="Demo mode: 'hover' (360-deg yaw + ESC step) or 'survey' (lawn-mower over mines).",
    )
    parser.add_argument("--scenario", default="easy", help="Scenario for --mode survey.")
    parser.add_argument("--field", default="v0", help="Background field for --mode survey.")
    parser.add_argument("--save", type=Path, default=None, help="Optional PNG output path.")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib window.")
    args = parser.parse_args()

    save_path = args.save
    if save_path is None and not args.show:
        save_path = Path(f"flight_{args.mode}.png")

    if args.mode == "hover":
        run_hover_demo(save_path=save_path, show=args.show)
    else:
        run_survey_demo(scenario=args.scenario, field_name=args.field, save_path=save_path, show=args.show)

    if save_path is not None:
        print(f"Saved flight plot to {save_path}")


if __name__ == "__main__":
    main()
