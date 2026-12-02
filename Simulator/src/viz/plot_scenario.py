"""Standalone 2D minefield scenario visualizer (Phase 2).

Plots the total-field anomaly (||B|| - ||B0||) and vertical component anomaly
(Delta B_U) over the 100 x 100 m field with ground-truth mine markers and
optional clutter overlays.

Strictly decoupled from ``src/env/``: imports matplotlib only here.

Examples:
    python Simulator/src/viz/plot_scenario.py --scenario easy --z 1.0 --show
    python -m src.viz.plot_scenario --scenario medium --z 0.5 --save scenario_medium.png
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
from src.env.dipoles import DipoleCollection
from src.env.world import PlaneSample

CATEGORY_STYLES: dict[str, tuple[str, str, str]] = {
    "at_mine_tm62m": ("#d62728", "^", "AT mine (TM-62M)"),
    "ap_mine_ozm72": ("#ff7f0e", "s", "AP mine (OZM-72)"),
    "grenade_rgd5": ("#9467bd", "D", "Grenade / submunition"),
    "plastic_mine_m19": ("#2ca02c", "o", "Plastic mine (M19)"),
}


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


def plot_scenario_plane(
    sample: PlaneSample,
    b0_vec: np.ndarray,
    dipoles: DipoleCollection,
    *,
    scenario_label: str = "medium",
    show_clutter: bool = False,
    clip_nt: float = 50.0,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Render a side-by-side total-field anomaly & vertical anomaly map with targets."""
    plt = _import_matplotlib(headless=not show)

    b0_vec = np.asarray(b0_vec, dtype=np.float64)
    b0_mag = float(np.linalg.norm(b0_vec))

    tmi_anom = sample.B_mag - b0_mag
    bu_anom = sample.B_U - b0_vec[2]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), constrained_layout=True)
    extent = [
        float(sample.X[0, 0]),
        float(sample.X[0, -1]),
        float(sample.Y[0, 0]),
        float(sample.Y[-1, 0]),
    ]

    panels = [
        (tmi_anom, r"Total-Field Anomaly $\|\mathbf{B}\| - \|\mathbf{B}_0\|$ [nT]"),
        (bu_anom, r"Vertical Anomaly $\Delta B_U$ [nT]"),
    ]

    for ax, (grid, title) in zip(axes, panels, strict=True):
        vmax = float(clip_nt) if clip_nt > 0.0 else max(float(np.percentile(np.abs(grid), 99.5)), 1.0)
        im = ax.imshow(
            grid,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.86)
        cbar.set_label("nT (clipped)")

        if show_clutter and dipoles.clutter:
            c_xy = np.array([[c.pos_enu[0], c.pos_enu[1]] for c in dipoles.clutter])
            ax.scatter(
                c_xy[:, 0],
                c_xy[:, 1],
                s=6,
                c="black",
                alpha=0.25,
                linewidths=0.0,
                label=f"Clutter ({len(dipoles.clutter)})",
            )

        # Plot mines grouped by category
        for cat, (color, marker, label) in CATEGORY_STYLES.items():
            pts = [t.pos_enu for t in dipoles.mines if t.category == cat]
            if not pts:
                continue
            arr = np.vstack(pts)
            ax.scatter(
                arr[:, 0],
                arr[:, 1],
                s=52,
                facecolors="none",
                edgecolors=color,
                marker=marker,
                linewidths=1.6,
                label=f"{label} ({len(pts)})",
            )

        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("East x [m]")
        ax.set_ylabel("North y [m]")

    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.88)
    fig.suptitle(
        f"Phase 2 Scenario '{scenario_label}' at z = {sample.z:.2f} m AGL "
        f"(mines={len(dipoles.mines)}, clutter={len(dipoles.clutter)})",
        fontsize=12.5,
        fontweight="bold",
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot a 2D slice of a Phase 2 minefield + clutter scenario."
    )
    parser.add_argument(
        "--scenario",
        default="medium",
        help="Ground-truth preset ('easy', 'medium', 'hard') or path to gt_*.csv.",
    )
    parser.add_argument(
        "--field",
        default="v0",
        help="Background field preset ('v0', 'v1') or path to .npz (default: 'v0').",
    )
    parser.add_argument("--z", type=float, default=1.0, help="Survey altitude AGL [m] (default: 1.0).")
    parser.add_argument("--step", type=float, default=0.5, help="Grid sampling step [m] (default: 0.5).")
    parser.add_argument("--no-bg", action="store_true", help="Hide geological background.")
    parser.add_argument("--mines-only", action="store_true", help="Exclude clutter dipoles from field.")
    parser.add_argument("--show-clutter", action="store_true", help="Overlay clutter dots on plot.")
    parser.add_argument(
        "--clip",
        type=float,
        default=50.0,
        help="Symmetric color scale clip in nT (0 for auto 99.5th percentile; default: 50 nT).",
    )
    parser.add_argument("--save", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib window.")
    args = parser.parse_args()

    field_data = load_field(args.field)
    dipoles = load_ground_truth(args.scenario)
    active_dipoles = dipoles.mines_only() if args.mines_only else dipoles

    env = field_data.to_environment(
        include_background=not args.no_bg,
        dipoles=active_dipoles,
    )
    sample = env.sample_plane(z=args.z, step=args.step)

    save_path = args.save
    if save_path is None and not args.show:
        save_path = Path(f"scenario_{args.scenario}_z{args.z:.1f}m.png")

    plot_scenario_plane(
        sample=sample,
        b0_vec=field_data.B0_vec,
        dipoles=active_dipoles,
        scenario_label=str(args.scenario),
        show_clutter=args.show_clutter,
        clip_nt=args.clip,
        save_path=save_path,
        show=args.show,
    )
    if save_path is not None:
        print(f"Saved scenario plot to {save_path}")


if __name__ == "__main__":
    main()
