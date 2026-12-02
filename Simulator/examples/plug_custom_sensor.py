"""Example: Plugging teammate sensor programs into the Simulator testbench.

Shows how teammates can connect their own magnetometer code — taking a 3D
magnetic field vector B = [Bx, By, Bz] [nT] at a point and outputting its
reading — and benchmark it side-by-side against our reference OPM & Fluxgate.

Run directly from anywhere (or hit Run in VS Code):
    python Simulator/examples/plug_custom_sensor.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import load_field, load_ground_truth
from src.env import (
    CallableSensor,
    MagneticSensor,
    SensorTestBench,
    format_comparison_table,
    generate_lawnmower_trajectory,
)


# ---------------------------------------------------------------------------
# Option A: Wrap any plain Python function  B [nT] -> reading [nT]
# ---------------------------------------------------------------------------
def teammate_scalar_opm(b_nt: np.ndarray, rng: np.random.Generator | None = None) -> float:
    """Minimal scalar sensor: takes B = [Bx, By, Bz] (nT), outputs |B| + noise."""
    gen = rng if rng is not None else np.random.default_rng()
    return float(np.linalg.norm(b_nt) + gen.normal(0.0, 0.08))


# ---------------------------------------------------------------------------
# Option B: Subclass MagneticSensor for stateful / custom physical models
# ---------------------------------------------------------------------------
class TeammateVectorSensor(MagneticSensor):
    """Minimal 3-axis vector sensor: takes B = [Bx, By, Bz] (nT), outputs 3-vector."""

    def __init__(self, bias_nt: tuple[float, float, float] = (1.5, -1.0, 0.5)) -> None:
        super().__init__(name="team_vector_v1", output_type="vector")
        self.bias_nt = np.asarray(bias_nt, dtype=np.float64)

    def read_point(
        self,
        b_field_nt: np.ndarray,
        t: float = 0.0,
        **context: Any,
    ) -> np.ndarray:
        rng = context.get("rng") or np.random.default_rng()
        return b_field_nt + self.bias_nt + rng.normal(0.0, 0.15, size=3)


def main() -> None:
    # 1. Load physical world (Earth + geological background + Phase 2 mines)
    field_data = load_field("v0")
    dipoles = load_ground_truth("easy").mines_only()
    env = field_data.to_environment(include_background=True, dipoles=dipoles)

    bench = SensorTestBench(env=env)

    # Wrap Option A function and instantiate Option B class
    custom_opm = CallableSensor(
        teammate_scalar_opm, name="team_opm_v1", output_type="scalar"
    )
    custom_vec = TeammateVectorSensor()

    # 2. Single-point query right above the first buried mine
    mine_xy = dipoles.mines[0].pos_enu[:2]
    pt = (float(mine_xy[0]), float(mine_xy[1]), 1.0)
    pt_res = bench.run_point(custom_opm, pos_enu=pt, t=0.0, rng=np.random.default_rng(1))
    print(
        f"Single-point test at {pt}:\n"
        f"  True B_ENU   = {np.round(pt_res['b_true_enu_nt'], 2)} nT "
        f"(||B|| = {pt_res['b_true_scalar_nt']:.2f} nT)\n"
        f"  Sensor out   = {pt_res['reading_nt']:.2f} nT "
        f"(error = {pt_res['scalar_error_nt']:+.3f} nT)\n"
    )

    # 3. Flight comparison alongside reference benchmark sensors
    #    - frame='enu'  tests pure sensor response to the true external field
    #    - frame='body' adds drone rotations, lever arm, and motor/ESC interference
    traj = generate_lawnmower_trajectory(
        x_bounds=(max(0.0, mine_xy[0] - 4.0), min(100.0, mine_xy[0] + 4.0)),
        y_bounds=(max(0.0, mine_xy[1] - 4.0), min(100.0, mine_xy[1] + 4.0)),
        line_spacing_m=2.0,
        altitude_m=1.8,
        speed_mps=2.0,
        sample_rate_hz=50.0,
        seed=2026,
    )

    print("=== Pure External Field Comparison (frame='enu') ===")
    res_enu = bench.compare(
        [custom_opm, custom_vec],
        traj,
        frame="enu",
        include_benchmarks=True,
        seed=42,
    )
    print(format_comparison_table(res_enu))

    print("\n=== Drone-Mounted Comparison (frame='body', with UAV interference) ===")
    res_body = bench.compare(
        [custom_opm, custom_vec],
        traj,
        frame="body",
        include_benchmarks=True,
        seed=42,
    )
    print(format_comparison_table(res_body))


if __name__ == "__main__":
    main()
