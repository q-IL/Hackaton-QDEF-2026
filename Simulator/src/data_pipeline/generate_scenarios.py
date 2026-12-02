"""Generate reproducible ground-truth scenario CSVs (gt_easy/medium/hard.csv).

Usage:
    python -m src.data_pipeline.generate_scenarios
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_pipeline.loader import PROCESSED_DATA_DIR, load_field
from src.env.dipoles import ScenarioDifficulty, generate_scenario


SCENARIO_SEEDS: dict[ScenarioDifficulty, int] = {
    "easy": 202601,
    "medium": 202602,
    "hard": 202603,
}


def generate_all_scenarios(
    *,
    field_name: str = "v0",
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[ScenarioDifficulty, Path]:
    """Generate and export gt_easy.csv, gt_medium.csv, and gt_hard.csv."""
    field_data = load_field(field_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[ScenarioDifficulty, Path] = {}

    for difficulty, seed in SCENARIO_SEEDS.items():
        out_csv = output_dir / f"gt_{difficulty}.csv"
        collection = generate_scenario(
            difficulty=difficulty,
            b0_vec=field_data.B0_vec,
            bounds_m=field_data.bounds_m,
            rng=np.random.default_rng(seed),
            export_csv_path=out_csv,
        )
        exported[difficulty] = out_csv
        size_kb = out_csv.stat().st_size / 1024.0
        print(
            f"Saved {out_csv} ({size_kb:.1f} KiB) | "
            f"mines={len(collection.mines)}, clutter={len(collection.clutter)}"
        )

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic ground-truth scenario CSVs (easy, medium, hard)."
    )
    parser.add_argument(
        "--field",
        default="v0",
        help="Processed background field preset ('v0' or 'v1') supplying B0_vec and bounds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory for gt_*.csv files.",
    )
    args = parser.parse_args()
    generate_all_scenarios(field_name=args.field, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
