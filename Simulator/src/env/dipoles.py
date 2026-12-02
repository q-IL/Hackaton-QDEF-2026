"""Magnetic dipole targets (buried mines + clutter) and scenario generation (Phase 2).

Physics:
    Point magnetic dipole field in ENU coordinates [nT], with
    mu_0 / (4 * pi) = 100 nT*m/A and singularity clamp r >= 1e-3 m:

        B_dip(r) = 100 * (3 * (m . r) * r / r^5 - m / r^3)

    where r = pos_query - pos_target [m] and m = m_induced + m_remanent [A*m^2].

Strict layer separation: zero matplotlib or plotting imports.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from .constants import (
    DEFAULT_FIELD_SIZE_M,
    DIPOLE_MIN_RADIUS_M,
    MU_0_OVER_4PI_NT,
)
from .world import FieldSource, validate_positions

ScenarioDifficulty = Literal["easy", "medium", "hard"]

GROUND_TRUTH_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "target_id",
    "category",
    "is_mine",
    "x_m",
    "y_m",
    "z_m",
    "depth_m",
    "mx_ind",
    "my_ind",
    "mz_ind",
    "mx_rem",
    "my_rem",
    "mz_rem",
    "mx_tot",
    "my_tot",
    "mz_tot",
    "m_mag_am2",
)


@dataclass(frozen=True)
class TargetSpec:
    """Physical dipole-moment and burial statistics for a target class."""

    category: str
    display_name: str
    is_mine: bool
    moment_min_am2: float
    moment_max_am2: float
    depth_min_m: float
    depth_max_m: float
    remanence_ratio_min: float  # Koenigsberger ratio Q = |m_rem| / |m_ind| (or 1.0 for pure remanent)
    remanence_ratio_max: float
    r_5nt_m: float | None = None
    pawnee_reference: str = ""
    pure_remanent: bool = False


TARGET_CATALOG: Final[dict[str, TargetSpec]] = {
    "at_mine_tm62m": TargetSpec(
        category="at_mine_tm62m",
        display_name="Metallic AT mine (TM-62M)",
        is_mine=True,
        moment_min_am2=0.55,
        moment_max_am2=1.10,
        depth_min_m=0.05,
        depth_max_m=0.20,
        remanence_ratio_min=0.05,
        remanence_ratio_max=0.35,
        r_5nt_m=2.8,
        pawnee_reference="M12 A1 Anti-tank practice mine (A25, 4200 g, 12 cm depth)",
    ),
    "ap_mine_ozm72": TargetSpec(
        category="ap_mine_ozm72",
        display_name="Metallic AP mine (OZM-72)",
        is_mine=True,
        moment_min_am2=0.055,
        moment_max_am2=0.110,
        depth_min_m=0.02,
        depth_max_m=0.12,
        remanence_ratio_min=0.10,
        remanence_ratio_max=0.50,
        r_5nt_m=1.3,
        pawnee_reference="POMZ-2M (B19, 1198 g) / M2A3 bounding landmine (E7, 840 g)",
    ),
    "grenade_rgd5": TargetSpec(
        category="grenade_rgd5",
        display_name="Grenade / submunition (RGD-5 / M42)",
        is_mine=True,
        moment_min_am2=0.003,
        moment_max_am2=0.006,
        depth_min_m=0.0,
        depth_max_m=0.08,
        remanence_ratio_min=0.15,
        remanence_ratio_max=0.70,
        r_5nt_m=0.5,
        pawnee_reference="M42/M46 submunitions (C17-C20, ~210 g) & M228 grenades (B1-B15, ~480 g)",
    ),
    "plastic_mine_m19": TargetSpec(
        category="plastic_mine_m19",
        display_name="Minimum-metal / plastic mine (M19 / AP)",
        is_mine=True,
        moment_min_am2=1.0e-4,
        moment_max_am2=5.0e-3,
        depth_min_m=0.0,
        depth_max_m=0.12,
        remanence_ratio_min=0.10,
        remanence_ratio_max=0.60,
        r_5nt_m=0.25,
        pawnee_reference="PMN (D22, 248 g), VS-1.6 (F5), TS-50 (D24), PFM-1 (D1-D18)",
    ),
    "clutter": TargetSpec(
        category="clutter",
        display_name="Shallow ferrous clutter",
        is_mine=False,
        moment_min_am2=1.0e-3,
        moment_max_am2=3.0e-2,
        depth_min_m=0.0,
        depth_max_m=0.10,
        remanence_ratio_min=1.0,
        remanence_ratio_max=1.0,
        r_5nt_m=None,
        pawnee_reference="Ferrous shrapnel & metallic scrap (F11, F13, F17, F19, F21, F23)",
        pure_remanent=True,
    ),
}


@dataclass(frozen=True)
class DipoleTarget:
    """Single buried magnetic dipole target (mine or metallic clutter) in ENU."""

    target_id: str
    category: str
    is_mine: bool
    pos_enu: np.ndarray  # [x, y, z] in meters (z <= 0 for buried/surface targets)
    m_induced: np.ndarray  # Induced moment [A*m^2] along b0_hat
    m_remanent: np.ndarray  # Remanent moment [A*m^2] in arbitrary ENU direction

    def __post_init__(self) -> None:
        pos = np.asarray(self.pos_enu, dtype=np.float64)
        m_ind = np.asarray(self.m_induced, dtype=np.float64)
        m_rem = np.asarray(self.m_remanent, dtype=np.float64)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"pos_enu must be finite (3,), got {pos}")
        if m_ind.shape != (3,) or not np.all(np.isfinite(m_ind)):
            raise ValueError(f"m_induced must be finite (3,), got {m_ind}")
        if m_rem.shape != (3,) or not np.all(np.isfinite(m_rem)):
            raise ValueError(f"m_remanent must be finite (3,), got {m_rem}")
        object.__setattr__(self, "pos_enu", pos.copy())
        object.__setattr__(self, "m_induced", m_ind.copy())
        object.__setattr__(self, "m_remanent", m_rem.copy())

    @property
    def m_total(self) -> np.ndarray:
        """Total dipole moment m = m_induced + m_remanent [A*m^2]."""
        return self.m_induced + self.m_remanent

    @property
    def m_mag(self) -> float:
        """Magnitude of total magnetic dipole moment ||m|| [A*m^2]."""
        return float(np.linalg.norm(self.m_total))

    @property
    def depth_m(self) -> float:
        """Burial depth below z = 0 ground plane [m] (positive downward)."""
        return float(-self.pos_enu[2])


def _sample_unit_sphere(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw n isotropic unit vectors on S^2."""
    vecs = rng.standard_normal((n, 3))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    # Guard against astronomically unlikely zero draw
    zero_mask = (norms[:, 0] == 0.0)
    if np.any(zero_mask):
        vecs[zero_mask] = np.array([0.0, 0.0, 1.0])
        norms[zero_mask] = 1.0
    return vecs / norms


def _sample_log_uniform(
    rng: np.random.Generator, low: float, high: float, size: int
) -> np.ndarray:
    """Draw log-uniform positive samples in [low, high]."""
    if low <= 0.0 or high < low:
        raise ValueError(f"Invalid log-uniform range [{low}, {high}]")
    if math.isclose(low, high):
        return np.full(size, low, dtype=np.float64)
    return np.exp(rng.uniform(math.log(low), math.log(high), size=size))


class DipoleCollection(FieldSource):
    """Vectorized collection of point magnetic dipoles (mines and clutter) in ENU.

    Uses chunked NumPy broadcasting so querying large planes (e.g. 201x201 points)
    against thousands of clutter dipoles remains exact, fast, and memory-bounded.
    """

    def __init__(
        self,
        targets: Sequence[DipoleTarget] = (),
        *,
        name: str = "dipoles",
        enabled: bool = True,
        min_radius_m: float = DIPOLE_MIN_RADIUS_M,
        chunk_elements: int = 250_000,
    ) -> None:
        super().__init__(name=name, enabled=enabled)
        if min_radius_m <= 0.0:
            raise ValueError(f"min_radius_m must be positive, got {min_radius_m}")
        self._targets: tuple[DipoleTarget, ...] = tuple(targets)
        self._min_radius_m: float = float(min_radius_m)
        self._chunk_elements: int = max(int(chunk_elements), 1024)

        if self._targets:
            self._positions = np.ascontiguousarray(
                np.vstack([t.pos_enu for t in self._targets]), dtype=np.float64
            )
            self._moments = np.ascontiguousarray(
                np.vstack([t.m_total for t in self._targets]), dtype=np.float64
            )
        else:
            self._positions = np.empty((0, 3), dtype=np.float64)
            self._moments = np.empty((0, 3), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._targets)

    @property
    def targets(self) -> tuple[DipoleTarget, ...]:
        """All dipole targets (mines + clutter)."""
        return self._targets

    @property
    def positions_enu(self) -> np.ndarray:
        """Dipole positions [m] in ENU, shape (M, 3)."""
        return self._positions.copy()

    @property
    def moments_am2(self) -> np.ndarray:
        """Total dipole moments [A*m^2] in ENU, shape (M, 3)."""
        return self._moments.copy()

    @property
    def mines(self) -> tuple[DipoleTarget, ...]:
        """Subset of targets flagged as mines (is_mine=True)."""
        return tuple(t for t in self._targets if t.is_mine)

    @property
    def clutter(self) -> tuple[DipoleTarget, ...]:
        """Subset of targets flagged as clutter (is_mine=False)."""
        return tuple(t for t in self._targets if not t.is_mine)

    def mines_only(self, name: str = "mines") -> DipoleCollection:
        """Return a new DipoleCollection containing only mine targets."""
        return DipoleCollection(self.mines, name=name, enabled=self.enabled)

    def clutter_only(self, name: str = "clutter") -> DipoleCollection:
        """Return a new DipoleCollection containing only clutter targets."""
        return DipoleCollection(self.clutter, name=name, enabled=self.enabled)

    @classmethod
    def from_arrays(
        cls,
        positions_enu: np.ndarray,
        moments_am2: np.ndarray,
        *,
        categories: Sequence[str] | None = None,
        is_mine: Sequence[bool] | bool = True,
        target_ids: Sequence[str] | None = None,
        name: str = "dipoles",
        enabled: bool = True,
    ) -> DipoleCollection:
        """Construct a DipoleCollection directly from (M, 3) position and moment arrays."""
        pos = validate_positions(positions_enu)
        mom = np.asarray(moments_am2, dtype=np.float64)
        if mom.shape != pos.shape:
            raise ValueError(
                f"moments_am2 must match positions_enu shape {pos.shape}, got {mom.shape}"
            )
        m_count = pos.shape[0]
        if isinstance(is_mine, bool):
            mine_flags = [is_mine] * m_count
        else:
            mine_flags = [bool(v) for v in is_mine]
            if len(mine_flags) != m_count:
                raise ValueError("is_mine sequence length must match number of dipoles")

        cats = list(categories) if categories is not None else ["custom"] * m_count
        ids = (
            list(target_ids)
            if target_ids is not None
            else [f"T{i + 1:04d}" for i in range(m_count)]
        )
        if len(cats) != m_count or len(ids) != m_count:
            raise ValueError("categories and target_ids lengths must match number of dipoles")

        zero_vec = np.zeros(3, dtype=np.float64)
        targets = [
            DipoleTarget(
                target_id=ids[i],
                category=cats[i],
                is_mine=mine_flags[i],
                pos_enu=pos[i],
                m_induced=zero_vec,
                m_remanent=mom[i],
            )
            for i in range(m_count)
        ]
        return cls(targets=targets, name=name, enabled=enabled)

    def field_at(self, pos_enu: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Compute superposed 3D ENU magnetic field [nT] from all dipoles."""
        pos = validate_positions(pos_enu)
        n_pts = pos.shape[0]
        m_count = self._positions.shape[0]
        if n_pts == 0 or m_count == 0:
            return np.zeros((n_pts, 3), dtype=np.float64)

        out = np.zeros((n_pts, 3), dtype=np.float64)
        r_min_sq = self._min_radius_m * self._min_radius_m
        dip_pos = self._positions  # (M, 3)
        dip_mom = self._moments  # (M, 3)

        # Keep temporary (chunk_n, M, 3) arrays compact in L2/L3 cache
        chunk_n = max(1, self._chunk_elements // m_count)

        for start in range(0, n_pts, chunk_n):
            end = min(start + chunk_n, n_pts)
            # r_vec: (C, M, 3)
            r_vec = pos[start:end, None, :] - dip_pos[None, :, :]
            r_sq = np.einsum("cmk,cmk->cm", r_vec, r_vec)
            np.maximum(r_sq, r_min_sq, out=r_sq)
            inv_r = 1.0 / np.sqrt(r_sq)
            inv_r3 = inv_r / r_sq
            inv_r5 = inv_r3 / r_sq

            m_dot_r = np.einsum("mk,cmk->cm", dip_mom, r_vec)
            coeff_r = 3.0 * m_dot_r * inv_r5  # (C, M)

            # Sum over dipoles M -> (C, 3)
            b_chunk = (
                np.einsum("cm,cmk->ck", coeff_r, r_vec)
                - np.einsum("cm,mk->ck", inv_r3, dip_mom)
            )
            out[start:end] = MU_0_OVER_4PI_NT * b_chunk

        return out

    def to_csv(self, path: str | Path) -> Path:
        """Export ground-truth target table to standardized CSV."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=GROUND_TRUTH_CSV_COLUMNS)
            writer.writeheader()
            for tgt in self._targets:
                m_tot = tgt.m_total
                writer.writerow(
                    {
                        "target_id": tgt.target_id,
                        "category": tgt.category,
                        "is_mine": int(tgt.is_mine),
                        "x_m": f"{tgt.pos_enu[0]:.6f}",
                        "y_m": f"{tgt.pos_enu[1]:.6f}",
                        "z_m": f"{tgt.pos_enu[2]:.6f}",
                        "depth_m": f"{tgt.depth_m:.6f}",
                        "mx_ind": f"{tgt.m_induced[0]:.8e}",
                        "my_ind": f"{tgt.m_induced[1]:.8e}",
                        "mz_ind": f"{tgt.m_induced[2]:.8e}",
                        "mx_rem": f"{tgt.m_remanent[0]:.8e}",
                        "my_rem": f"{tgt.m_remanent[1]:.8e}",
                        "mz_rem": f"{tgt.m_remanent[2]:.8e}",
                        "mx_tot": f"{m_tot[0]:.8e}",
                        "my_tot": f"{m_tot[1]:.8e}",
                        "mz_tot": f"{m_tot[2]:.8e}",
                        "m_mag_am2": f"{tgt.m_mag:.8e}",
                    }
                )
        return out_path

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        name: str = "dipoles",
        enabled: bool = True,
    ) -> DipoleCollection:
        """Load a DipoleCollection from a ground-truth CSV exported by to_csv()."""
        in_path = Path(path)
        targets: list[DipoleTarget] = []
        with in_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                targets.append(
                    DipoleTarget(
                        target_id=row["target_id"],
                        category=row["category"],
                        is_mine=bool(int(row["is_mine"])),
                        pos_enu=np.array(
                            [float(row["x_m"]), float(row["y_m"]), float(row["z_m"])],
                            dtype=np.float64,
                        ),
                        m_induced=np.array(
                            [
                                float(row["mx_ind"]),
                                float(row["my_ind"]),
                                float(row["mz_ind"]),
                            ],
                            dtype=np.float64,
                        ),
                        m_remanent=np.array(
                            [
                                float(row["mx_rem"]),
                                float(row["my_rem"]),
                                float(row["mz_rem"]),
                            ],
                            dtype=np.float64,
                        ),
                    )
                )
        return cls(targets=targets, name=name, enabled=enabled)


@dataclass(frozen=True)
class ScenarioPreset:
    """Mine composition and clutter density preset for reproducible testbed runs."""

    difficulty: ScenarioDifficulty
    description: str
    mine_counts: dict[str, int]
    clutter_density_per_m2: float
    min_mine_spacing_m: float
    edge_margin_m: float


SCENARIO_PRESETS: Final[dict[ScenarioDifficulty, ScenarioPreset]] = {
    "easy": ScenarioPreset(
        difficulty="easy",
        description="High-SNR metallic AT/AP mines with sparse shallow clutter (0.05/m^2).",
        mine_counts={
            "at_mine_tm62m": 8,
            "ap_mine_ozm72": 7,
            "grenade_rgd5": 0,
            "plastic_mine_m19": 0,
        },
        clutter_density_per_m2=0.05,
        min_mine_spacing_m=6.0,
        edge_margin_m=5.0,
    ),
    "medium": ScenarioPreset(
        difficulty="medium",
        description="Mixed AT/AP/grenade/plastic mines with moderate clutter (0.15/m^2).",
        mine_counts={
            "at_mine_tm62m": 6,
            "ap_mine_ozm72": 8,
            "grenade_rgd5": 7,
            "plastic_mine_m19": 4,
        },
        clutter_density_per_m2=0.15,
        min_mine_spacing_m=5.0,
        edge_margin_m=5.0,
    ),
    "hard": ScenarioPreset(
        difficulty="hard",
        description="Small grenades & minimum-metal plastic mines in dense clutter (0.30/m^2).",
        mine_counts={
            "at_mine_tm62m": 4,
            "ap_mine_ozm72": 7,
            "grenade_rgd5": 12,
            "plastic_mine_m19": 12,
        },
        clutter_density_per_m2=0.30,
        min_mine_spacing_m=4.0,
        edge_margin_m=4.0,
    ),
}


def _place_well_separated_xy(
    n_points: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_spacing_m: float,
    rng: np.random.Generator,
    max_attempts_per_point: int = 500,
) -> np.ndarray:
    """Sample n_points 2D positions enforcing minimum pairwise Euclidean separation."""
    placed: list[np.ndarray] = []
    min_sq = min_spacing_m * min_spacing_m
    for _ in range(n_points):
        for _attempt in range(max_attempts_per_point):
            candidate = np.array(
                [rng.uniform(*x_range), rng.uniform(*y_range)], dtype=np.float64
            )
            if not placed:
                placed.append(candidate)
                break
            dists_sq = np.sum((np.vstack(placed) - candidate) ** 2, axis=1)
            if float(np.min(dists_sq)) >= min_sq:
                placed.append(candidate)
                break
        else:
            raise RuntimeError(
                f"Could not place {n_points} mines with min_spacing_m={min_spacing_m} "
                f"inside x={x_range}, y={y_range}."
            )
    return np.vstack(placed) if placed else np.empty((0, 2), dtype=np.float64)


def generate_scenario(
    difficulty: ScenarioDifficulty = "medium",
    *,
    b0_vec: np.ndarray,
    bounds_m: tuple[float, float] = DEFAULT_FIELD_SIZE_M,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    clutter_density_per_m2: float | None = None,
    mine_counts: dict[str, int] | None = None,
    export_csv_path: str | Path | None = None,
    name: str | None = None,
) -> DipoleCollection:
    """Generate a reproducible minefield + clutter DipoleCollection.

    Args:
        difficulty: One of 'easy', 'medium', 'hard'.
        b0_vec: Ambient Earth magnetic vector [B_E, B_N, B_U] in nT; used to align
            induced dipole moments along b0_hat = B0_vec / ||B0_vec||.
        bounds_m: Domain dimensions (Lx, Ly) in meters (default 100 x 100 m).
        rng: Explicit np.random.Generator for full reproducibility.
        seed: Optional integer seed (used only when rng is None).
        clutter_density_per_m2: Optional override for clutter density [items/m^2].
        mine_counts: Optional override mapping target category -> count.
        export_csv_path: If given, exports the generated ground-truth CSV here.
        name: Optional FieldSource name (defaults to f"scenario_{difficulty}").

    Returns:
        DipoleCollection containing both mines and shallow clutter.
    """
    if difficulty not in SCENARIO_PRESETS:
        raise ValueError(
            f"Unknown difficulty {difficulty!r}. Expected one of {tuple(SCENARIO_PRESETS)}."
        )
    preset = SCENARIO_PRESETS[difficulty]
    generator = rng if rng is not None else np.random.default_rng(seed)

    b0_arr = np.asarray(b0_vec, dtype=np.float64)
    if b0_arr.shape != (3,) or np.linalg.norm(b0_arr) <= 0.0:
        raise ValueError(f"b0_vec must be a non-zero (3,) ENU vector, got {b0_vec!r}")
    b0_hat = b0_arr / float(np.linalg.norm(b0_arr))

    lx, ly = float(bounds_m[0]), float(bounds_m[1])
    margin = min(preset.edge_margin_m, 0.2 * min(lx, ly))
    counts = dict(preset.mine_counts) if mine_counts is None else dict(mine_counts)

    # Build ordered mine categories
    mine_categories: list[str] = []
    for cat, count in counts.items():
        if cat not in TARGET_CATALOG:
            raise KeyError(f"Unknown mine category {cat!r} in TARGET_CATALOG")
        if count < 0:
            raise ValueError(f"Mine count for {cat!r} must be >= 0, got {count}")
        mine_categories.extend([cat] * int(count))

    n_mines = len(mine_categories)
    mine_xy = _place_well_separated_xy(
        n_points=n_mines,
        x_range=(margin, lx - margin),
        y_range=(margin, ly - margin),
        min_spacing_m=preset.min_mine_spacing_m,
        rng=generator,
    )

    targets: list[DipoleTarget] = []
    rem_dirs_mines = _sample_unit_sphere(generator, max(n_mines, 1))

    for idx, cat in enumerate(mine_categories):
        spec = TARGET_CATALOG[cat]
        depth = float(generator.uniform(spec.depth_min_m, spec.depth_max_m))
        pos = np.array([mine_xy[idx, 0], mine_xy[idx, 1], -depth], dtype=np.float64)

        # Sample total target moment scale, then partition into induced (along b0_hat)
        # + arbitrary remanent vector using Koenigsberger ratio Q = |m_rem| / |m_ind|.
        m_scale = float(
            _sample_log_uniform(generator, spec.moment_min_am2, spec.moment_max_am2, 1)[0]
        )
        q_ratio = float(generator.uniform(spec.remanence_ratio_min, spec.remanence_ratio_max))
        # Normalize so typical vector norm remains in [moment_min, moment_max]
        m_ind_mag = m_scale / math.sqrt(1.0 + q_ratio * q_ratio)
        m_rem_mag = q_ratio * m_ind_mag

        m_ind = m_ind_mag * b0_hat
        m_rem = m_rem_mag * rem_dirs_mines[idx]

        targets.append(
            DipoleTarget(
                target_id=f"M{idx + 1:03d}",
                category=cat,
                is_mine=True,
                pos_enu=pos,
                m_induced=m_ind,
                m_remanent=m_rem,
            )
        )

    # Generate shallow metallic clutter across full [0, Lx] x [0, Ly]
    density = (
        preset.clutter_density_per_m2
        if clutter_density_per_m2 is None
        else float(clutter_density_per_m2)
    )
    if density < 0.0:
        raise ValueError(f"clutter_density_per_m2 must be >= 0, got {density}")
    n_clutter = int(round(density * lx * ly))

    if n_clutter > 0:
        clutter_spec = TARGET_CATALOG["clutter"]
        cx = generator.uniform(0.0, lx, size=n_clutter)
        cy = generator.uniform(0.0, ly, size=n_clutter)
        cz = -generator.uniform(
            clutter_spec.depth_min_m, clutter_spec.depth_max_m, size=n_clutter
        )
        c_mags = _sample_log_uniform(
            generator,
            clutter_spec.moment_min_am2,
            clutter_spec.moment_max_am2,
            n_clutter,
        )
        c_dirs = _sample_unit_sphere(generator, n_clutter)
        zero_vec = np.zeros(3, dtype=np.float64)

        for idx in range(n_clutter):
            targets.append(
                DipoleTarget(
                    target_id=f"C{idx + 1:04d}",
                    category="clutter",
                    is_mine=False,
                    pos_enu=np.array([cx[idx], cy[idx], cz[idx]], dtype=np.float64),
                    m_induced=zero_vec,
                    m_remanent=c_mags[idx] * c_dirs[idx],
                )
            )

    collection = DipoleCollection(
        targets=targets,
        name=name or f"scenario_{difficulty}",
    )

    if export_csv_path is not None:
        collection.to_csv(export_csv_path)

    return collection


def catalog_to_dict(extra_calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Serialize TARGET_CATALOG (and optional Pawnee calibration stats) to JSON-ready dict."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "units": {
            "moment": "A*m^2",
            "depth": "m",
            "distance": "m",
            "magnetic_field": "nT",
        },
        "dipole_law": "B_dip(r) = 100 * (3 * (m.r) * r / r^5 - m / r^3), r >= 1e-3 m",
        "targets": {
            key: {
                "category": spec.category,
                "display_name": spec.display_name,
                "is_mine": spec.is_mine,
                "moment_range_am2": [spec.moment_min_am2, spec.moment_max_am2],
                "depth_range_m": [spec.depth_min_m, spec.depth_max_m],
                "remanence_ratio_range": [
                    spec.remanence_ratio_min,
                    spec.remanence_ratio_max,
                ],
                "r_5nt_m": spec.r_5nt_m,
                "pure_remanent": spec.pure_remanent,
                "pawnee_reference": spec.pawnee_reference,
            }
            for key, spec in TARGET_CATALOG.items()
        },
        "scenarios": {
            diff: {
                "description": preset.description,
                "mine_counts": dict(preset.mine_counts),
                "clutter_density_per_m2": preset.clutter_density_per_m2,
                "min_mine_spacing_m": preset.min_mine_spacing_m,
            }
            for diff, preset in SCENARIO_PRESETS.items()
        },
    }
    if extra_calibration:
        payload["pawnee_site2_calibration"] = extra_calibration
    return payload
