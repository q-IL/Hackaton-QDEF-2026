"""Pluggable sensor interface and benchmark testbench for team sensor models.

Allows any teammate to plug in a custom magnetometer program (either a subclass
of ``MagneticSensor`` or a plain Python function taking a magnetic field vector
``B`` in nT and returning its reading) and evaluate it on the exact same physical
field and drone flight alongside the reference benchmark sensors.

Strict layer separation: zero matplotlib imports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
from typing import Any, Literal

import numpy as np

from .platform import DroneMagneticModel, DroneSimulator, FlightTrajectory, PlatformSample
from .world import MagneticEnvironment

SensorOutputType = Literal["scalar", "vector"]
InputFrame = Literal["enu", "body"]


class MagneticSensor(ABC):
    """Abstract interface for any magnetometer (teammate model or benchmark).

    Teammates can implement EITHER:
        - ``read_point(b_field_nt, t=0.0, **context)`` for point-by-point physics
          (returns float for scalar sensors, or shape-(3,) array for 3-axis vector
          sensors; ``read_batch`` will call it automatically), OR
        - ``read_batch(b_fields_nt, t_s=None, **context)`` for fast vectorized
          evaluation over a trajectory or 2D grid.
    """

    name: str
    output_type: SensorOutputType

    def __init__(self, name: str, output_type: SensorOutputType) -> None:
        if output_type not in ("scalar", "vector"):
            raise ValueError(
                f"output_type must be 'scalar' or 'vector', got {output_type!r}"
            )
        self.name = str(name)
        self.output_type = output_type

    @abstractmethod
    def read_point(
        self,
        b_field_nt: np.ndarray,
        t: float = 0.0,
        **context: Any,
    ) -> float | np.ndarray:
        """Compute sensor reading for a single 3D magnetic field vector [Bx, By, Bz] [nT]."""

    def read_batch(
        self,
        b_fields_nt: np.ndarray,
        t_s: np.ndarray | None = None,
        **context: Any,
    ) -> np.ndarray:
        """Compute sensor readings for an (N, 3) sequence of magnetic vectors [nT].

        Default implementation delegates sample-by-sample to ``read_point``.
        Override for vectorized or stateful/spectral (e.g. 1/f noise) models.
        """
        b_arr = np.asarray(b_fields_nt, dtype=np.float64)
        if b_arr.ndim != 2 or b_arr.shape[1] != 3:
            raise ValueError(f"b_fields_nt must have shape (N, 3), got {b_arr.shape}")
        n = b_arr.shape[0]
        times = np.zeros(n, dtype=np.float64) if t_s is None else np.asarray(t_s, dtype=np.float64)
        if times.shape != (n,):
            raise ValueError(f"t_s must have shape ({n},), got {times.shape}")

        # Slice any per-sample arrays inside context so read_point sees scalar metadata
        array_ctx: dict[str, np.ndarray] = {}
        scalar_ctx: dict[str, Any] = {}
        for k, v in context.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
                array_ctx[k] = v
            else:
                scalar_ctx[k] = v

        if self.output_type == "scalar":
            out = np.empty(n, dtype=np.float64)
            for i in range(n):
                pt_ctx = dict(scalar_ctx)
                for k, arr in array_ctx.items():
                    pt_ctx[k] = arr[i]
                out[i] = float(self.read_point(b_arr[i], t=float(times[i]), **pt_ctx))
            return out

        out_vec = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            pt_ctx = dict(scalar_ctx)
            for k, arr in array_ctx.items():
                pt_ctx[k] = arr[i]
            val = np.asarray(self.read_point(b_arr[i], t=float(times[i]), **pt_ctx), dtype=np.float64)
            if val.shape != (3,):
                raise ValueError(
                    f"Vector sensor {self.name!r} returned shape {val.shape}, expected (3,)"
                )
            out_vec[i] = val
        return out_vec


class CallableSensor(MagneticSensor):
    """Adapter wrapping any teammate Python function into a MagneticSensor.

    Supports flexible function signatures automatically:
        - ``fn(B)``
        - ``fn(B, t)``
        - ``fn(B, t, **context)`` (e.g. ``rng``, ``grad_norm_nt_per_m``, ``sample_rate_hz``)

    Set ``vectorized=True`` if ``fn`` accepts an ``(N, 3)`` array directly;
    otherwise ``fn`` is treated as a single-point model accepting a ``(3,)`` vector.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        output_type: SensorOutputType = "scalar",
        vectorized: bool = False,
    ) -> None:
        super().__init__(
            name=name or getattr(fn, "__name__", "custom_sensor"),
            output_type=output_type,
        )
        self._fn = fn
        self._vectorized = bool(vectorized)

        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        self._accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params
        )
        self._extra_params = [
            p
            for p in params[1:]
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        self._second_pos_only = (
            params[1]
            if len(params) >= 2 and params[1].kind == inspect.Parameter.POSITIONAL_ONLY
            else None
        )

    def _invoke(
        self, b_input: np.ndarray, t_val: float | np.ndarray, context: dict[str, Any]
    ) -> Any:
        time_names = {"t", "t_s", "time", "time_s"}
        kwargs: dict[str, Any] = {}
        bound_time = False

        if self._accepts_var_kw:
            kwargs.update(context)

        for p in self._extra_params:
            if p.name in time_names:
                kwargs[p.name] = t_val
                bound_time = True
            elif p.name in context:
                kwargs[p.name] = context[p.name]

        if self._second_pos_only is not None:
            return self._fn(b_input, t_val, **kwargs)

        if self._accepts_var_kw and not bound_time and "t" not in kwargs:
            kwargs["t"] = t_val

        return self._fn(b_input, **kwargs)

    def read_point(
        self,
        b_field_nt: np.ndarray,
        t: float = 0.0,
        **context: Any,
    ) -> float | np.ndarray:
        vec = np.asarray(b_field_nt, dtype=np.float64)
        if vec.shape != (3,):
            raise ValueError(f"b_field_nt must have shape (3,), got {vec.shape}")
        if self._vectorized:
            res = self.read_batch(vec[None, :], t_s=np.array([float(t)]), **context)
            return float(res[0]) if self.output_type == "scalar" else res[0]
        raw = self._invoke(vec, float(t), context)
        if self.output_type == "scalar":
            return float(raw)
        out = np.asarray(raw, dtype=np.float64)
        if out.shape != (3,):
            raise ValueError(f"Vector sensor {self.name!r} returned shape {out.shape}, expected (3,)")
        return out

    def read_batch(
        self,
        b_fields_nt: np.ndarray,
        t_s: np.ndarray | None = None,
        **context: Any,
    ) -> np.ndarray:
        if not self._vectorized:
            return super().read_batch(b_fields_nt, t_s=t_s, **context)
        b_arr = np.asarray(b_fields_nt, dtype=np.float64)
        if b_arr.ndim != 2 or b_arr.shape[1] != 3:
            raise ValueError(f"b_fields_nt must have shape (N, 3), got {b_arr.shape}")
        times = (
            np.zeros(b_arr.shape[0], dtype=np.float64)
            if t_s is None
            else np.asarray(t_s, dtype=np.float64)
        )
        raw = self._invoke(b_arr, times, context)
        out = np.asarray(raw, dtype=np.float64)
        expected = (b_arr.shape[0],) if self.output_type == "scalar" else (b_arr.shape[0], 3)
        if out.shape != expected:
            raise ValueError(
                f"Vectorized sensor {self.name!r} returned shape {out.shape}, expected {expected}"
            )
        return out


def wrap_sensor(
    sensor_or_fn: MagneticSensor | Callable[..., Any],
    *,
    name: str | None = None,
    output_type: SensorOutputType = "scalar",
    vectorized: bool = False,
) -> MagneticSensor:
    """Accept either a MagneticSensor instance or a plain Python callable."""
    if isinstance(sensor_or_fn, MagneticSensor):
        return sensor_or_fn
    if callable(sensor_or_fn):
        return CallableSensor(
            sensor_or_fn,
            name=name,
            output_type=output_type,
            vectorized=vectorized,
        )
    raise TypeError(
        f"Expected MagneticSensor or callable, got {type(sensor_or_fn).__name__}"
    )


@dataclass(frozen=True)
class SensorRunResult:
    """Standardized output and error metrics from testing a sensor on a trajectory."""

    sensor_name: str
    output_type: SensorOutputType
    input_frame: InputFrame
    t_s: np.ndarray  # (N,)
    pos_sensor_enu: np.ndarray  # (N, 3)
    b_input_nt: np.ndarray  # (N, 3) field fed into the sensor (ENU or body)
    b_true_enu_nt: np.ndarray  # (N, 3) unperturbed physical field in ENU
    reading_nt: np.ndarray  # (N,) for scalar or (N, 3) for vector
    scalar_reading_nt: np.ndarray  # (N,) reading directly (scalar) or ||reading|| (vector)
    scalar_error_vs_input_nt: np.ndarray  # (N,) scalar_reading - ||b_input||
    scalar_error_vs_true_enu_nt: np.ndarray  # (N,) scalar_reading - ||b_true_enu||
    rmse_vs_input_nt: float
    rmse_vs_true_enu_nt: float
    bias_vs_input_nt: float
    max_abs_error_vs_input_nt: float
    nan_fraction: float


def _compute_error_metrics(error: np.ndarray) -> tuple[float, float, float, float]:
    valid = np.isfinite(error)
    nan_frac = float(1.0 - np.mean(valid))
    if not np.any(valid):
        return float("nan"), float("nan"), float("nan"), nan_frac
    e = error[valid]
    rmse = float(np.sqrt(np.mean(e * e)))
    bias = float(np.mean(e))
    max_abs = float(np.max(np.abs(e)))
    return rmse, bias, max_abs, nan_frac


class SensorTestBench:
    """Run and benchmark teammate sensors against reference OPM & Fluxgate models.

    Feeds each sensor the physical magnetic field computed by ``MagneticEnvironment``
    (either directly in ENU via ``frame='enu'`` to isolate pure sensor physics, or
    through ``DroneSimulator`` via ``frame='body'`` to include rotations, lever arm,
    and platform interference).
    """

    def __init__(
        self,
        env: MagneticEnvironment,
        drone: DroneSimulator | None = None,
    ) -> None:
        self.env: MagneticEnvironment = env
        self.drone: DroneSimulator = (
            drone if drone is not None else DroneSimulator(DroneMagneticModel.typical_uav())
        )

    def run_point(
        self,
        sensor: MagneticSensor | Callable[..., Any],
        pos_enu: Sequence[float] | np.ndarray,
        *,
        t: float = 0.0,
        output_type: SensorOutputType = "scalar",
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Evaluate a sensor at a single 3D ENU point (x, y, z) and time t."""
        wrapped = wrap_sensor(sensor, output_type=output_type)
        pos = np.asarray(pos_enu, dtype=np.float64).reshape(1, 3)
        b_true = self.env.field_at(pos, t=float(t))[0]
        reading = wrapped.read_point(
            b_true,
            t=float(t),
            pos_enu=pos[0],
            rng=rng if rng is not None else np.random.default_rng(),
        )
        b_norm = float(np.linalg.norm(b_true))
        scalar_val = (
            float(reading)
            if wrapped.output_type == "scalar"
            else float(np.linalg.norm(reading))
        )
        return {
            "sensor_name": wrapped.name,
            "pos_enu": pos[0],
            "t_s": float(t),
            "b_true_enu_nt": b_true,
            "b_true_scalar_nt": b_norm,
            "reading_nt": reading,
            "scalar_error_nt": scalar_val - b_norm,
        }

    def run_trajectory(
        self,
        sensor: MagneticSensor | Callable[..., Any],
        trajectory: FlightTrajectory,
        *,
        frame: InputFrame = "body",
        lever_arm_body_m: np.ndarray | None = None,
        output_type: SensorOutputType = "scalar",
        vectorized: bool = False,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        platform_sample: PlatformSample | None = None,
    ) -> SensorRunResult:
        """Feed magnetic fields along ``trajectory`` into ``sensor`` and score its response."""
        if frame not in ("enu", "body"):
            raise ValueError(f"frame must be 'enu' or 'body', got {frame!r}")

        wrapped = wrap_sensor(sensor, output_type=output_type, vectorized=vectorized)
        generator = rng if rng is not None else np.random.default_rng(seed)

        if platform_sample is not None:
            plat = platform_sample
        else:
            plat = self.drone.sample_trajectory(
                self.env,
                trajectory,
                lever_arm_body_m=lever_arm_body_m,
                compute_gradient=True,
            )

        b_input = plat.B_body_total if frame == "body" else plat.B_true_enu
        reading = wrapped.read_batch(
            b_input,
            t_s=plat.t_s,
            sample_rate_hz=plat.sample_rate_hz,
            grad_norm_nt_per_m=plat.grad_norm_nt_per_m,
            pos_enu=plat.pos_sensor_enu,
            R_enu_to_body=plat.R_enu_to_body,
            rng=generator,
        )

        scalar_reading = (
            reading
            if wrapped.output_type == "scalar"
            else np.linalg.norm(reading, axis=1)
        )
        input_norm = np.linalg.norm(b_input, axis=1)
        true_enu_norm = plat.B_true_scalar_nt

        err_vs_input = scalar_reading - input_norm
        err_vs_true = scalar_reading - true_enu_norm

        rmse_in, bias_in, max_in, nan_frac = _compute_error_metrics(err_vs_input)
        rmse_true, _, _, _ = _compute_error_metrics(err_vs_true)

        return SensorRunResult(
            sensor_name=wrapped.name,
            output_type=wrapped.output_type,
            input_frame=frame,
            t_s=plat.t_s.copy(),
            pos_sensor_enu=plat.pos_sensor_enu.copy(),
            b_input_nt=b_input.copy(),
            b_true_enu_nt=plat.B_true_enu.copy(),
            reading_nt=reading,
            scalar_reading_nt=scalar_reading,
            scalar_error_vs_input_nt=err_vs_input,
            scalar_error_vs_true_enu_nt=err_vs_true,
            rmse_vs_input_nt=rmse_in,
            rmse_vs_true_enu_nt=rmse_true,
            bias_vs_input_nt=bias_in,
            max_abs_error_vs_input_nt=max_in,
            nan_fraction=nan_frac,
        )

    def compare(
        self,
        sensors: Sequence[MagneticSensor | Callable[..., Any]],
        trajectory: FlightTrajectory,
        *,
        frame: InputFrame = "body",
        include_benchmarks: bool = True,
        lever_arm_body_m: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> dict[str, SensorRunResult]:
        """Evaluate multiple sensors on the exact same physical field along ``trajectory``."""
        generator = rng if rng is not None else np.random.default_rng(seed)

        # Compute physical field along the trajectory ONCE so all sensors see identical inputs
        plat = self.drone.sample_trajectory(
            self.env,
            trajectory,
            lever_arm_body_m=lever_arm_body_m,
            compute_gradient=True,
        )

        sensor_list: list[MagneticSensor] = [wrap_sensor(s) for s in sensors]
        if include_benchmarks:
            from .sensors import FluxgateSensor, OPMSensor

            existing_names = {s.name for s in sensor_list}
            for bench in (OPMSensor.quspin_qtfm_gen2(), FluxgateSensor.sensys_fgm3d_75()):
                if bench.name not in existing_names:
                    sensor_list.append(bench)

        child_rngs = generator.spawn(len(sensor_list)) if sensor_list else []
        results: dict[str, SensorRunResult] = {}
        for sens, child_rng in zip(sensor_list, child_rngs, strict=True):
            results[sens.name] = self.run_trajectory(
                sens,
                trajectory,
                frame=frame,
                rng=child_rng,
                platform_sample=plat,
            )
        return results


def format_comparison_table(results: Mapping[str, SensorRunResult]) -> str:
    """Format a compact plain-text benchmark comparison table for terminal output."""
    header = (
        f"{'Sensor':<24} {'Type':<7} {'Frame':<5} "
        f"{'RMSE(in) nT':>12} {'RMSE(ENU) nT':>13} {'Bias nT':>10} {'NaN %':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for res in results.values():
        lines.append(
            f"{res.sensor_name:<24} {res.output_type:<7} {res.input_frame:<5} "
            f"{res.rmse_vs_input_nt:12.4f} {res.rmse_vs_true_enu_nt:13.4f} "
            f"{res.bias_vs_input_nt:10.4f} {100.0 * res.nan_fraction:6.2f}%"
        )
    return "\n".join(lines)
