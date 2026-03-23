from __future__ import annotations

from pathlib import Path
from typing import Any
import json


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_vector(
    stages: list[list[Any]] | list[tuple[Any, ...]],
    duration_scale: float,
    power_scale: float,
) -> list[float]:
    vec: list[float] = []
    for _name, dur, p0, p1 in stages:
        d = max(1, int(round(float(dur) * duration_scale)))
        p0 = float(p0)
        p1 = float(p1)
        for j in range(d):
            frac = (j + 0.5) / d
            p = (p0 + (p1 - p0) * frac) * power_scale
            vec.append(round(p, 6))
    return vec


def _coerce_mode_specs(raw_specs: dict[str, Any]) -> dict[str, tuple[float, float]]:
    mode_specs: dict[str, tuple[float, float]] = {}
    for mode_name, spec in raw_specs.items():
        if isinstance(spec, dict):
            duration_scale = float(spec.get("duration_scale", 1.0))
            power_scale = float(spec.get("power_scale", 1.0))
        else:
            duration_scale = float(spec[0])
            power_scale = float(spec[1])
        mode_specs[str(mode_name)] = (duration_scale, power_scale)
    return mode_specs


def _build_mode_bundle(
    base_stages: list[list[Any]] | list[tuple[Any, ...]],
    mode_specs: dict[str, tuple[float, float]],
    duration_factor: float,
) -> tuple[dict[str, list[float]], dict[str, int], dict[str, float]]:
    mode_curves: dict[str, list[float]] = {}
    mode_durations: dict[str, int] = {}
    mode_peaks: dict[str, float] = {}

    for mode_name, (duration_scale, power_scale) in mode_specs.items():
        curve = stage_vector(
            base_stages,
            duration_scale=duration_scale * duration_factor,
            power_scale=power_scale,
        )
        mode_curves[mode_name] = curve
        mode_durations[mode_name] = len(curve)
        mode_peaks[mode_name] = float(max(curve) if curve else 0.0)
    return mode_curves, mode_durations, mode_peaks


def load_sstn_run_as_scenario(run_dir: str | Path, drop_base_load: bool = True) -> dict[str, Any]:
    run_dir = Path(run_dir)
    config = load_json(run_dir / "config.json")
    baseline_solution = load_json(run_dir / "baseline_solution.json")
    opt_solution = load_json(run_dir / "solution.json")

    base_stages = list(config["base_stages"])
    mode_specs = _coerce_mode_specs(config["mode_specs"])
    initial_phase_raw = config.get("initial_phase", opt_solution.get("initial_phase", {}))
    initial_phase = {str(k): int(v) for k, v in initial_phase_raw.items()}
    duration_factor_raw = config["task_duration_factor"]
    duration_factor_map = {str(k): float(v) for k, v in duration_factor_raw.items()}

    crane_ids = sorted({int(item["crane"]) for item in baseline_solution["schedule"]})
    tasks_per_crane = (
        max(int(item["task"]) for item in baseline_solution["schedule"]) + 1
        if baseline_solution["schedule"]
        else 0
    )

    tasks_by_qc: list[list[dict[str, Any]]] = []
    for crane in crane_ids:
        qc_tasks: list[dict[str, Any]] = []
        for task_id in range(tasks_per_crane):
            key = f"{crane}_{task_id}"
            duration_factor = float(duration_factor_map[key])
            mode_curves, mode_durations, mode_peaks = _build_mode_bundle(
                base_stages=base_stages,
                mode_specs=mode_specs,
                duration_factor=duration_factor,
            )
            qc_tasks.append(
                {
                    "qc_id": crane,
                    "task_id": task_id,
                    "mode_curves": mode_curves,
                    "mode_durations": mode_durations,
                    "mode_peaks": mode_peaks,
                    "duration_factor": duration_factor,
                }
            )
        tasks_by_qc.append(qc_tasks)

    bg_trace = baseline_solution.get("bg_trace", [])
    inferred_base_load = float(max(bg_trace) if bg_trace else 0.0)
    base_load_level = inferred_base_load if drop_base_load else 0.0

    baseline_peak_total = float(baseline_solution["peak"])
    opt_peak_total = float(opt_solution["peak"])
    baseline_peak_equipment = baseline_peak_total - base_load_level
    opt_peak_equipment = opt_peak_total - base_load_level
    baseline_makespan = (
        max(int(item["finish"]) for item in baseline_solution.get("schedule", []))
        if baseline_solution.get("schedule")
        else 0
    )
    opt_makespan = (
        max(int(item["finish"]) for item in opt_solution.get("schedule", []))
        if opt_solution.get("schedule")
        else 0
    )

    model_cfg = config.get("model_config", {})
    declared_horizon = int(model_cfg.get("horizon", 0) or 0)
    horizon_candidates = [0, declared_horizon, max(0, len(bg_trace) - 1)]
    for schedule in (baseline_solution.get("schedule", []), opt_solution.get("schedule", [])):
        if schedule:
            horizon_candidates.append(max(int(item["finish"]) for item in schedule))
    horizon = int(max(horizon_candidates))

    return {
        "config": {
            "source": "sstn_run",
            "run_dir": str(run_dir),
            "horizon": horizon,
            "n_cranes": len(crane_ids),
            "tasks_per_crane": tasks_per_crane,
            "drop_base_load": bool(drop_base_load),
        },
        "initial_phase": initial_phase,
        "tasks_by_qc": tasks_by_qc,
        "baseline_reference": {
            "peak_total": baseline_peak_total,
            "peak_equipment": baseline_peak_equipment,
            "makespan": baseline_makespan,
            "schedule": baseline_solution.get("schedule", []),
        },
        "opt_reference": {
            "peak_total": opt_peak_total,
            "peak_equipment": opt_peak_equipment,
            "makespan": opt_makespan,
            "schedule": opt_solution.get("schedule", []),
        },
        "horizon": horizon,
    }
