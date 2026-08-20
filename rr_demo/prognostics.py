# Rolls-Royce Engine Health Monitor - RUL prediction pipeline built on ProgPy.

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from progpy.predictors import MonteCarlo
from progpy.state_estimators import UnscentedKalmanFilter
from progpy.uncertain_data import MultivariateNormalDist

from rr_demo.health import HealthIndexModel
from rr_demo.model import TurbofanDegradation

# Filter tuning, chosen against C-MAPSS FD001 run-to-failure histories.
PROCESS_NOISE_HEALTH = 1e-6
PROCESS_NOISE_RATE = 3e-6
MEASUREMENT_NOISE = 2e-3


@dataclass
class EngineForecast:
    """RUL forecast for one engine unit at a given inspection cycle."""

    unit: int
    cycles: np.ndarray
    health_observed: np.ndarray
    inspection_cycle: int
    health_now: float
    rul_mean: float
    rul_lower: float
    rul_upper: float
    rul_samples: np.ndarray
    true_rul: float | None
    forecast_cycles: np.ndarray = field(default_factory=lambda: np.array([]))
    forecast_health: np.ndarray = field(default_factory=lambda: np.array([]))
    forecast_health_lower: np.ndarray = field(default_factory=lambda: np.array([]))
    forecast_health_upper: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def rul_error(self) -> float | None:
        return None if self.true_rul is None else self.rul_mean - self.true_rul


def predict_engine(
    engine: pd.DataFrame,
    health_model: HealthIndexModel,
    inspection_fraction: float = 0.7,
    n_samples: int = 100,
    confidence: float = 0.9,
    seed: int = 42,
) -> EngineForecast:
    """Estimate engine health with a UKF, then predict RUL with a Monte-Carlo predictor."""
    np.random.seed(seed)
    cycles = engine["cycle"].to_numpy(dtype=float)
    health = health_model.smoothed(engine)
    inspection_index = max(20, int(len(cycles) * inspection_fraction) - 1)
    inspection_index = min(inspection_index, len(cycles) - 1)

    model = TurbofanDegradation()
    x0 = MultivariateNormalDist(
        model.states,
        [float(health[0]), model["x0"]["rate"]],
        np.diag([1e-3, 4e-6]),
    )
    estimator = UnscentedKalmanFilter(
        model,
        x0,
        t0=float(cycles[0]),
        dt=1.0,
        Q=np.diag([PROCESS_NOISE_HEALTH, PROCESS_NOISE_RATE]),
        R=np.diag([MEASUREMENT_NOISE]),
    )

    for index in range(1, inspection_index + 1):
        estimator.estimate(
            float(cycles[index]),
            model.InputContainer({}),
            model.OutputContainer({"health_measured": float(health[index])}),
        )

    state = estimator.x
    predictor = MonteCarlo(model)
    results = predictor.predict(
        state,
        future_loading_eqn=lambda t, x=None: model.InputContainer({}),
        t0=float(cycles[inspection_index]),
        dt=1.0,
        n_samples=n_samples,
        save_freq=5,
        horizon=800.0,
    )

    inspection_cycle = int(cycles[inspection_index])
    eol_samples = np.array(
        [
            t
            for t in results.time_of_event.key("EOL")
            if t is not None and np.isfinite(t)
        ],
        dtype=float,
    )
    rul_samples = np.clip(eol_samples - inspection_cycle, 0.0, None)
    if rul_samples.size == 0:
        rul_samples = np.array([0.0])

    tail = (1.0 - confidence) / 2.0 * 100
    grid_end = inspection_cycle + float(np.percentile(rul_samples, 100 - tail)) * 1.1
    forecast = _forecast_band(results, inspection_cycle, confidence, grid_end)

    return EngineForecast(
        unit=int(engine["unit"].iloc[0]),
        cycles=cycles,
        health_observed=health,
        inspection_cycle=inspection_cycle,
        health_now=float(state.mean["health"]),
        rul_mean=float(np.mean(rul_samples)),
        rul_lower=float(np.percentile(rul_samples, tail)),
        rul_upper=float(np.percentile(rul_samples, 100 - tail)),
        rul_samples=rul_samples,
        true_rul=float(cycles[-1] - inspection_cycle),
        **forecast,
    )


def _forecast_band(
    results, inspection_cycle: int, confidence: float, grid_end: float
) -> dict:
    """Turn the Monte-Carlo sample trajectories into a mean health curve plus bounds.

    Each sample stops at its own end of life, so trajectories are interpolated
    onto a shared cycle grid and held at zero health once the engine is removed.
    """
    tail = (1.0 - confidence) / 2.0 * 100
    grid = np.linspace(inspection_cycle, max(grid_end, inspection_cycle + 1), 60)
    savepoints = np.asarray(results.times, dtype=float)
    trajectories = []
    for sample_states in results.states:
        values = np.array([state["health"] for state in sample_states], dtype=float)
        sample_times = savepoints[: values.size]
        if sample_times.size < 2:
            continue
        trajectories.append(
            np.interp(grid, sample_times, values, left=values[0], right=0.0)
        )

    if not trajectories:
        return {
            "forecast_cycles": np.array([]),
            "forecast_health": np.array([]),
            "forecast_health_lower": np.array([]),
            "forecast_health_upper": np.array([]),
        }

    stacked = np.vstack(trajectories)
    times = grid.tolist()
    means = np.mean(stacked, axis=0).tolist()
    lowers = np.percentile(stacked, tail, axis=0).tolist()
    uppers = np.percentile(stacked, 100 - tail, axis=0).tolist()
    return {
        "forecast_cycles": np.array(times),
        "forecast_health": np.array(means),
        "forecast_health_lower": np.array(lowers),
        "forecast_health_upper": np.array(uppers),
    }
