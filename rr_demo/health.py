# Rolls-Royce Engine Health Monitor - sensor fusion into an engine health index.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# C-MAPSS sensors that carry a monotonic HPC/fan degradation trend.
TREND_SENSORS = [
    "sensor2",
    "sensor3",
    "sensor4",
    "sensor7",
    "sensor8",
    "sensor11",
    "sensor12",
    "sensor13",
    "sensor15",
    "sensor17",
    "sensor20",
    "sensor21",
]


@dataclass
class HealthIndexModel:
    """Least-squares sensor fusion mapping engine sensors to a 1 -> 0 health index."""

    sensors: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    entry_level: float = 1.0
    failure_level: float = 0.0

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Fused health index: ~1.0 on entry into service, 0.0 at engine removal."""
        features = frame[self.sensors].to_numpy(dtype=float)
        normalised = (features - self.mean) / self.scale
        design = np.column_stack([normalised, np.ones(len(normalised))])
        raw = design @ self.weights
        span = self.entry_level - self.failure_level
        return np.clip((raw - self.failure_level) / span, -0.2, 1.5)

    def smoothed(self, frame: pd.DataFrame, window: int = 12) -> np.ndarray:
        raw = pd.Series(self.transform(frame))
        return raw.rolling(window, min_periods=1, center=False).mean().to_numpy()


def fit_health_index(fleet_frame: pd.DataFrame) -> HealthIndexModel:
    """Fit the health index on run-to-failure histories (health 1 at entry, 0 at failure)."""
    # Entry/failure levels are read off the first and last cycles of each unit.
    fleet_frame = fleet_frame.sort_values(["unit", "cycle"]).reset_index(drop=True)
    sensors = [s for s in TREND_SENSORS if s in fleet_frame.columns]
    usable = [s for s in sensors if fleet_frame[s].std() > 1e-9]
    features = fleet_frame[usable].to_numpy(dtype=float)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    normalised = (features - mean) / scale

    life = fleet_frame.groupby("unit")["cycle"].transform("max").to_numpy(dtype=float)
    target = 1.0 - fleet_frame["cycle"].to_numpy(dtype=float) / life

    design = np.column_stack([normalised, np.ones(len(normalised))])
    weights, *_ = np.linalg.lstsq(design, target, rcond=None)

    # Least squares shrinks towards the fleet mean, so rescale the index onto a
    # 1 (entry into service) -> 0 (removal) range using the fleet's own extremes.
    raw = pd.Series(design @ weights, index=fleet_frame.index)
    grouped = raw.groupby(fleet_frame["unit"].to_numpy())
    entry_level = float(grouped.apply(lambda s: s.iloc[:5].mean()).mean())
    failure_level = float(grouped.apply(lambda s: s.iloc[-5:].mean()).mean())

    return HealthIndexModel(
        sensors=usable,
        mean=mean,
        scale=scale,
        weights=weights,
        entry_level=entry_level,
        failure_level=failure_level,
    )
