# Rolls-Royce Engine Health Monitor - C-MAPSS turbofan data loading.

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

S3_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
CACHE_DIR = Path.home() / ".cache" / "rr_engine_health_monitor"
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [
    f"sensor{i}" for i in range(1, 22)
]
DOWNLOAD_TIMEOUT = 120


@dataclass
class FleetData:
    """Run-to-failure histories for a fleet of turbofan engines."""

    frame: pd.DataFrame
    source: str
    dataset: str

    @property
    def units(self) -> list[int]:
        return sorted(int(u) for u in self.frame["unit"].unique())

    def engine(self, unit: int) -> pd.DataFrame:
        return (
            self.frame[self.frame["unit"] == unit]
            .sort_values("cycle")
            .reset_index(drop=True)
        )


def load_fleet(dataset: str = "FD001", allow_download: bool = True) -> FleetData:
    """Load a C-MAPSS run-to-failure fleet.

    Tries, in order: local cache, the NASA PCoE S3 archive, ProgPy's bundled
    C-MAPSS loader, and finally an offline simulated fleet so the demo always
    runs.
    """
    cached = CACHE_DIR / f"train_{dataset}.txt"
    if cached.exists():
        return FleetData(_read_cmapss_txt(cached), f"local cache ({cached})", dataset)

    if allow_download:
        frame = _try_s3(dataset)
        if frame is not None:
            return FleetData(frame, "NASA PCoE S3 archive", dataset)

        frame = _try_progpy(dataset)
        if frame is not None:
            return FleetData(frame, "ProgPy bundled C-MAPSS dataset", dataset)

    return FleetData(simulate_fleet(), "offline simulated fleet (no network)", dataset)


def _read_cmapss_txt(path_or_buffer) -> pd.DataFrame:
    frame = pd.read_csv(path_or_buffer, sep=r"\s+", header=None, engine="python")
    frame = frame.dropna(axis=1, how="all")
    frame.columns = COLUMNS[: frame.shape[1]]
    return frame


def _try_s3(dataset: str) -> pd.DataFrame | None:
    import requests

    try:
        response = requests.get(S3_URL, timeout=DOWNLOAD_TIMEOUT)
        response.raise_for_status()
        outer = zipfile.ZipFile(io.BytesIO(response.content))
        payload = _extract_train_file(outer, dataset)
    except Exception as err:  # noqa: BLE001 - any network/archive failure falls back
        print(f"  ! Could not fetch the C-MAPSS archive from S3 ({err}).")
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"train_{dataset}.txt").write_bytes(payload)
    return _read_cmapss_txt(io.BytesIO(payload))


def _extract_train_file(archive: zipfile.ZipFile, dataset: str) -> bytes:
    target = f"train_{dataset}.txt".lower()
    for name in archive.namelist():
        if name.lower().endswith(target):
            return archive.read(name)
    # The PCoE archive nests the data in an inner zip.
    for name in archive.namelist():
        if name.lower().endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(archive.read(name)))
            for inner_name in inner.namelist():
                if inner_name.lower().endswith(target):
                    return inner.read(inner_name)
    raise FileNotFoundError(f"train_{dataset}.txt not found in the C-MAPSS archive")


def _try_progpy(dataset: str) -> pd.DataFrame | None:
    try:
        from progpy.datasets import nasa_cmapss

        frames = nasa_cmapss.load_data(int(dataset[-1]))
    except Exception as err:  # noqa: BLE001
        print(f"  ! ProgPy's C-MAPSS loader is unavailable ({err}).")
        return None

    # The loader returns (data, data, end-of-life). Only run-to-failure
    # histories are useful here: pick the frame whose last cycle is the failure.
    candidates = [f for f in frames if isinstance(f, pd.DataFrame)]
    if not candidates:
        return None
    frame = max(candidates, key=len).copy()
    frame.columns = COLUMNS[: frame.shape[1]]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CACHE_DIR / f"train_{dataset}.txt", sep=" ", header=False, index=False)
    return frame


def simulate_fleet(n_units: int = 12, seed: int = 7) -> pd.DataFrame:
    """Generate a synthetic run-to-failure fleet with C-MAPSS-like columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(140, 300))
        for cycle in range(1, life + 1):
            wear = (cycle / life) ** 2
            row = {"unit": unit, "cycle": cycle}
            for setting in range(1, 4):
                row[f"setting{setting}"] = rng.normal(0, 0.002)
            for sensor in range(1, 22):
                base = 500 + 40 * sensor
                drift = base * 0.02 * wear * (1 if sensor % 2 else -1)
                row[f"sensor{sensor}"] = base + drift + rng.normal(0, base * 0.0008)
            rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)
