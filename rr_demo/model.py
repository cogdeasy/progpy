# Rolls-Royce Engine Health Monitor - ProgPy degradation model for a turbofan unit.

from __future__ import annotations

from progpy import PrognosticsModel


class TurbofanDegradation(PrognosticsModel):
    """Accelerating gas-path degradation of a single aero-engine unit.

    State is the fused engine health index (1 at entry into service, 0 at
    functional failure) and its per-cycle degradation rate. Degradation
    accelerates as health is consumed, matching C-MAPSS HPC/fan wear-out.

    Time is measured in flight cycles; the ``EOL`` event is engine removal.
    """

    inputs = []
    states = ["health", "rate"]
    outputs = ["health_measured"]
    events = ["EOL"]

    default_parameters = {
        "acceleration": 16.0,
        "x0": {"health": 1.0, "rate": 0.003},
        "process_noise": {"health": 1e-3, "rate": 3e-4},
        "measurement_noise": {"health_measured": 0.045},
    }

    state_limits = {"health": (-0.5, 1.5), "rate": (1e-5, 0.2)}

    def dx(self, x, u):
        consumed = max(0.0, 1.0 - x["health"])
        return self.StateContainer(
            {
                "health": -x["rate"] * (1.0 + self["acceleration"] * consumed),
                "rate": 0.0,
            }
        )

    def output(self, x):
        return self.OutputContainer({"health_measured": x["health"]})

    def event_state(self, x):
        return {"EOL": max(0.0, min(1.0, x["health"]))}

    def threshold_met(self, x):
        return {"EOL": x["health"] <= 0.0}
