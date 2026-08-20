# Rolls-Royce Engine Health Monitor - RR-themed matplotlib figures.

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rr_demo.branding import RR_BLACK, RR_BLUE, RR_GREY, RR_SERIES, add_header
from rr_demo.prognostics import EngineForecast


def degradation_figure(forecast: EngineForecast, source: str = "") -> plt.Figure:
    """Health index history, Monte-Carlo forecast and RUL confidence band."""
    fig, ax = plt.subplots(figsize=(9, 5))
    add_header(fig, f"Engine unit {forecast.unit} - gas path degradation and RUL")

    ax.plot(
        forecast.cycles,
        forecast.health_observed,
        color=RR_BLUE,
        linewidth=1.8,
        label="Measured health index",
    )
    if forecast.forecast_cycles.size:
        ax.plot(
            forecast.forecast_cycles,
            forecast.forecast_health,
            color=RR_SERIES[1],
            linewidth=1.8,
            linestyle="--",
            label="Predicted health (mean)",
        )
        ax.fill_between(
            forecast.forecast_cycles,
            forecast.forecast_health_lower,
            forecast.forecast_health_upper,
            color=RR_SERIES[2],
            alpha=0.3,
            label="90% confidence band",
        )

    ax.axvline(forecast.inspection_cycle, color=RR_BLACK, linewidth=1, linestyle=":")
    ax.annotate(
        f"Inspection at cycle {forecast.inspection_cycle}",
        xy=(forecast.inspection_cycle, 1.02),
        xytext=(6, 0),
        textcoords="offset points",
        color=RR_BLACK,
        fontsize=9,
    )
    ax.axhline(0.0, color=RR_SERIES[3], linewidth=1)
    ax.axvspan(
        forecast.inspection_cycle + forecast.rul_lower,
        forecast.inspection_cycle + forecast.rul_upper,
        color=RR_BLUE,
        alpha=0.08,
    )

    ax.set_xlabel("Flight cycles")
    ax.set_ylabel("Engine health index (1 = new, 0 = removal)")
    ax.set_ylim(-0.15, 1.45)
    ax.legend(loc="upper right", ncols=2, framealpha=0.95)

    footer = (
        f"Predicted RUL {forecast.rul_mean:.0f} cycles "
        f"(90% CI {forecast.rul_lower:.0f}-{forecast.rul_upper:.0f})"
    )
    if forecast.true_rul is not None:
        footer += f" | actual {forecast.true_rul:.0f} cycles"
    if source:
        footer += f" | data: {source}"
    fig.text(0.02, 0.015, footer, fontsize=8, color=RR_BLACK)
    return fig


def rul_distribution_figure(forecast: EngineForecast) -> plt.Figure:
    """Monte-Carlo RUL distribution for a single engine."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    add_header(fig, f"Engine unit {forecast.unit} - remaining useful life distribution")

    ax.hist(forecast.rul_samples, bins=20, color=RR_BLUE, alpha=0.85)
    ax.axvline(forecast.rul_mean, color=RR_SERIES[1], linewidth=2, label="Mean RUL")
    ax.axvline(
        forecast.rul_lower,
        color=RR_SERIES[2],
        linestyle="--",
        label="5th / 95th percentile",
    )
    ax.axvline(forecast.rul_upper, color=RR_SERIES[2], linestyle="--")
    if forecast.true_rul is not None:
        ax.axvline(forecast.true_rul, color=RR_BLACK, linewidth=1.5, label="Actual RUL")
    ax.set_xlabel("Remaining useful life (flight cycles)")
    ax.set_ylabel("Monte-Carlo samples")
    ax.legend(loc="upper right")
    return fig


def fleet_figure(forecasts: list[EngineForecast]) -> plt.Figure:
    """Fleet view: predicted RUL with confidence bounds per engine unit."""
    fig, ax = plt.subplots(figsize=(9, 5))
    add_header(fig, "Fleet view - predicted remaining useful life by engine unit")

    order = sorted(forecasts, key=lambda f: f.rul_mean)
    positions = np.arange(len(order))
    means = np.array([f.rul_mean for f in order])
    # Clipped because a skewed RUL distribution can put the mean outside the percentiles.
    lower = np.clip(means - np.array([f.rul_lower for f in order]), 0.0, None)
    upper = np.clip(np.array([f.rul_upper for f in order]) - means, 0.0, None)

    ax.barh(positions, means, color=RR_BLUE, height=0.55, label="Predicted RUL")
    ax.errorbar(
        means,
        positions,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor=RR_SERIES[3],
        capsize=3,
        label="90% confidence interval",
    )
    actual = [f.true_rul for f in order if f.true_rul is not None]
    if len(actual) == len(order):
        ax.scatter(
            actual, positions, color=RR_BLACK, s=18, zorder=5, label="Actual RUL"
        )

    ax.set_yticks(positions, [f"Unit {f.unit}" for f in order])
    ax.set_xlabel("Remaining useful life (flight cycles)")
    ax.set_facecolor(RR_GREY)
    ax.legend(loc="lower right")
    return fig


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
