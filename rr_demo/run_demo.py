"""Rolls-Royce Engine Health Monitor - command line demo.

Runs NASA ProgPy prognostics over C-MAPSS turbofan sensor histories and writes
Rolls-Royce branded degradation and remaining-useful-life charts.

Usage:
    python -m rr_demo
    python rr_demo/run_demo.py --units 1 2 3 --output-dir rr_demo_output
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

from rr_demo import plots
from rr_demo.branding import BANNER, PRODUCT_NAME, apply_matplotlib_theme
from rr_demo.data import load_fleet
from rr_demo.health import fit_health_index
from rr_demo.prognostics import predict_engine

DEFAULT_OUTPUT = Path("rr_demo_output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rr_demo", description=PRODUCT_NAME)
    parser.add_argument(
        "--dataset", default="FD001", help="C-MAPSS dataset (FD001-FD004)"
    )
    parser.add_argument(
        "--units", type=int, nargs="*", help="Engine unit numbers to analyse"
    )
    parser.add_argument(
        "--n-units", type=int, default=6, help="Number of engines if none given"
    )
    parser.add_argument(
        "--inspection-fraction",
        type=float,
        default=0.7,
        help="Fraction of each engine's life observed before predicting",
    )
    parser.add_argument("--samples", type=int, default=100, help="Monte-Carlo samples")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--offline", action="store_true", help="Skip dataset download")
    parser.add_argument(
        "--show", action="store_true", help="Display figures interactively"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    warnings.filterwarnings("ignore")
    if not args.show:
        matplotlib.use("Agg")
    apply_matplotlib_theme()

    print(BANNER)
    print(f"  Loading C-MAPSS {args.dataset} turbofan histories ...")
    fleet = load_fleet(args.dataset, allow_download=not args.offline)
    print(f"  Data source: {fleet.source}")
    print(
        f"  Fleet: {len(fleet.units)} engine units, {len(fleet.frame)} flight cycles\n"
    )

    health_model = fit_health_index(fleet.frame)
    print(f"  Health index fused from {len(health_model.sensors)} gas-path sensors\n")

    units = args.units or fleet.units[: args.n_units]
    forecasts = []
    print(f"  {'Unit':>6} {'Health':>8} {'RUL':>8} {'90% CI':>16} {'Actual':>8}")
    for unit in units:
        forecast = predict_engine(
            fleet.engine(unit),
            health_model,
            inspection_fraction=args.inspection_fraction,
            n_samples=args.samples,
        )
        forecasts.append(forecast)
        interval = f"{forecast.rul_lower:.0f}-{forecast.rul_upper:.0f}"
        actual = "-" if forecast.true_rul is None else f"{forecast.true_rul:.0f}"
        print(
            f"  {unit:>6} {forecast.health_now:>8.2f} {forecast.rul_mean:>8.0f} "
            f"{interval:>16} {actual:>8}"
        )

    output_dir: Path = args.output_dir
    written = []
    for forecast in forecasts:
        written.append(
            plots.save(
                plots.degradation_figure(forecast, fleet.source),
                output_dir / f"engine_{forecast.unit:03d}_degradation.png",
            )
        )
    written.append(
        plots.save(
            plots.rul_distribution_figure(forecasts[0]),
            output_dir / f"engine_{forecasts[0].unit:03d}_rul_distribution.png",
        )
    )
    written.append(
        plots.save(plots.fleet_figure(forecasts), output_dir / "fleet_rul.png")
    )

    print(
        f"\n  Wrote {len(written)} Rolls-Royce branded charts to {output_dir.resolve()}"
    )
    for path in written:
        print(f"    - {path}")
    print("\n  Prognostics by NASA ProgPy. Rolls-Royce demo presentation layer.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
