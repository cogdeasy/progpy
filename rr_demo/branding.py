# Rolls-Royce demo branding for the Rolls-Royce Engine Health Monitor.
# Upstream ProgPy is © United States Government / NASA (see repository licences).

from pathlib import Path

import matplotlib as mpl
from matplotlib.offsetbox import AnchoredOffsetbox, OffsetImage

PRODUCT_NAME = "Rolls-Royce Engine Health Monitor"
PRODUCT_TAGLINE = "Aero-engine remaining useful life, powered by ProgPy"

RR_BLUE = "#10069F"
RR_WHITE = "#FFFFFF"
RR_BLACK = "#111111"
RR_GREY = "#F2F2F4"
RR_BORDER = "#E5E5EA"
RR_SERIES = ["#10069F", "#5B57C7", "#8C8AD9", "#2E2E38", "#6E6E78"]

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "rolls-royce-logo.png"

BANNER = f"""
==========================================================================
  {PRODUCT_NAME}
  {PRODUCT_TAGLINE}
--------------------------------------------------------------------------
  Built on NASA's ProgPy prognostics framework (github.com/nasa/progpy)
==========================================================================
"""


def apply_matplotlib_theme() -> None:
    """Apply the Rolls-Royce look and feel to matplotlib."""
    mpl.rcParams.update(
        {
            "figure.facecolor": RR_WHITE,
            "axes.facecolor": RR_WHITE,
            "axes.edgecolor": RR_BORDER,
            "axes.labelcolor": RR_BLACK,
            "axes.titlecolor": RR_BLUE,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(color=RR_SERIES),
            "grid.color": RR_BORDER,
            "grid.linewidth": 0.8,
            "text.color": RR_BLACK,
            "xtick.color": RR_BLACK,
            "ytick.color": RR_BLACK,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Montserrat", "DejaVu Sans", "sans-serif"],
            "legend.frameon": False,
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "savefig.facecolor": RR_WHITE,
        }
    )


def add_header(fig, title: str, subtitle: str = PRODUCT_TAGLINE) -> None:
    """Add the Rolls-Royce header bar (logo, product name, title) to a figure."""
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.14)
    fig.patches.append(
        mpl.patches.Rectangle(
            (0, 0.9), 1, 0.1, transform=fig.transFigure, facecolor=RR_BLUE, zorder=5
        )
    )
    fig.text(
        0.07,
        0.945,
        PRODUCT_NAME.upper(),
        color=RR_WHITE,
        fontsize=11,
        fontweight="bold",
        va="center",
        zorder=6,
    )
    fig.text(
        0.99,
        0.945,
        subtitle,
        color=RR_WHITE,
        fontsize=8,
        va="center",
        ha="right",
        zorder=6,
    )
    fig.text(
        0.02, 0.855, title, color=RR_BLUE, fontsize=14, fontweight="bold", va="center"
    )
    _add_logo(fig)


def _add_logo(fig) -> None:
    if not LOGO_PATH.exists():
        return
    try:
        image = mpl.image.imread(LOGO_PATH)
    except (OSError, ValueError):
        return
    box = AnchoredOffsetbox(
        loc="upper left",
        child=OffsetImage(image, zoom=0.12),
        bbox_to_anchor=(0.005, 1.0),
        bbox_transform=fig.transFigure,
        frameon=False,
        pad=0.0,
        borderpad=0.1,
    )
    box.set_zorder(6)
    fig.add_artist(box)
