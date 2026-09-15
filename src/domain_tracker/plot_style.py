"""Physical Review B-oriented plotting defaults for :mod:`domain_tracker`.

The dimensions follow the APS/Physical Review column grid.  The defaults are
deliberately implemented with Matplotlib's bundled STIX fonts so figures render
consistently on workstations, clusters, and CI without a LaTeX installation.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib as mpl


PRB_SINGLE_COLUMN = 3.375
"""Single-column figure width in inches (APS 3 3/8 inch column)."""

PRB_DOUBLE_COLUMN = 6.8125
"""Double-column figure width in inches (APS 6 13/16 inch spread)."""

PRB_COLORS = {
    1: "#3B6EA8",
    2: "#D55E00",
    3: "#009E73",
    None: "#666666",
    # Descriptive aliases retained for non-domain plotting code.
    "black": "#000000",
    "gray": "#666666",
    "blue": "#3B6EA8",
    "orange": "#D55E00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
}
"""Colorblind-safe palette for series that also need to work in print."""

DOMAIN_TYPE_COLORS = {
    1: PRB_COLORS[1],
    2: PRB_COLORS[2],
    3: PRB_COLORS[3],
    None: PRB_COLORS[None],
    "I": PRB_COLORS[1],
    "II": PRB_COLORS[2],
    "III": PRB_COLORS[3],
    "II→III→II": PRB_COLORS[3],
    "II→III→I (CW)": PRB_COLORS[1],
    "II→III→I (CCW)": "#D62728",
}


PRB_RCPARAMS = {
    # Typography: STIX is bundled with Matplotlib and matches journal typesetting.
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.labelpad": 2.0,
    "axes.titlepad": 3.0,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    # APS-sized figure and export defaults.
    "figure.figsize": (PRB_SINGLE_COLUMN, 2.5),
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.transparent": False,
    # Thin, print-safe marks and a full four-sided frame.
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "patch.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    # Clean journal panels; functions can opt into a grid when it carries meaning.
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(
        color=[
            PRB_COLORS["blue"],
            PRB_COLORS["orange"],
            PRB_COLORS["green"],
            PRB_COLORS["red"],
            PRB_COLORS["purple"],
            PRB_COLORS["sky"],
            PRB_COLORS["gray"],
        ]
    ),
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 0.8,
    "legend.borderaxespad": 0.3,
    "image.cmap": "magma",
}


def use_prb_style() -> None:
    """Apply the package's Physical Review B defaults to future figures."""

    mpl.rcParams.update(PRB_RCPARAMS)


def style_prb_axes(axes: object | Iterable[object], *, grid: bool = False) -> None:
    """Bring existing axes in line with the PRB defaults.

    Parameters
    ----------
    axes:
        A Matplotlib ``Axes``, a NumPy axes array, or any iterable of axes.
    grid:
        Draw a light major grid.  It is off by default for journal figures.
    """

    if hasattr(axes, "flat"):
        axes_iter = axes.flat
    elif hasattr(axes, "spines"):
        axes_iter = (axes,)
    else:
        axes_iter = axes

    for ax in axes_iter:
        ax.tick_params(which="both", direction="in", top=True, right=True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(PRB_RCPARAMS["axes.linewidth"])
        if grid:
            ax.grid(True, which="major", color="0.88", linewidth=0.5)
        else:
            ax.grid(False)


def prb_figsize(*, columns: int = 1, aspect: float = 0.74) -> tuple[float, float]:
    """Return an APS column-width figure size for a chosen aspect ratio."""

    if columns not in (1, 2):
        raise ValueError("columns must be 1 or 2")
    width = PRB_SINGLE_COLUMN if columns == 1 else PRB_DOUBLE_COLUMN
    return width, width * aspect
