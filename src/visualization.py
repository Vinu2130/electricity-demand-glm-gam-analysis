"""Shared plotting theme and helpers (Matplotlib + Seaborn).

One consistent theme for every figure: light surface, dark ink, recessive grid,
and a small fixed categorical order so a model keeps the same colour in every
chart of the project.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "outputs" / "plots"

# Palette (validated categorical order; see README "Figure style")
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"
NEUTRAL = "#f0efec"
POINT = "#9aa6b2"  # muted grey-blue for raw observations behind fitted lines

# One colour per model, fixed across all figures
MODEL_COLORS = {
    "OLS (linear)": BLUE,
    "OLS (quadratic temp)": VIOLET,
    "Gaussian GLM (identity)": BLUE,
    "Gaussian GLM (log)": AQUA,
    "Gamma GLM (log)": ORANGE,
    "Gaussian GAM": GREEN,
    "Gamma GAM (log)": MAGENTA,
    "XGBoost": RED,
}

DIVERGING = sns.blend_palette(["#184f95", "#6da7ec", NEUTRAL, "#ee8a88", "#a52a2a"], as_cmap=True)


def set_theme():
    sns.set_theme(context="notebook", style="whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "font.family": "DejaVu Sans",
        "lines.linewidth": 2.0,
    })


def savefig(fig, name: str):
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"{name}.png"
    fig.savefig(path, facecolor=SURFACE)
    return path


ENERGY_LABEL = "Daily energy supplied (MU = GWh)"
TEMP_LABEL = "Daily mean 2 m temperature (°C)"


def actual_vs_predicted(ax, y, p, color=BLUE, title=None):
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    pad = 0.04 * (hi - lo)
    ax.scatter(y, p, s=9, alpha=0.45, color=color, edgecolor="none")
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=1, ls="--", label="y = x")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Actual (MU)")
    ax.set_ylabel("Predicted (MU)")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")


def residual_panel(resid, fitted, dates=None, title="", color=BLUE, max_lag=30, resid_label="Residual (MU)"):
    """2x2 diagnostics: residual vs fitted, Q-Q, ACF, residuals over time."""
    from statsmodels.graphics.tsaplots import plot_acf

    resid = np.asarray(resid)
    fitted = np.asarray(fitted)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=8, alpha=0.4, color=color, edgecolor="none")
    ax.axhline(0, color=INK2, lw=1)
    # LOWESS trend line through residuals
    from statsmodels.nonparametric.smoothers_lowess import lowess
    lw = lowess(resid, fitted, frac=0.3)
    ax.plot(lw[:, 0], lw[:, 1], color=INK, lw=1.8, label="LOWESS")
    ax.set_xlabel("Fitted value (MU)")
    ax.set_ylabel(resid_label)
    ax.set_title("Residuals vs fitted")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    z = (resid - resid.mean()) / resid.std(ddof=1)
    (osm, osr), (slope, inter, _) = stats.probplot(z, dist="norm")
    ax.scatter(osm, osr, s=8, alpha=0.5, color=color, edgecolor="none")
    ax.plot(osm, slope * osm + inter, color=INK2, lw=1, ls="--")
    ax.set_xlabel("Theoretical normal quantile")
    ax.set_ylabel("Standardised residual")
    ax.set_title("Normal Q-Q")

    ax = axes[1, 0]
    plot_acf(resid, lags=max_lag, ax=ax, color=color, vlines_kwargs={"colors": color}, alpha=0.05)
    ax.set_title("Residual autocorrelation (ACF)")
    ax.set_xlabel("Lag (days)")
    ax.set_ylim(-0.25, 1.05)

    ax = axes[1, 1]
    x = dates if dates is not None else np.arange(len(resid))
    ax.plot(x, resid, color=color, lw=0.6, alpha=0.8)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_title("Residuals over time")
    ax.set_ylabel(resid_label)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig
