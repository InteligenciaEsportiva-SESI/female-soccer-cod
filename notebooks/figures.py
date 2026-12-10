"""Publication figures (TIFF 300 dpi).

Main text:

* Figure 1 — Torque Associations: bivariate scatterplots of relative peak
  extensor torque vs 20-m sprint time (panel A), zigzag time (panel B) and
  relative CODD (panel C), each with a univariate OLS fit and Pearson r.
* Figure 2 — Coefficient Forest: fully standardised β coefficients (SD of
  outcome per SD of predictor) for the three mechanical predictors in the
  two primary models, on one shared horizontal axis.
* Figure 3 — Sprint–Zigzag Plane: 20-m sprint time vs zigzag time for the
  22 athletes, colour-encoded by relative peak extensor torque, with lines
  of constant relative CODD. Shows how the deficit grows towards faster
  sprint times at a given zigzag time.

Supplementary:

* Supplementary Figure S1 — Median Split: bar charts comparing the
  High-Torque and Low-Torque halves on sprint, H:Q ratio and CODD, with
  Welch's t-test brackets. Descriptive only.
* Supplementary Figure S2 — Zigzag Course: schematic of the course (four
  5-m sections set at 100° to each other; three changes of direction).

No axis is inverted in any figure.

Outputs:
    figures/Figure1_TorqueAssociations.tiff
    figures/Figure2_CoefficientForest.tiff
    figures/Figure3_SprintZigzagPlane.tiff
    figures/SupplementaryFigureS1_MedianSplit.tiff
    figures/SupplementaryFigureS2_ZigzagCourse.tiff

Run from notebooks/:
    ../.venv/bin/python figures.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy import stats

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import PALETTE, PREDICTORS, SEED, standardize  # noqa: E402
from data_prep import get_iso_sample, load_data  # noqa: E402

FIGURES_DIR = SCRIPT_DIR.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

DPI = 300
FMT = "tiff"

# Standardised palette across all figures.
COLOR_PRINCIPAL = PALETTE["secondary"]   # red #c0392b — Rel_Peak_Ext_Torque (principal predictor)
COLOR_NEUTRAL = PALETTE["figure_neutral"]      # grey — neutral secondary
COLOR_LIGHT_GREY = PALETTE["figure_light"]     # light grey — Low-Torque group / guide lines
COLOR_ZERO = PALETTE["figure_reference"]       # dark slate — zero / reference lines

# Categorical median-split palette (kept for supplementary figures).
GROUP_PALETTE = {"High Torque": COLOR_PRINCIPAL, "Low Torque": COLOR_LIGHT_GREY}

# Continuous colormap: light grey ↔ saturated red, anchored on the standard palette.
TORQUE_COLORMAP = LinearSegmentedColormap.from_list(
    "torque_grey_red", [COLOR_LIGHT_GREY, COLOR_PRINCIPAL]
)

# Pretty predictor labels for forest-plot axis.
PRETTY_PREDICTOR = {
    "Rel_Peak_Ext_Torque": "Rel. Peak Ext. Torque",
    "HQ_Ratio": "H:Q Ratio",
    "RSI_DJ30": "RSI DJ30",
}
PRINCIPAL_PREDICTOR = "Rel_Peak_Ext_Torque"


def save_tiff(fig, out: Path) -> None:
    """Save as RGB TIFF (no alpha) with LZW compression at DPI."""
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, format="png", bbox_inches="tight", facecolor="white")
    buf.seek(0)
    with Image.open(buf) as im:
        im.convert("RGB").save(out, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")


def configure_journal_style() -> None:
    sns.set_style("ticks")
    plt.rcParams.update({
        "font.size": 9,
        "font.family": "sans-serif",
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })


def fit_continuous_ols(df, outcome, predictors):
    """Quick refit so figures.py is self-contained (mirrors inferential.py)."""
    X = sm.add_constant(
        np.column_stack([standardize(df[p]).values for p in predictors])
    )
    model = sm.OLS(df[outcome].values, X).fit()
    coefs = []
    for i, name in enumerate(predictors, start=1):
        ci = model.conf_int()
        coefs.append({
            "predictor": name,
            "estimate": float(model.params[i]),
            "lower_95": float(ci[i, 0]),
            "upper_95": float(ci[i, 1]),
            "p_value": float(model.pvalues[i]),
        })
    return coefs


def figure_1_torque_associations(iso) -> None:
    panels = [
        ("Sprint_20m_Best", "20 m sprint time (s)", COLOR_NEUTRAL, "A"),
        ("ZigZag_Best", "Zigzag time (s)", COLOR_NEUTRAL, "B"),
        ("CODD_Rel", "Relative CODD (%)", COLOR_PRINCIPAL, "C"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
    report = []
    for ax, (var, ylabel, colour, letter) in zip(axes, panels):
        r, p = stats.pearsonr(iso["Rel_Peak_Ext_Torque"], iso[var])
        sns.regplot(
            x="Rel_Peak_Ext_Torque", y=var, data=iso, ax=ax, color=colour,
            scatter_kws={"s": 26, "alpha": 0.7}, line_kws={"linewidth": 1.5},
            seed=SEED,  # the confidence band is bootstrapped; seeded for identical re-runs
        )
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_title(letter, loc="left", fontweight="bold")
        p_txt = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
        ax.set_title(f"r = {r:.2f}, {p_txt}".replace("-", "−"), loc="right", fontsize=8)
        report.append(f"{var} r={r:.3f} p={p:.4f}")

    fig.supxlabel("Relative peak extensor torque (N·m·kg⁻¹)", fontsize=9)
    sns.despine()
    fig.tight_layout()
    out = FIGURES_DIR / f"Figure1_TorqueAssociations.{FMT}"
    save_tiff(fig, out)
    plt.close(fig)
    print(f"Saved {out.name} | " + " | ".join(report))


def figure_2_coefficient_forest(iso) -> None:
    """Forest plot of fully standardised β coefficients for both primary models."""
    order = PREDICTORS  # principal predictor first
    y_positions = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True, sharex=True)
    for ax, outcome, outcome_label in [
        (axes[0], "Sprint_20m_Best", "20 m sprint time"),
        (axes[1], "CODD_Rel", "Relative CODD"),
    ]:
        sd_y = iso[outcome].std(ddof=0)
        coefs = fit_continuous_ols(iso, outcome, PREDICTORS)
        for ypos, pred in zip(y_positions, order):
            entry = next(c for c in coefs if c["predictor"] == pred)
            est, lo, hi = (entry[k] / sd_y for k in ("estimate", "lower_95", "upper_95"))
            colour = COLOR_PRINCIPAL if pred == PRINCIPAL_PREDICTOR else COLOR_NEUTRAL
            ax.plot([lo, hi], [ypos, ypos], color=colour, linewidth=1.6)
            ax.plot(est, ypos, marker="o", markersize=7, color=colour, zorder=3)
            cap = 0.12
            for x in (lo, hi):
                ax.plot([x, x], [ypos - cap, ypos + cap], color=colour, linewidth=1.2)
            ax.annotate(f"{est:+.2f}".replace("-", "−"), xy=(est, ypos), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7, color=colour)

        ax.axvline(0, color=COLOR_ZERO, linestyle="--", linewidth=0.7, alpha=0.6)
        ax.set_yticks(y_positions)
        ax.set_yticklabels([PRETTY_PREDICTOR[p] for p in order])
        ax.set_title(outcome_label, loc="left", fontweight="bold")
        ax.set_ylim(-0.5, len(order) - 0.5)

    fig.supxlabel("Standardised β (SD of outcome per SD of predictor)", fontsize=9)
    sns.despine()
    fig.tight_layout()
    out = FIGURES_DIR / f"Figure2_CoefficientForest.{FMT}"
    save_tiff(fig, out)
    plt.close(fig)
    print(f"Saved {out.name}")


CODD_ISOLINES = [55, 60, 65, 70, 75]


def figure_3_sprint_zigzag_plane(iso) -> None:
    """Sprint time vs zigzag time, coloured by torque, with lines of constant relative CODD."""
    fig, ax = plt.subplots(figsize=(5.4, 4.6))

    torque = iso["Rel_Peak_Ext_Torque"].values
    norm = plt.Normalize(vmin=torque.min(), vmax=torque.max())

    x, y = iso["Sprint_20m_Best"], iso["ZigZag_Best"]
    pad_x, pad_y = 0.06 * (x.max() - x.min()), 0.08 * (y.max() - y.min())
    x_lim = (x.min() - pad_x, x.max() + pad_x)
    y_lim = (y.min() - pad_y, y.max() + pad_y)

    # Relative CODD = 100 * (zigzag / sprint - 1), so each value of the
    # deficit is a straight line through the origin of this plane.
    xs = np.linspace(*x_lim, 50)
    for level in CODD_ISOLINES:
        ys = xs * (1 + level / 100)
        ax.plot(xs, ys, color=COLOR_LIGHT_GREY, linestyle="--", linewidth=0.7, zorder=1)
        inside = (ys > y_lim[0]) & (ys < y_lim[1])
        if inside.any():
            i = np.flatnonzero(inside)[-1]
            ax.annotate(f"{level}%", xy=(xs[i], ys[i]), xytext=(-3, -3), textcoords="offset points",
                        fontsize=7, color=COLOR_NEUTRAL, ha="right", va="top")

    scatter = ax.scatter(
        x, y, c=torque, cmap=TORQUE_COLORMAP, norm=norm,
        s=60, alpha=0.95, edgecolors="white", linewidth=0.6, zorder=3,
    )
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_xlabel("20 m sprint time (s)")
    ax.set_ylabel("Zigzag time (s)")

    cbar = fig.colorbar(scatter, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Rel. peak ext. torque (N·m·kg⁻¹)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    sns.despine()
    fig.tight_layout()
    out = FIGURES_DIR / f"Figure3_SprintZigzagPlane.{FMT}"
    save_tiff(fig, out)
    plt.close(fig)
    print(f"Saved {out.name}")


def supp_figure_s1_mechanism(iso) -> None:
    """Median-split bar charts (descriptive)."""
    variables = [
        ("Sprint_20m_Best", "20 m Sprint (s)"),
        ("HQ_Ratio", "H:Q Ratio (%)"),
        ("CODD_Rel", "CODD Relative (%)"),
    ]
    panel_labels = ["A", "B", "C"]

    fig, axes = plt.subplots(1, 3, figsize=(7, 3))

    for ax, (var, ylabel), label in zip(axes, variables, panel_labels):
        sns.barplot(
            x="Group", y=var, hue="Group", data=iso, ax=ax,
            palette=GROUP_PALETTE, errorbar="sd", capsize=0.1,
            order=["High Torque", "Low Torque"],
            hue_order=["High Torque", "Low Torque"],
            legend=False,
        )
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_title(label, loc="left", fontweight="bold")

        high = iso.loc[iso["Group"] == "High Torque", var].dropna()
        low = iso.loc[iso["Group"] == "Low Torque", var].dropna()
        t_stat, p_val = stats.ttest_ind(high, low, equal_var=False)

        y_max = iso[var].max()
        y_range = iso[var].max() - iso[var].min()
        bracket_y = y_max + y_range * 0.15
        bar_x = [0, 1]
        ax.plot(bar_x, [bracket_y, bracket_y], color="k", linewidth=0.8)
        ax.plot([bar_x[0], bar_x[0]], [bracket_y - y_range * 0.02, bracket_y],
                color="k", linewidth=0.8)
        ax.plot([bar_x[1], bar_x[1]], [bracket_y - y_range * 0.02, bracket_y],
                color="k", linewidth=0.8)

        p_txt = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
        ax.text(
            0.5, bracket_y + y_range * 0.02, p_txt,
            ha="center", va="bottom", fontsize=7,
        )
        ax.set_ylim(top=bracket_y + y_range * 0.15)

    sns.despine()
    fig.tight_layout()
    out = FIGURES_DIR / f"SupplementaryFigureS1_MedianSplit.{FMT}"
    save_tiff(fig, out)
    plt.close(fig)
    print(f"Saved {out.name}")


def supp_figure_s2_zigzag_course() -> None:
    """Schematic of the zigzag course: four 5-m sections set at 100° to each other."""
    half = np.deg2rad(40.0)  # each section is 40° from the main axis, so the angle at a cone is 100°
    pts = [(0.0, 0.0)]
    for k in range(4):
        sign = 1 if k % 2 == 0 else -1
        x, y = pts[-1]
        pts.append((x + 5 * np.cos(half), y + sign * 5 * np.sin(half)))
    xs, ys = zip(*pts)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(xs, ys, color=PALETTE["neutral"], lw=1.2, ls="--", zorder=1)
    for k in range(4):
        x0, y0 = pts[k]
        x1, y1 = pts[k + 1]
        ax.annotate("", xy=(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)),
                    xytext=(x0 + 0.38 * (x1 - x0), y0 + 0.38 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2), zorder=2)
        off = 0.42 if k % 2 == 0 else -0.42
        ax.text((x0 + x1) / 2 - 0.25, (y0 + y1) / 2 + off, "5 m", ha="center", va="center", fontsize=9)
    for k in (1, 2, 3):
        x, y = pts[k]
        ax.scatter([x], [y], marker="^", s=90, color="black", zorder=3)
        ax.text(x, y + (0.45 if k % 2 == 1 else -0.5), f"Cone {k}\n100°", ha="center",
                va="bottom" if k % 2 == 1 else "top", fontsize=9)
    for (x, y), label in [(pts[0], "Start gate"), (pts[-1], "Finish gate")]:
        ax.plot([x, x], [y - 0.6, y + 0.6], color="black", lw=3, zorder=3)
        ax.text(x, y - 0.8, label, ha="center", va="top", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-1.2, xs[-1] + 1.2)
    ax.set_ylim(-1.6, max(ys) + 1.5)
    ax.axis("off")
    fig.tight_layout()
    out = FIGURES_DIR / f"SupplementaryFigureS2_ZigzagCourse.{FMT}"
    save_tiff(fig, out)
    plt.close(fig)
    print(f"Saved {out.name}")


if __name__ == "__main__":
    df = load_data()
    iso = get_iso_sample(df).copy()

    median_val = iso["Rel_Peak_Ext_Torque"].median()
    iso["Group"] = np.where(
        iso["Rel_Peak_Ext_Torque"] >= median_val, "High Torque", "Low Torque"
    )

    n_high = (iso["Group"] == "High Torque").sum()
    n_low = (iso["Group"] == "Low Torque").sum()
    print(f"Isokinetic subsample n = {len(iso)} | "
          f"median torque = {median_val:.3f} | "
          f"High = {n_high}, Low = {n_low}\n")

    configure_journal_style()
    figure_1_torque_associations(iso)
    figure_2_coefficient_forest(iso)
    figure_3_sprint_zigzag_plane(iso)
    supp_figure_s1_mechanism(iso)
    supp_figure_s2_zigzag_course()
