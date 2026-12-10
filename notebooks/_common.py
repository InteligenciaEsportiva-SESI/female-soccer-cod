"""Shared constants, helpers, and output-header builders for the analysis pipeline.

Imported by every script in this directory so that predictor/outcome names,
the standardisation convention, the file-version header format, and the
figure palette are defined in exactly one place.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# Inferential variable sets — match the manuscript Methods exactly.
PREDICTORS = ["Rel_Peak_Ext_Torque", "HQ_Ratio", "RSI_DJ30"]
OUTCOMES = ["Sprint_20m_Best", "CODD_Rel"]

# Output directory (created on import for any script that writes results).
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Figure colour palette — kept here so reliability/descriptives/figures all
# use the same visual language without hard-coding hexes.
PALETTE = {
    "primary": "#1b4d72",     # deep blue — primary predictor / sprint
    "secondary": "#c0392b",   # red — CODD / principal-predictor accent
    "accent": "#27ae60",      # green — H:Q ratio
    "neutral": "#5d6d7e",     # slate — supporting elements
    "highlight": "#f39c12",   # amber — descriptive supplementary
    "figure_neutral": "#7f8c8d",     # grey — secondary predictors in figures
    "figure_light": "#bdc3c7",       # light grey — low-torque group, guide lines
    "figure_reference": "#34495e",   # dark slate — zero / reference lines
    "background": "#fafafa",
    "grid": "#bdc3c7",
}


def standardize(s: pd.Series) -> pd.Series:
    """z-score with population SD (ddof=0) — matches PyMC default conventions."""
    return (s - s.mean()) / s.std(ddof=0)


def build_file_header(extras: dict[str, str] | None = None) -> str:
    """Return a deterministic header for results/*.txt files.

    Contains language + library versions + seed but no wall-clock timestamp,
    so re-running a script produces byte-identical output. Optional `extras`
    is merged after the canonical keys.
    """
    import scipy
    import statsmodels

    base = {
        "Python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "Seed": str(SEED),
    }
    if extras:
        base.update(extras)
    return "\n".join(f"{k}: {v}" for k, v in base.items()) + "\n"


def fisher_ci(r: float, n: int, n_covariates: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a (partial) correlation via the Fisher z transformation."""
    from scipy import stats

    se = 1.0 / np.sqrt(n - 3 - n_covariates)
    z = np.arctanh(r)
    crit = stats.norm.ppf(0.5 + level / 2)
    return float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))


def pearson_with_ci(x: pd.Series, y: pd.Series) -> dict[str, float]:
    """Pearson r with Fisher-z 95 % CI and two-sided p (pairwise-complete)."""
    from scipy import stats

    valid = pd.concat([x, y], axis=1).dropna()
    r, p = stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
    lo, hi = fisher_ci(float(r), len(valid))
    return {"r": float(r), "lower_95": lo, "upper_95": hi, "p": float(p), "n": len(valid)}


def hedges_g(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Hedges g (a minus b, pooled SD, small-sample correction) with a 95 % CI.

    The CI uses the large-sample standard error of g
    (Hedges & Olkin 1985): sqrt((n1 + n2) / (n1 * n2) + g^2 / (2 * (n1 + n2))).
    """
    a, b = a.dropna(), b.dropna()
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / pooled
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    g = j * d
    se = np.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    return {"g": float(g), "lower_95": float(g - 1.96 * se), "upper_95": float(g + 1.96 * se),
            "n1": n1, "n2": n2}
