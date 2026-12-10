"""Is the torque–CODD association produced by the index?

Relative CODD is computed from 20-m sprint time:

    CODD_rel = 100 * (zigzag - sprint) / sprint = 100 * (zigzag / sprint - 1)

so any predictor of sprint time is associated with CODD_rel by construction
unless zigzag time moves with it. This script runs the alternative analyses
on the isokinetic subsample (n = 22). All models are sensitivity analyses; the two primary models in
`inferential.py` are not re-specified here.

Models (all predictors standardised to z, outcome in original units):

* A1   zigzag time ~ sprint time + relative extensor torque + H:Q + RSI
* A1b  zigzag time ~ sprint time + relative extensor torque
* A2a  absolute CODD (zigzag - sprint, s) ~ torque + H:Q + RSI
* A2b  absolute CODD ~ sprint time + torque + H:Q + RSI
* A2c  relative CODD ~ sprint time + torque + H:Q + RSI

A2b is A1 with the outcome shifted by the covariate, so every coefficient
except the one on sprint time is identical to A1 by algebra; it is kept as
an explicit check.

Correlations: zero-order Pearson r among torque, sprint time, zigzag time,
absolute and relative CODD, and the partial correlation of torque with
zigzag time (and with each CODD index) given sprint time, with Fisher-z
95 % confidence intervals.

Outputs (idempotent):
    results/r1_coupling_summary.txt
    results/r1_coupling_coefs.csv
    results/r1_coupling_correlations.csv

Run from notebooks/:
    ../.venv/bin/python r1_coupling.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import OUTCOMES, PREDICTORS, RESULTS_DIR, build_file_header, fisher_ci  # noqa: E402
from data_prep import get_iso_sample, load_data  # noqa: E402
from inferential import continuous_ols  # noqa: E402

TORQUE = "Rel_Peak_Ext_Torque"
SPRINT = "Sprint_20m_Best"
ZIGZAG = "ZigZag_Best"
CODD_REL = "CODD_Rel"
CODD_ABS = "CODD_Abs"

MODELS: list[tuple[str, str, list[str]]] = [
    ("A1", ZIGZAG, [SPRINT] + PREDICTORS),
    ("A1b", ZIGZAG, [SPRINT, TORQUE]),
    ("A2a", CODD_ABS, PREDICTORS),
    ("A2b", CODD_ABS, [SPRINT] + PREDICTORS),
    ("A2c", CODD_REL, [SPRINT] + PREDICTORS),
]


def load_sample() -> pd.DataFrame:
    """Isokinetic subsample used by the primary models, plus absolute CODD."""
    iso = get_iso_sample(load_data())
    keep = OUTCOMES + PREDICTORS + [ZIGZAG]
    iso = iso.dropna(subset=keep).copy()
    iso[CODD_ABS] = iso[ZIGZAG] - iso[SPRINT]
    return iso


def zero_order(df: pd.DataFrame, x: str, y: str) -> dict:
    r, p = stats.pearsonr(df[x], df[y])
    lo, hi = fisher_ci(float(r), len(df))
    return {"type": "zero-order", "x": x, "y": y, "given": "",
            "r": float(r), "lower_95": lo, "upper_95": hi, "p": float(p), "n": len(df)}


def partial(df: pd.DataFrame, x: str, y: str, z: str) -> dict:
    """Partial correlation of x and y given a single covariate z."""
    r_xy = stats.pearsonr(df[x], df[y])[0]
    r_xz = stats.pearsonr(df[x], df[z])[0]
    r_yz = stats.pearsonr(df[y], df[z])[0]
    r = (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    n = len(df)
    dof = n - 3
    t = r * np.sqrt(dof / (1 - r**2))
    p = 2 * stats.t.sf(abs(t), dof)
    lo, hi = fisher_ci(float(r), n, n_covariates=1)
    return {"type": "partial", "x": x, "y": y, "given": z,
            "r": float(r), "lower_95": lo, "upper_95": hi, "p": float(p), "n": n}


def run() -> tuple[pd.DataFrame, pd.DataFrame, list[dict], pd.DataFrame]:
    df = load_sample()

    fits = []
    coef_rows = []
    for label, outcome, predictors in MODELS:
        res = continuous_ols(df, outcome, predictors)
        res["label"] = label
        fits.append(res)
        sd_y = df[outcome].std(ddof=0)
        for c in res["coefs"]:
            coef_rows.append({
                "model": label,
                "outcome": outcome,
                **c,
                # predictors are already z; dividing by SD(y) gives the fully
                # standardised coefficient (not defined for the intercept)
                "std_beta": c["estimate"] / sd_y if c["param"] != "const" else np.nan,
                "n": res["n"],
                "r_squared": res["r_squared"],
                "r_squared_adj": res["r_squared_adj"],
            })
    coefs = pd.DataFrame(coef_rows)

    corr_rows = [
        zero_order(df, TORQUE, SPRINT),
        zero_order(df, TORQUE, ZIGZAG),
        zero_order(df, TORQUE, CODD_ABS),
        zero_order(df, TORQUE, CODD_REL),
        zero_order(df, SPRINT, ZIGZAG),
        zero_order(df, SPRINT, CODD_ABS),
        zero_order(df, SPRINT, CODD_REL),
        zero_order(df, ZIGZAG, CODD_ABS),
        zero_order(df, ZIGZAG, CODD_REL),
        partial(df, TORQUE, ZIGZAG, SPRINT),
        partial(df, TORQUE, CODD_ABS, SPRINT),
        partial(df, TORQUE, CODD_REL, SPRINT),
    ]
    corrs = pd.DataFrame(corr_rows)
    return coefs, corrs, fits, df


def write_outputs(coefs: pd.DataFrame, corrs: pd.DataFrame, fits: list[dict], df: pd.DataFrame) -> None:
    lines = ["=" * 78,
             "Coupling between relative CODD and sprint time",
             "=" * 78, "",
             build_file_header().rstrip(), "",
             f"Sample: n = {len(df)} (isokinetic subsample, same rows as the primary models)",
             "Predictors standardised to z (population SD); outcomes in original units.",
             "All models below are sensitivity analyses.", ""]

    lines += ["=" * 78, "Descriptives of the quantities involved", "=" * 78]
    for v in [SPRINT, ZIGZAG, CODD_ABS, CODD_REL, TORQUE]:
        lines.append(f"  {v:<22s} mean = {df[v].mean():8.3f}  SD = {df[v].std(ddof=1):7.3f}  "
                     f"CV = {100 * df[v].std(ddof=1) / df[v].mean():5.1f} %")
    lines.append("")

    lines += ["=" * 78, "Correlations (Fisher-z 95 % CI)", "=" * 78]
    for _, r in corrs.iterrows():
        given = f" | {r['given']}" if r["given"] else ""
        lines.append(f"  {r['type']:<10s} r({r['x']}, {r['y']}{given}) = {r['r']:+.3f} "
                     f"[{r['lower_95']:+.3f}, {r['upper_95']:+.3f}]  p = {r['p']:.4f}")
    lines += ["  Note: the partial correlation of torque with absolute CODD given sprint time equals",
              "  the one with zigzag time given sprint time by algebra (absolute CODD = zigzag − sprint).",
              ""]

    for res in fits:
        lines += ["=" * 78,
                  f"Model {res['label']}: {res['outcome']} ~ " + " + ".join(res["predictors"]),
                  "=" * 78,
                  f"  n = {res['n']}   R² = {res['r_squared']:.3f}   adj. R² = {res['r_squared_adj']:.3f}   "
                  f"F({res['df_model']},{res['df_resid']}) = {res['f_statistic']:.3f}, p = {res['f_pvalue']:.4f}",
                  f"    {'param':<22s} {'estimate':>10s} {'SE':>8s} {'95% CI lower':>13s} "
                  f"{'95% CI upper':>13s} {'p':>8s} {'std beta':>9s}"]
        sub = coefs[coefs["model"] == res["label"]]
        for _, c in sub.iterrows():
            sb = f"{c['std_beta']:>+9.3f}" if pd.notna(c["std_beta"]) else f"{'':>9s}"
            lines.append(f"    {c['param']:<22s} {c['estimate']:>+10.4f} {c['se']:>8.4f} "
                         f"{c['lower_95']:>+13.4f} {c['upper_95']:>+13.4f} {c['p_value']:>8.4f} {sb}")
        lines.append(f"  Shapiro–Wilk p = {res['shapiro_p']:.4f}; Breusch–Pagan p = {res['bp_p']:.4f}; "
                     f"Durbin–Watson = {res['durbin_watson']:.3f}; max Cook's D = {res['cooks_max']:.3f}")
        lines.append("  VIF: " + "; ".join(f"{k} = {v:.2f}" for k, v in res["vif"].items()))
        lines.append("")

    a1 = coefs[(coefs["model"] == "A1") & (coefs["param"] != SPRINT) & (coefs["param"] != "const")]
    a2b = coefs[(coefs["model"] == "A2b") & (coefs["param"] != SPRINT) & (coefs["param"] != "const")]
    max_gap = float(np.abs(a1["estimate"].to_numpy() - a2b["estimate"].to_numpy()).max())
    lines += ["=" * 78, "Algebraic check", "=" * 78,
              f"  Largest difference between A1 and A2b coefficients (non-sprint terms): {max_gap:.2e}",
              "  (expected to be zero up to rounding: A2b is A1 with sprint time subtracted from the outcome)",
              ""]

    (RESULTS_DIR / "r1_coupling_summary.txt").write_text("\n".join(lines))
    coefs.to_csv(RESULTS_DIR / "r1_coupling_coefs.csv", index=False)
    corrs.to_csv(RESULTS_DIR / "r1_coupling_correlations.csv", index=False)
    for name in ["r1_coupling_summary.txt", "r1_coupling_coefs.csv", "r1_coupling_correlations.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    coefs_df, corrs_df, fit_list, sample = run()
    write_outputs(coefs_df, corrs_df, fit_list, sample)
