"""Robustness checks for the primary continuous regressions.

Re-estimates the two primary outcomes (20-m sprint time and relative CODD) on
the isokinetic subsample (n = 22) under two lenses and compares them
side-by-side:

* OLS continuous multiple regression with three standardised mechanical
  predictors retained.
* Weakly informative Bayesian regression (PyMC, NUTS) on the same
  specification, reporting the posterior median, the 95 % highest density
  interval (HDI) and the probability of direction (pd). The model is
  fitted on the z-scored outcome, so that the priors (β ~ N(0, 1),
  σ ~ HalfNormal(1)) are on the same footing for both outcomes, and the
  posterior is reported in the outcome's original units. The first
  submission fitted the outcome in original units, which made the same
  priors informative for relative CODD; that specification is kept as the
  "as submitted" row of `r1_prior_sensitivity.py`.

Outputs (idempotent across re-runs):
    results/robustness_check_summary.txt
    results/robustness_check_coefs.csv
    results/robustness_check_posterior_summary.csv

Run from notebooks/:
    ../.venv/bin/python robustness_check.py
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import (  # noqa: E402
    OUTCOMES,
    PREDICTORS,
    RESULTS_DIR,
    SEED,
    build_file_header,
    standardize,
)
from data_prep import get_iso_sample, load_data  # noqa: E402

np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)

import arviz as az  # noqa: E402
import pymc as pm  # noqa: E402

FILE_HEADER = build_file_header({"PyMC": pm.__version__, "ArviZ": az.__version__})


def load_iso_sample_clean() -> pd.DataFrame:
    df = load_data()
    iso = get_iso_sample(df)
    keep = OUTCOMES + PREDICTORS
    return iso[keep].dropna().copy()


def bayes_regression(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    binary_predictors: list[str] | None = None,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.95,
    seed: int = SEED,
    intercept_sigma: float = 10.0,
    beta_sigma: float = 1.0,
    sigma_scale: float = 1.0,
    standardize_outcome: bool = False,
) -> dict:
    """Weakly informative Bayesian linear regression in PyMC.

    Priors (defaults; the three scales are arguments so that the prior
    sensitivity analysis can vary them):
        β0 ~ Normal(0, intercept_sigma = 10)
        β_i ~ Normal(0, beta_sigma = 1)   (on standardised predictors)
        σ ~ HalfNormal(sigma_scale = 1)

    With ``standardize_outcome=True`` the outcome is z-scored before
    fitting, so the same priors act on SD units of the outcome. The
    returned draws and summaries are then back-transformed to the outcome's
    original units (β and σ multiplied by SD(y); β0 multiplied by SD(y) plus
    mean(y)), whichever scale the model was fitted on.

    Predictors listed in ``binary_predictors`` are passed through as raw 0/1
    instead of being z-standardised; β for such a predictor is the
    mean-difference between groups on the outcome's original scale.

    Returns posterior summary in original units (median with 95 % HDI),
    Bayesian R² (median + 95 % HDI), probability-of-direction per
    coefficient, and convergence diagnostics.
    """
    binary_set = set(binary_predictors or [])
    cols = []
    for p in predictors:
        if p in binary_set:
            cols.append(df[p].astype(float).values)
        else:
            cols.append(standardize(df[p]).values)
    X = np.column_stack(cols)
    y = standardize(df[outcome]).values if standardize_outcome else df[outcome].values
    n_pred = X.shape[1]

    with pm.Model() as model:  # noqa: F841
        β0 = pm.Normal("β0", mu=0, sigma=intercept_sigma)
        β = pm.Normal("β", mu=0, sigma=beta_sigma, shape=n_pred)
        σ = pm.HalfNormal("σ", sigma=sigma_scale)

        μ = pm.Deterministic("μ", β0 + pm.math.dot(X, β))
        y_obs = pm.Normal("y_obs", mu=μ, sigma=σ, observed=y)  # noqa: F841

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
        )

    # Diagnostics are computed directly (az.summary returns rounded text).
    rhat_ds = az.rhat(idata, var_names=["β0", "β", "σ"])
    ess_ds = az.ess(idata, var_names=["β0", "β", "σ"], method="bulk")
    rhat_values = np.concatenate([np.atleast_1d(rhat_ds[v].values).ravel() for v in ["β0", "β", "σ"]])
    ess_values = np.concatenate([np.atleast_1d(ess_ds[v].values).ravel() for v in ["β0", "β", "σ"]])
    r_hat_max = float(rhat_values.max())
    ess_min = float(ess_values.min())
    n_divergent = int(idata.sample_stats.diverging.values.sum())

    # Posterior draws, back-transformed to the outcome's original units when
    # the model was fitted on a z-scored outcome.
    y_raw = df[outcome]
    y_scale = float(y_raw.std(ddof=0)) if standardize_outcome else 1.0
    y_shift = float(y_raw.mean()) if standardize_outcome else 0.0
    post = idata.posterior
    beta_draws = post["β"].stack(sample=("chain", "draw"))
    draws = {"β0": post["β0"].values.flatten() * y_scale + y_shift}
    for i, p_name in enumerate(predictors):
        draws[p_name] = beta_draws.isel({"β_dim_0": i}).values * y_scale
    draws["σ"] = post["σ"].values.flatten() * y_scale

    # The interval is the highest density interval computed with az.hdi.
    # (The interval columns of az.summary are not used: under ArviZ 1.x they
    # were found to hold equal-tailed quantiles.)
    rows = []
    for name, s in draws.items():
        hdi = np.asarray(az.hdi(s, prob=0.95)).flatten()
        rows.append({
            "param": name, "mean": float(s.mean()), "sd": float(s.std(ddof=1)),
            "median": float(np.median(s)),
            "hdi95_lb": float(hdi[0]), "hdi95_ub": float(hdi[-1]),
        })
    summary = pd.DataFrame(rows).set_index("param")
    summary["ess_bulk"] = np.round(ess_values).astype(int)
    summary["r_hat"] = rhat_values

    pd_per_coef = []
    for p_name in predictors:
        samples = draws[p_name]
        median = float(np.median(samples))
        pd_val = float((samples > 0).mean() if median > 0 else (samples < 0).mean())
        pd_per_coef.append({
            "predictor": p_name, "median": median, "pd": pd_val,
            "hdi95_lb": float(summary.loc[p_name, "hdi95_lb"]),
            "hdi95_ub": float(summary.loc[p_name, "hdi95_ub"]),
        })

    # Bayesian R² via the variance-decomposition definition R² = Var(μ) /
    # (Var(μ) + σ²) (Gelman et al. 2019, Am. Stat.). ArviZ ≥ 1.x exposes
    # this as `bayesian_r2`; earlier `r2_score` is deprecated.
    r2_result = az.bayesian_r2(idata, pred_mean="μ", scale="σ", summary=False)
    r2_samples = np.asarray(r2_result).flatten()
    r2_median = float(np.median(r2_samples))
    r2_hdi_arr = np.asarray(az.hdi(r2_samples, prob=0.95)).flatten()
    r2_hdi_lower = float(r2_hdi_arr[0])
    r2_hdi_upper = float(r2_hdi_arr[-1])

    return {
        "outcome": outcome,
        "predictors": predictors,
        "n": len(y),
        "summary_df": summary,
        "r_hat_max": r_hat_max,
        "ess_min": ess_min,
        "n_divergent": n_divergent,
        "pd_per_coef": pd_per_coef,
        "sigma_median": float(summary.loc["σ", "median"]),
        "sigma_hdi95_lb": float(summary.loc["σ", "hdi95_lb"]),
        "sigma_hdi95_ub": float(summary.loc["σ", "hdi95_ub"]),
        "intercept_median": float(summary.loc["β0", "median"]),
        "r2_median": r2_median,
        "r2_hdi_lower": r2_hdi_lower,
        "r2_hdi_upper": r2_hdi_upper,
        "idata": idata,
    }


def _strip_summary_timestamps(text: str) -> str:
    """Replace statsmodels' wall-clock Date/Time fields with fixed placeholders
    so the rendered summary is byte-identical across runs."""
    text = re.sub(
        r"Date:\s+\w+,\s+\d+\s+\w+\s+\d+",
        "Date:                Mon, 01 Jan 1900",
        text,
    )
    text = re.sub(
        r"Time:\s+\d+:\d+:\d+",
        "Time:                        00:00:00",
        text,
    )
    return text


def ols_continuous(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    binary_predictors: list[str] | None = None,
) -> dict:
    """Continuous OLS multiple regression on standardised (or raw 0/1) predictors.

    Predictors listed in ``binary_predictors`` are passed through as raw 0/1
    instead of being z-standardised; this preserves the mean-difference
    interpretation for binary covariates.
    """
    from scipy.stats import shapiro
    from statsmodels.stats.diagnostic import het_breuschpagan

    binary_set = set(binary_predictors or [])
    X_cols = {}
    for p in predictors:
        if p in binary_set:
            X_cols[p] = df[p].astype(float)
        else:
            X_cols[p] = standardize(df[p])
    X = pd.DataFrame(X_cols)
    X = sm.add_constant(X)
    y = df[outcome]

    model = sm.OLS(y, X).fit()

    sw_stat, sw_p = shapiro(model.resid)
    bp_lm, bp_lm_p, _, _ = het_breuschpagan(model.resid, X)

    coefs = []
    for name in X.columns:
        coefs.append({
            "param": name,
            "estimate": float(model.params[name]),
            "se": float(model.bse[name]),
            "lower_95": float(model.conf_int().loc[name, 0]),
            "upper_95": float(model.conf_int().loc[name, 1]),
            "p_value": float(model.pvalues[name]),
        })

    return {
        "outcome": outcome,
        "predictors": predictors,
        "n": int(model.nobs),
        "r_squared": float(model.rsquared),
        "r_squared_adj": float(model.rsquared_adj),
        "residual_sd": float(np.sqrt(model.mse_resid)),
        "coefs": coefs,
        "shapiro_p": float(sw_p),
        "breusch_pagan_p": float(bp_lm_p),
        "summary_text": str(model.summary()),
    }


def write_main_summary(
    ols_sprint, ols_codd, bayes_sprint, bayes_codd, iso
):
    """Write the headline OLS + Bayes comparison plus two CSVs."""
    lines = ["=" * 70]
    lines.append("Robustness Check — OLS continuous vs Bayesian sensitivity")
    lines.append("=" * 70)
    lines.append("")
    lines.append(FILE_HEADER)
    lines.append(f"Sample: n = {len(iso)} (isokinetic subsample)")
    lines.append(f"Outcomes: {', '.join(OUTCOMES)}")
    lines.append(f"Predictors (z-standardised, population SD, ddof = 0): {', '.join(PREDICTORS)}")
    lines.append("Bayesian model: fitted on the z-scored outcome (β ~ N(0, 1), σ ~ HalfNormal(1), "
                 "β0 ~ N(0, 10));")
    lines.append("posterior reported in the outcome's original units; intervals are 95 % HDIs.")
    lines.append("")

    for label, ols_res, bayes_res in [
        ("Sprint_20m_Best", ols_sprint, bayes_sprint),
        ("CODD_Rel", ols_codd, bayes_codd),
    ]:
        lines.append("=" * 70)
        lines.append(f"Outcome: {label}")
        lines.append("=" * 70)
        lines.append(f"OLS R²       = {ols_res['r_squared']:.3f}")
        lines.append(f"OLS Adj. R²  = {ols_res['r_squared_adj']:.3f}")
        lines.append(f"Bayes R² med = {bayes_res['r2_median']:.3f}  "
                     f"95% HDI [{bayes_res['r2_hdi_lower']:.3f}, "
                     f"{bayes_res['r2_hdi_upper']:.3f}]")
        lines.append("")
        lines.append("Bayes probability of direction by coefficient:")
        for pd_item in bayes_res["pd_per_coef"]:
            lines.append(
                f"  {pd_item['predictor']:25s}  "
                f"median = {pd_item['median']:+.4f}   pd = {pd_item['pd']:.4f}"
            )
        lines.append("")
        lines.append("Full OLS summary:")
        lines.append(_strip_summary_timestamps(ols_res["summary_text"]))
        lines.append(f"Shapiro–Wilk p: {ols_res['shapiro_p']:.4f}")
        lines.append(f"Breusch–Pagan p: {ols_res['breusch_pagan_p']:.4f}")
        lines.append("")
        lines.append("Full Bayes posterior summary:")
        lines.append(bayes_res["summary_df"].to_string(float_format=lambda v: f"{v:.4f}"))
        lines.append(
            f"\nDiagnostics: r̂_max = {bayes_res['r_hat_max']:.4f}, "
            f"ESS_bulk_min = {bayes_res['ess_min']:.0f}, "
            f"divergent = {bayes_res['n_divergent']}"
        )
        lines.append("")

    summary_path = RESULTS_DIR / "robustness_check_summary.txt"
    summary_path.write_text("\n".join(lines))
    print(f"\nWrote: {summary_path}")

    rows = []
    for res in [ols_sprint, ols_codd]:
        for c in res["coefs"]:
            rows.append({
                "outcome": res["outcome"], "model": "OLS", "param": c["param"],
                "estimate": c["estimate"], "lower_95": c["lower_95"],
                "upper_95": c["upper_95"], "scale": "95% CI",
                "pd_or_p": c["p_value"],
            })
    # Bayesian rows: posterior median, 95 % HDI and probability of direction.
    for bayes_res in [bayes_sprint, bayes_codd]:
        sdf = bayes_res["summary_df"]
        pd_map = {p["predictor"]: p["pd"] for p in bayes_res["pd_per_coef"]}
        for idx in sdf.index:
            rows.append({
                "outcome": bayes_res["outcome"], "model": "Bayes",
                "param": "const" if idx == "β0" else idx,
                "estimate": sdf.loc[idx, "median"],
                "lower_95": sdf.loc[idx, "hdi95_lb"], "upper_95": sdf.loc[idx, "hdi95_ub"],
                "scale": "95% HDI", "pd_or_p": pd_map.get(idx, ""),
            })
    coefs_df = pd.DataFrame(rows)
    coefs_path = RESULTS_DIR / "robustness_check_coefs.csv"
    coefs_df.to_csv(coefs_path, index=False)
    print(f"Wrote: {coefs_path}")

    posteriors = []
    for bayes_res in [bayes_sprint, bayes_codd]:
        sdf = bayes_res["summary_df"].reset_index()
        sdf["outcome"] = bayes_res["outcome"]
        posteriors.append(sdf)
    post_df = pd.concat(posteriors, ignore_index=True)
    post_path = RESULTS_DIR / "robustness_check_posterior_summary.csv"
    post_df.to_csv(post_path, index=False)
    print(f"Wrote: {post_path}")


if __name__ == "__main__":
    iso = load_iso_sample_clean()
    print(f"n = {len(iso)}")
    print()
    print("Descriptive stats:")
    print(iso.describe())
    print()

    ols_sprint = ols_continuous(iso, "Sprint_20m_Best", PREDICTORS)
    print("=" * 70)
    print("OLS — Sprint 20m (continuous, n = 22)")
    print("=" * 70)
    print(ols_sprint["summary_text"])

    ols_codd = ols_continuous(iso, "CODD_Rel", PREDICTORS)
    print("\n" + "=" * 70)
    print("OLS — CODD relativo (continuous, n = 22)")
    print("=" * 70)
    print(ols_codd["summary_text"])

    print("\n" + "=" * 70)
    print("Bayesian regression — Sprint 20m (weakly informative, n = 22)")
    print("=" * 70)
    bayes_sprint = bayes_regression(iso, "Sprint_20m_Best", PREDICTORS, standardize_outcome=True)
    print(bayes_sprint["summary_df"].to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nBayes R²: median = {bayes_sprint['r2_median']:.3f}, "
          f"95% HDI [{bayes_sprint['r2_hdi_lower']:.3f}, "
          f"{bayes_sprint['r2_hdi_upper']:.3f}]")

    print("\n" + "=" * 70)
    print("Bayesian regression — CODD relativo (weakly informative, n = 22)")
    print("=" * 70)
    bayes_codd = bayes_regression(iso, "CODD_Rel", PREDICTORS, standardize_outcome=True)
    print(bayes_codd["summary_df"].to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nBayes R²: median = {bayes_codd['r2_median']:.3f}, "
          f"95% HDI [{bayes_codd['r2_hdi_lower']:.3f}, "
          f"{bayes_codd['r2_hdi_upper']:.3f}]")

    write_main_summary(ols_sprint, ols_codd, bayes_sprint, bayes_codd, iso)
