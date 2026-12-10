"""Sensitivity of the Bayesian results to the prior.

The Bayesian arm of the first submission placed Normal(0, 1) priors on the
coefficients and HalfNormal(1) on the residual SD with the outcome in its
original units. Those priors are wide for 20-m sprint time (SD ≈ 0.12 s) but
informative for relative CODD (SD ≈ 7.4 percentage points): the coefficient
prior shrinks the coefficients, and the HalfNormal(1) prior also pulls the
residual SD below its least-squares value. This is why the Bayesian and OLS
results for CODD differed.
The Bayesian arm in `robustness_check.py` is now fitted on the z-scored
outcome.

Each primary model is refitted under four settings:

* primary        outcome z-scored, β ~ N(0, 1), σ ~ HalfNormal(1); the
                 model reported by `robustness_check.py`
* as submitted   outcome in original units, same priors; the model of the
                 first submission
* narrower       outcome z-scored, β ~ N(0, 0.5)
* wider          outcome z-scored, β ~ N(0, 2.5)

For the three standardised-outcome settings, `bayes_regression` multiplies
the posterior draws of β and σ by SD(y), so that every row is in the
outcome's original units. The posterior median of σ is reported beside the
OLS residual SD to show how far each prior moves it.

Outputs (idempotent):
    results/r1_prior_sensitivity.csv
    results/r1_prior_sensitivity_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_prior_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import OUTCOMES, PREDICTORS, RESULTS_DIR  # noqa: E402
from robustness_check import (  # noqa: E402
    FILE_HEADER, bayes_regression, load_iso_sample_clean, ols_continuous,
)

SETTINGS: list[tuple[str, dict]] = [
    ("primary", {"standardize_outcome": True, "beta_sigma": 1.0}),
    ("as submitted", {"standardize_outcome": False, "beta_sigma": 1.0}),
    ("narrower", {"standardize_outcome": True, "beta_sigma": 0.5}),
    ("wider", {"standardize_outcome": True, "beta_sigma": 2.5}),
]


def run() -> pd.DataFrame:
    df = load_iso_sample_clean()
    rows = []
    for outcome in OUTCOMES:
        ols_fit = ols_continuous(df, outcome, PREDICTORS)
        ols = {c["param"]: c for c in ols_fit["coefs"]}
        for label, kwargs in SETTINGS:
            res = bayes_regression(df, outcome, PREDICTORS, **kwargs)
            for c in res["pd_per_coef"]:
                p = c["predictor"]
                rows.append({
                    "outcome": outcome, "setting": label,
                    "outcome_scale": "z" if kwargs["standardize_outcome"] else "original",
                    "beta_prior_sd": kwargs["beta_sigma"], "param": p,
                    "posterior_median": c["median"], "hdi_lower_95": c["hdi95_lb"],
                    "hdi_upper_95": c["hdi95_ub"], "pd": c["pd"],
                    "ols_estimate": ols[p]["estimate"],
                    "sigma_posterior_median": res["sigma_median"],
                    "sigma_hdi_lower_95": res["sigma_hdi95_lb"],
                    "sigma_hdi_upper_95": res["sigma_hdi95_ub"],
                    "ols_residual_sd": ols_fit["residual_sd"],
                    "intercept_posterior_median": res["intercept_median"],
                    "outcome_mean": float(df[outcome].mean()),
                    "bayes_r2_median": res["r2_median"],
                    "bayes_r2_lower_95": res["r2_hdi_lower"], "bayes_r2_upper_95": res["r2_hdi_upper"],
                    "r_hat_max": res["r_hat_max"], "ess_bulk_min": res["ess_min"],
                    "divergent": res["n_divergent"],
                })
    return pd.DataFrame(rows)


def write_outputs(table: pd.DataFrame) -> None:
    lines = ["=" * 78, "Prior sensitivity of the Bayesian models", "=" * 78, "",
             FILE_HEADER.rstrip(), "",
             "All coefficients in the outcome's original units per SD of the predictor",
             "(predictors standardised with the population SD, ddof = 0). Intervals are 95 % HDIs.", ""]
    for outcome, sub in table.groupby("outcome", sort=False):
        lines += ["=" * 78, f"Outcome: {outcome}", "=" * 78]
        for setting, s in sub.groupby("setting", sort=False):
            r0 = s.iloc[0]
            lines.append(f"  {setting} (outcome scale: {r0['outcome_scale']}; β prior SD = {r0['beta_prior_sd']}): "
                         f"Bayes R² = {r0['bayes_r2_median']:.3f} [{r0['bayes_r2_lower_95']:.3f}, "
                         f"{r0['bayes_r2_upper_95']:.3f}]; r̂ max = {r0['r_hat_max']:.4f}; "
                         f"ESS min = {r0['ess_bulk_min']:.0f}; divergent = {r0['divergent']}")
            lines.append(f"    residual SD: posterior median = {r0['sigma_posterior_median']:.4f} "
                         f"[{r0['sigma_hdi_lower_95']:.4f}, {r0['sigma_hdi_upper_95']:.4f}] "
                         f"(OLS {r0['ols_residual_sd']:.4f}); intercept: posterior median = "
                         f"{r0['intercept_posterior_median']:.4f} (outcome mean {r0['outcome_mean']:.4f})")
            for _, r in s.iterrows():
                lines.append(f"    {r['param']:<22s} median = {r['posterior_median']:+.4f} "
                             f"[{r['hdi_lower_95']:+.4f}, {r['hdi_upper_95']:+.4f}]  pd = {r['pd']:.4f}  "
                             f"(OLS {r['ols_estimate']:+.4f})")
        lines.append("")
    (RESULTS_DIR / "r1_prior_sensitivity_summary.txt").write_text("\n".join(lines))
    table.to_csv(RESULTS_DIR / "r1_prior_sensitivity.csv", index=False)
    for name in ["r1_prior_sensitivity_summary.txt", "r1_prior_sensitivity.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    write_outputs(run())
