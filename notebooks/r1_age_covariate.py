"""Chronological age as a covariate in the primary models.

Replaces the withdrawn menstrual-status sensitivity arm. Both primary models
(20-m sprint time and relative CODD on three standardised predictors, n = 22)
are re-estimated with chronological age added as a fourth standardised
covariate, by OLS and by Bayesian regression. The Bayesian arm is fitted on
the z-scored outcome (β ~ N(0, 1), σ ~ HalfNormal(1) in SD units) and its
posterior is reported in the outcome's original units, as in the primary
Bayesian model of `robustness_check.py`. The question is
whether the coefficients of the three mechanical predictors keep their sign
and size.

Also reports the correlations of age with each predictor and outcome within
the tested group.

Outputs (idempotent):
    results/r1_age_covariate_coefs.csv
    results/r1_age_covariate_correlations.csv
    results/r1_age_covariate_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_age_covariate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import OUTCOMES, PREDICTORS, RESULTS_DIR, pearson_with_ci  # noqa: E402
from data_prep import get_iso_sample, load_data  # noqa: E402
from robustness_check import FILE_HEADER, bayes_regression, ols_continuous  # noqa: E402

AGE = "Age"
AGE_PREDICTORS = PREDICTORS + [AGE]


def load_sample() -> pd.DataFrame:
    iso = get_iso_sample(load_data())
    return iso[OUTCOMES + PREDICTORS + [AGE, "ZigZag_Best"]].dropna().copy()


def run() -> tuple[pd.DataFrame, pd.DataFrame, list[str], int]:
    df = load_sample()
    coef_rows, text = [], []
    for outcome in OUTCOMES:
        fits = {
            "main": (ols_continuous(df, outcome, PREDICTORS),
                     bayes_regression(df, outcome, PREDICTORS, standardize_outcome=True)),
            "age-adjusted": (ols_continuous(df, outcome, AGE_PREDICTORS),
                             bayes_regression(df, outcome, AGE_PREDICTORS, standardize_outcome=True)),
        }
        text += ["=" * 78, f"Outcome: {outcome}", "=" * 78]
        for arm, (ols, bayes) in fits.items():
            text.append(f"  {arm:<13s} OLS R² = {ols['r_squared']:.3f}, adj. R² = {ols['r_squared_adj']:.3f}; "
                        f"Bayes R² median = {bayes['r2_median']:.3f}; r̂ max = {bayes['r_hat_max']:.4f}, "
                        f"ESS min = {bayes['ess_min']:.0f}, divergent = {bayes['n_divergent']}")
            pd_map = {p["predictor"]: p for p in bayes["pd_per_coef"]}
            for c in ols["coefs"]:
                if c["param"] == "const":
                    continue
                b = pd_map[c["param"]]
                coef_rows.append({
                    "outcome": outcome, "arm": arm, "param": c["param"],
                    "ols_estimate": c["estimate"], "ols_lower_95": c["lower_95"],
                    "ols_upper_95": c["upper_95"], "ols_p": c["p_value"],
                    "bayes_median": b["median"], "bayes_hdi_lower_95": b["hdi95_lb"],
                    "bayes_hdi_upper_95": b["hdi95_ub"], "bayes_pd": b["pd"],
                    "bayes_r2_median": bayes["r2_median"],
                    "ols_r_squared": ols["r_squared"], "ols_r_squared_adj": ols["r_squared_adj"],
                })
        sub = pd.DataFrame([r for r in coef_rows if r["outcome"] == outcome])
        for title, fmt in [
            ("OLS: β [95 % CI] p", lambda r: f"{r['ols_estimate']:+.3f} [{r['ols_lower_95']:+.3f}, "
                                             f"{r['ols_upper_95']:+.3f}] p={r['ols_p']:.3f}"),
            ("Bayes (standardised outcome): median [95 % HDI] pd", lambda r: f"{r['bayes_median']:+.3f} [{r['bayes_hdi_lower_95']:+.3f}, "
                                                      f"{r['bayes_hdi_upper_95']:+.3f}] pd={r['bayes_pd']:.4f}"),
        ]:
            text += ["", f"  {title}", f"  {'param':<22s} {'main':<40s} {'age-adjusted':<40s}"]
            for param in AGE_PREDICTORS:
                cells = []
                for arm in ["main", "age-adjusted"]:
                    row = sub[(sub["arm"] == arm) & (sub["param"] == param)]
                    cells.append("—" if row.empty else fmt(row.iloc[0]))
                text.append(f"  {param:<22s} {cells[0]:<40s} {cells[1]:<40s}")
        text.append("")

    # Zigzag time adjusted for sprint time (the coupling analysis of
    # r1_coupling.py, model A1b) with age added: age is the only variable
    # correlated with zigzag time in the tested group.
    zz_predictors = ["Sprint_20m_Best", "Rel_Peak_Ext_Torque", AGE]
    zz = ols_continuous(df, "ZigZag_Best", zz_predictors)
    text += ["=" * 78, "Zigzag time ~ sprint time + relative extensor torque + age (OLS)", "=" * 78,
             f"  R² = {zz['r_squared']:.3f}, adj. R² = {zz['r_squared_adj']:.3f}"]
    for c in zz["coefs"]:
        if c["param"] == "const":
            continue
        text.append(f"  {c['param']:<22s} {c['estimate']:+.4f} [{c['lower_95']:+.4f}, "
                    f"{c['upper_95']:+.4f}] p={c['p_value']:.4f}")
        coef_rows.append({
            "outcome": "ZigZag_Best", "arm": "sprint+torque+age", "param": c["param"],
            "ols_estimate": c["estimate"], "ols_lower_95": c["lower_95"],
            "ols_upper_95": c["upper_95"], "ols_p": c["p_value"],
            "bayes_median": float("nan"), "bayes_hdi_lower_95": float("nan"),
            "bayes_hdi_upper_95": float("nan"), "bayes_pd": float("nan"),
            "bayes_r2_median": float("nan"),
            "ols_r_squared": zz["r_squared"], "ols_r_squared_adj": zz["r_squared_adj"],
        })
    text.append("")

    corr_rows = []
    for var in PREDICTORS + OUTCOMES + ["ZigZag_Best"]:
        corr_rows.append({"x": AGE, "y": var, **pearson_with_ci(df[AGE], df[var])})
    corrs = pd.DataFrame(corr_rows)
    return pd.DataFrame(coef_rows), corrs, text, len(df)


def write_outputs(coefs: pd.DataFrame, corrs: pd.DataFrame, text: list[str], n: int) -> None:
    lines = ["=" * 78, "Chronological age as a covariate", "=" * 78, "",
             FILE_HEADER.rstrip(), "",
             f"Sample: n = {n} (isokinetic subsample). All predictors, age included, standardised to z",
             "with the population SD (ddof = 0). Sensitivity analysis: five parameters on 22 observations.",
             "Bayesian arm, both columns: fitted on the z-scored outcome (β ~ N(0, 1), σ ~ HalfNormal(1)),",
             "reported in original units. Its 'main' column is the primary Bayesian model of",
             "robustness_check (the 'primary' setting of r1_prior_sensitivity).", ""]
    lines += text
    lines += ["=" * 78, "Correlations of age within the tested group (Fisher-z 95 % CI)", "=" * 78]
    for _, r in corrs.iterrows():
        lines.append(f"  r(Age, {r['y']:<20s}) = {r['r']:+.3f} [{r['lower_95']:+.3f}, {r['upper_95']:+.3f}]  "
                     f"p = {r['p']:.4f}")
    lines.append("")
    (RESULTS_DIR / "r1_age_covariate_summary.txt").write_text("\n".join(lines))
    coefs.to_csv(RESULTS_DIR / "r1_age_covariate_coefs.csv", index=False)
    corrs.to_csv(RESULTS_DIR / "r1_age_covariate_correlations.csv", index=False)
    for name in ["r1_age_covariate_summary.txt", "r1_age_covariate_coefs.csv",
                 "r1_age_covariate_correlations.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    write_outputs(*run())
