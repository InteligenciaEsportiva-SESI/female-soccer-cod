"""Robustness of the two primary models and effect sizes.

Both primary models (20-m sprint time and relative CODD on three
standardised predictors, n = 22) are examined for dependence on individual
athletes and their coefficients are re-expressed as effect sizes with
confidence intervals:

* leave-one-out refits (predictors re-standardised in each subset)
* Cook's distance and DFBETAS
* case-resampling bootstrap percentile CIs (5,000 resamples, seeded) for
  the coefficients; predictors are re-standardised inside each resample,
  as in the leave-one-out
* fully standardised coefficients, partial correlations (Fisher-z CI),
  Cohen's f², and R² with a 95 % CI for the population value under random
  (observed, not fixed) predictors: the sampling distribution of R² is a
  noncentral F whose noncentrality is itself chi-square distributed
  (Lee 1971; Helland 1987), inverted numerically. The bootstrap is not used
  for R²: the resampled R² is biased upwards in a sample of this size.

Outputs (idempotent):
    results/r1_robustness_leave_one_out.csv
    results/r1_robustness_influence.csv
    results/r1_robustness_effect_sizes.csv
    results/r1_robustness_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_robustness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import integrate, optimize, stats

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import (  # noqa: E402
    OUTCOMES, PREDICTORS, RESULTS_DIR, SEED, build_file_header, fisher_ci, standardize,
)
from data_prep import get_iso_sample, load_data  # noqa: E402

N_BOOT = 5000


def load_sample() -> pd.DataFrame:
    iso = get_iso_sample(load_data())
    return iso[OUTCOMES + PREDICTORS + ["Category"]].dropna().reset_index(drop=True)


def fit(df: pd.DataFrame, outcome: str):
    """Primary specification: outcome on the three predictors, z-scored within df."""
    X = sm.add_constant(pd.DataFrame({p: standardize(df[p]) for p in PREDICTORS}))
    return sm.OLS(df[outcome], X).fit()


def leave_one_out(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    rows = []
    for i in range(len(df)):
        m = fit(df.drop(index=i), outcome)
        row = {"outcome": outcome, "dropped_obs": i + 1, "dropped_category": df.loc[i, "Category"],
               "r_squared": float(m.rsquared)}
        for p in PREDICTORS:
            row[f"beta_{p}"] = float(m.params[p])
            row[f"p_{p}"] = float(m.pvalues[p])
        rows.append(row)
    return pd.DataFrame(rows)


def influence(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    infl = fit(df, outcome).get_influence()
    out = pd.DataFrame({"outcome": outcome, "obs": np.arange(1, len(df) + 1),
                        "category": df["Category"].to_numpy(),
                        "cooks_d": infl.cooks_distance[0]})
    dfbetas = infl.dfbetas  # columns: const + predictors
    for j, p in enumerate(PREDICTORS, start=1):
        out[f"dfbetas_{p}"] = dfbetas[:, j]
    return out


def bootstrap(df: pd.DataFrame, outcome: str, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    draws = []
    for _ in range(N_BOOT):
        sample = df.iloc[rng.integers(0, n, n)].reset_index(drop=True)
        m = fit(sample, outcome)
        draws.append({p: float(m.params[p]) for p in PREDICTORS})
    return pd.DataFrame(draws)


def r_squared_cdf(r2: float, rho2: float, n: int, k: int) -> float:
    """P(R² ≤ r2) for population value rho2 with multivariate-normal (random) predictors.

    Conditional on the predictors, F = (R²/k) / ((1 − R²)/(n − k − 1)) is
    noncentral F(k, n − k − 1, λ) with λ = γ·W, γ = rho2 / (1 − rho2) and
    W ~ chi-square(n − 1); the unconditional probability integrates over W
    (Lee 1971; Helland 1987).
    """
    dfe = n - k - 1
    f_obs = (r2 / k) / ((1 - r2) / dfe)
    if rho2 <= 0:
        return float(stats.f.cdf(f_obs, k, dfe))
    gamma = rho2 / (1 - rho2)

    def integrand(w: float) -> float:
        # scipy returns NaN for very large noncentrality, where the true value is 0
        cdf = stats.ncf.cdf(f_obs, k, dfe, gamma * w)
        return 0.0 if np.isnan(cdf) else float(cdf * stats.chi2.pdf(w, n - 1))

    upper = stats.chi2.ppf(1 - 1e-12, n - 1)
    value, _ = integrate.quad(integrand, 0.0, upper, limit=200, epsabs=1e-10, epsrel=1e-10)
    return float(value)


def r_squared_ci(r2: float, n: int, k: int, level: float = 0.95) -> tuple[float, float]:
    """95 % CI for the population R² under random predictors (inversion of `r_squared_cdf`)."""
    alpha = 1 - level

    def limit(target: float) -> float:
        g = lambda rho2: r_squared_cdf(r2, rho2, n, k) - target  # noqa: E731
        if g(0.0) < 0:  # even a zero population value makes the observed R² this likely
            return 0.0
        return float(optimize.brentq(g, 0.0, 0.999, xtol=1e-10))

    return limit(1 - alpha / 2), limit(alpha / 2)


def effect_sizes(df: pd.DataFrame, outcome: str, boot: pd.DataFrame) -> pd.DataFrame:
    m = fit(df, outcome)
    n, dof = len(df), int(m.df_resid)
    sd_y = df[outcome].std(ddof=0)
    ci = m.conf_int()
    rows = []
    for p in PREDICTORS:
        t = float(m.tvalues[p])
        partial_r = t / np.sqrt(t**2 + dof)
        pr_lo, pr_hi = fisher_ci(partial_r, n, n_covariates=len(PREDICTORS) - 1)
        rows.append({
            "outcome": outcome, "param": p,
            "beta": float(m.params[p]), "lower_95": float(ci.loc[p, 0]), "upper_95": float(ci.loc[p, 1]),
            "p": float(m.pvalues[p]),
            "boot_lower_95": float(boot[p].quantile(0.025)), "boot_upper_95": float(boot[p].quantile(0.975)),
            "boot_share_same_sign": float((np.sign(boot[p]) == np.sign(m.params[p])).mean()),
            "std_beta": float(m.params[p] / sd_y),
            "std_beta_lower_95": float(ci.loc[p, 0] / sd_y), "std_beta_upper_95": float(ci.loc[p, 1] / sd_y),
            "partial_r": float(partial_r), "partial_r_lower_95": pr_lo, "partial_r_upper_95": pr_hi,
        })
    out = pd.DataFrame(rows)
    out["r_squared"] = float(m.rsquared)
    r2_lo, r2_hi = r_squared_ci(float(m.rsquared), n, len(PREDICTORS))
    out["r_squared_adj"] = float(m.rsquared_adj)
    out["r_squared_lower_95"] = r2_lo
    out["r_squared_upper_95"] = r2_hi
    out["cohens_f2"] = float(m.rsquared / (1 - m.rsquared))
    return out


def run():
    df = load_sample()
    rng = np.random.default_rng(SEED)
    loo, infl, eff = [], [], []
    for outcome in OUTCOMES:
        loo.append(leave_one_out(df, outcome))
        infl.append(influence(df, outcome))
        eff.append(effect_sizes(df, outcome, bootstrap(df, outcome, rng)))
    return df, pd.concat(loo, ignore_index=True), pd.concat(infl, ignore_index=True), pd.concat(eff, ignore_index=True)


def write_outputs(df: pd.DataFrame, loo: pd.DataFrame, infl: pd.DataFrame, eff: pd.DataFrame) -> None:
    n = len(df)
    cook_cut, dfb_cut = 4 / n, 2 / np.sqrt(n)
    lines = ["=" * 78, "Robustness and effect sizes of the primary models",
             "=" * 78, "", build_file_header({"Bootstrap resamples": str(N_BOOT)}).rstrip(), "",
             "Predictors standardised to z with the population SD (ddof = 0), as in the primary models.",
             f"Sample: n = {n}; categories: " +
             ", ".join(f"{k} = {v}" for k, v in df["Category"].value_counts().sort_index().items()), ""]
    for outcome in OUTCOMES:
        e, l, f = (x[x["outcome"] == outcome] for x in (eff, loo, infl))
        lines += ["=" * 78, f"Outcome: {outcome}", "=" * 78,
                  f"  R² = {e['r_squared'].iloc[0]:.3f} (95 % CI {e['r_squared_lower_95'].iloc[0]:.3f} to "
                  f"{e['r_squared_upper_95'].iloc[0]:.3f}, random predictors); adjusted R² = "
                  f"{e['r_squared_adj'].iloc[0]:.3f}; Cohen's f² = {e['cohens_f2'].iloc[0]:.3f}", "",
                  "  Effect sizes:"]
        for _, r in e.iterrows():
            lines += [f"    {r['param']}",
                      f"      β = {r['beta']:+.4f}  95 % CI [{r['lower_95']:+.4f}, {r['upper_95']:+.4f}]  p = {r['p']:.4f}",
                      f"      bootstrap percentile 95 % CI [{r['boot_lower_95']:+.4f}, {r['boot_upper_95']:+.4f}]; "
                      f"same sign in {100 * r['boot_share_same_sign']:.1f} % of resamples",
                      f"      standardised β = {r['std_beta']:+.3f} [{r['std_beta_lower_95']:+.3f}, {r['std_beta_upper_95']:+.3f}]",
                      f"      partial r = {r['partial_r']:+.3f} [{r['partial_r_lower_95']:+.3f}, {r['partial_r_upper_95']:+.3f}]"]
        lines += ["", "  Leave-one-out (22 refits):"]
        for p in PREDICTORS:
            b, pv = l[f"beta_{p}"], l[f"p_{p}"]
            full = float(e.loc[e["param"] == p, "beta"].iloc[0])
            flips = int((np.sign(b) != np.sign(full)).sum())
            lines.append(f"    {p:<22s} β range [{b.min():+.4f}, {b.max():+.4f}]; sign changes = {flips}; "
                         f"p range [{pv.min():.4f}, {pv.max():.4f}]; refits with p < 0.05 = {int((pv < 0.05).sum())}")
        u15 = l[l["dropped_category"] == "U15"]
        t = "beta_Rel_Peak_Ext_Torque"
        lines.append(f"    Dropping each Under-15 athlete in turn (n = {len(u15)}): torque β range "
                     f"[{u15[t].min():+.4f}, {u15[t].max():+.4f}]")
        lines += ["", "  Influence:",
                  f"    Cook's distance: max = {f['cooks_d'].max():.3f}; observations above 4/n = {cook_cut:.3f}: "
                  f"{int((f['cooks_d'] > cook_cut).sum())}; above 1: {int((f['cooks_d'] > 1).sum())}"]
        for p in PREDICTORS:
            d = f[f"dfbetas_{p}"].abs()
            lines.append(f"    DFBETAS {p:<22s} max |value| = {d.max():.3f}; above 2/sqrt(n) = {dfb_cut:.3f}: "
                         f"{int((d > dfb_cut).sum())}")
        lines.append("")
    (RESULTS_DIR / "r1_robustness_summary.txt").write_text("\n".join(lines))
    loo.to_csv(RESULTS_DIR / "r1_robustness_leave_one_out.csv", index=False)
    infl.to_csv(RESULTS_DIR / "r1_robustness_influence.csv", index=False)
    eff.to_csv(RESULTS_DIR / "r1_robustness_effect_sizes.csv", index=False)
    for name in ["r1_robustness_summary.txt", "r1_robustness_leave_one_out.csv",
                 "r1_robustness_influence.csv", "r1_robustness_effect_sizes.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    write_outputs(*run())
