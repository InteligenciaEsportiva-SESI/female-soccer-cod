"""Predictor structure, alternative predictors, asymmetry.

Run on the isokinetic subsample (n = 22). All models are sensitivity analyses with the
same structure as the primary ones (three standardised predictors):

* correlation matrix among the predictors (with relative flexor torque)
  and the VIFs of the primary design
* flexor models: the H:Q ratio replaced by relative knee flexor peak torque
* 240 models: relative extensor torque and H:Q ratio measured at 240°·s⁻¹
* bilateral asymmetry indices (extensors and flexors, 60 and 240°·s⁻¹):
  description and correlations with sprint time, zigzag time and CODD

Outputs (idempotent):
    results/r1_predictors_correlations.csv
    results/r1_predictors_models.csv
    results/r1_predictors_asymmetry.csv
    results/r1_predictors_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_predictors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import OUTCOMES, PREDICTORS, RESULTS_DIR, build_file_header, pearson_with_ci  # noqa: E402
from data_prep import get_iso_sample, load_data  # noqa: E402
from inferential import continuous_ols  # noqa: E402

FLX_60 = "Rel_Peak_Flx_Torque"
EXT_240 = "Rel_Peak_Ext_Torque_240"
HQ_240 = "HQ_Ratio_240"
ASYM = ["Bilateral_Asym_Ext_60", "Bilateral_Asym_Flx_60", "Bilateral_Asym_Ext_240", "Bilateral_Asym_Flx_240"]
PERFORMANCE = ["Sprint_20m_Best", "ZigZag_Best", "CODD_Rel"]

MODEL_SETS: list[tuple[str, list[str]]] = [
    ("primary", PREDICTORS),
    ("flexor", ["Rel_Peak_Ext_Torque", FLX_60, "RSI_DJ30"]),
    ("240", [EXT_240, HQ_240, "RSI_DJ30"]),
]


def load_sample() -> pd.DataFrame:
    """Isokinetic subsample with the bilateral means needed here (same rule as data_prep)."""
    iso = get_iso_sample(load_data()).copy()
    iso[FLX_60] = iso[["PT_Flx_R_60_Rel", "PT_Flx_L_60_Rel"]].mean(axis=1)
    iso[EXT_240] = iso[["PT_Ext_R_240_Rel", "PT_Ext_L_240_Rel"]].mean(axis=1)
    iso[HQ_240] = iso[["HQ_Ratio_R_240", "HQ_Ratio_L_240"]].mean(axis=1)
    needed = OUTCOMES + PREDICTORS + ["ZigZag_Best", FLX_60, EXT_240, HQ_240] + ASYM
    return iso.dropna(subset=needed).copy()


def run():
    df = load_sample()

    corr_vars = PREDICTORS + [FLX_60, EXT_240, HQ_240]
    corr_rows = []
    for i, a in enumerate(corr_vars):
        for b in corr_vars[i + 1:]:
            corr_rows.append({"x": a, "y": b, **pearson_with_ci(df[a], df[b])})
    for a in ["HQ_Ratio", FLX_60, HQ_240, EXT_240]:
        for b in PERFORMANCE:
            corr_rows.append({"x": a, "y": b, **pearson_with_ci(df[a], df[b])})
    corrs = pd.DataFrame(corr_rows)

    model_rows, fits = [], []
    for label, predictors in MODEL_SETS:
        for outcome in OUTCOMES:
            res = continuous_ols(df, outcome, predictors)
            fits.append((label, res))
            for c in res["coefs"]:
                if c["param"] == "const":
                    continue
                model_rows.append({
                    "model_set": label, "outcome": outcome, **c,
                    "vif": res["vif"][c["param"]],
                    "r_squared": res["r_squared"], "r_squared_adj": res["r_squared_adj"],
                    "f_pvalue": res["f_pvalue"], "n": res["n"],
                })
    models = pd.DataFrame(model_rows)

    asym_rows = []
    for a in ASYM:
        x = df[a]
        row = {"index": a, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "median": x.median(),
               "min": x.min(), "max": x.max(),
               "n_above_10pct": int((x > 10).sum()), "n_above_15pct": int((x > 15).sum())}
        for perf in PERFORMANCE:
            c = pearson_with_ci(x, df[perf])
            row.update({f"r_{perf}": c["r"], f"r_{perf}_lower_95": c["lower_95"],
                        f"r_{perf}_upper_95": c["upper_95"], f"p_{perf}": c["p"]})
        asym_rows.append(row)
    asym = pd.DataFrame(asym_rows)
    return df, corrs, models, asym, fits


def write_outputs(df, corrs, models, asym, fits) -> None:
    lines = ["=" * 78, "Predictors, alternative specifications, asymmetry",
             "=" * 78, "", build_file_header().rstrip(), "",
             f"Sample: n = {len(df)} (isokinetic subsample). Sensitivity analyses.",
             "Predictors standardised to z with the population SD (ddof = 0); outcomes in original units.", "",
             "=" * 78, "Correlations (Fisher-z 95 % CI)", "=" * 78]
    for _, r in corrs.iterrows():
        lines.append(f"  r({r['x']}, {r['y']}) = {r['r']:+.3f} [{r['lower_95']:+.3f}, {r['upper_95']:+.3f}]  "
                     f"p = {r['p']:.4f}")
    lines.append("")
    for label, res in fits:
        lines += ["=" * 78, f"Model set '{label}': {res['outcome']} ~ " + " + ".join(res["predictors"]),
                  "=" * 78,
                  f"  n = {res['n']}   R² = {res['r_squared']:.3f}   adj. R² = {res['r_squared_adj']:.3f}   "
                  f"F p = {res['f_pvalue']:.4f}"]
        for c in res["coefs"]:
            if c["param"] == "const":
                continue
            lines.append(f"    {c['param']:<26s} {c['estimate']:+.4f} [{c['lower_95']:+.4f}, {c['upper_95']:+.4f}]  "
                         f"p = {c['p_value']:.4f}  VIF = {res['vif'][c['param']]:.2f}")
        lines.append(f"  Shapiro–Wilk p = {res['shapiro_p']:.4f}; Breusch–Pagan p = {res['bp_p']:.4f}; "
                     f"max Cook's D = {res['cooks_max']:.3f}")
        lines.append("")
    lines += ["=" * 78, "Bilateral asymmetry indices (%)", "=" * 78]
    for _, r in asym.iterrows():
        lines.append(f"  {r['index']}: mean = {r['mean']:.1f}, SD = {r['sd']:.1f}, median = {r['median']:.1f}, "
                     f"range {r['min']:.1f} to {r['max']:.1f}; above 10 %: {r['n_above_10pct']} of {r['n']}; "
                     f"above 15 %: {r['n_above_15pct']} of {r['n']}")
        for perf in PERFORMANCE:
            lines.append(f"      r with {perf:<16s} = {r[f'r_{perf}']:+.3f} "
                         f"[{r[f'r_{perf}_lower_95']:+.3f}, {r[f'r_{perf}_upper_95']:+.3f}]  p = {r[f'p_{perf}']:.4f}")
    lines.append("")
    (RESULTS_DIR / "r1_predictors_summary.txt").write_text("\n".join(lines))
    corrs.to_csv(RESULTS_DIR / "r1_predictors_correlations.csv", index=False)
    models.to_csv(RESULTS_DIR / "r1_predictors_models.csv", index=False)
    asym.to_csv(RESULTS_DIR / "r1_predictors_asymmetry.csv", index=False)
    for name in ["r1_predictors_summary.txt", "r1_predictors_correlations.csv",
                 "r1_predictors_models.csv", "r1_predictors_asymmetry.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    write_outputs(*run())
