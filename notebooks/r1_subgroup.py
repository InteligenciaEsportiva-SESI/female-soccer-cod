"""Under-17 athletes only, and the weaker limb in place of the bilateral mean.

Two sensitivity analyses of the primary models (20-m sprint time and relative
CODD on three standardised predictors):

* Under-17 only (n = 18). The four Under-15 athletes of the isokinetic
  subsample performed dynamometry at least 3 h after a morning field battery,
  whereas the Under-17 athletes had no earlier session that day. The primary
  models, and the partial correlation of torque with zigzag time given sprint
  time, are re-estimated without those four athletes. Predictors are
  re-standardised within the subset.
* Weaker limb (n = 22). The bilateral means of relative extensor torque and
  of the H:Q ratio are replaced by the values of the limb with the lower
  relative extensor peak torque at 60°·s⁻¹.

Least squares only: with 18 observations and four parameters the models are
reported to show the direction and size of the coefficients, not for
inference.

Outputs (idempotent):
    results/r1_subgroup_coefs.csv
    results/r1_subgroup_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_subgroup.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import OUTCOMES, PREDICTORS, RESULTS_DIR, build_file_header  # noqa: E402
from data_prep import get_iso_sample, load_data  # noqa: E402
from r1_coupling import partial  # noqa: E402
from robustness_check import ols_continuous  # noqa: E402

TORQUE, HQ, RSI = PREDICTORS
SPRINT, ZIGZAG = "Sprint_20m_Best", "ZigZag_Best"
WEAK_TORQUE, WEAK_HQ = "Rel_Peak_Ext_Torque_Weaker", "HQ_Ratio_Weaker"


def load_sample() -> pd.DataFrame:
    iso = get_iso_sample(load_data())
    right_weaker = iso["PT_Ext_R_60_Rel"] <= iso["PT_Ext_L_60_Rel"]
    iso[WEAK_TORQUE] = np.where(right_weaker, iso["PT_Ext_R_60_Rel"], iso["PT_Ext_L_60_Rel"])
    iso[WEAK_HQ] = np.where(right_weaker, iso["HQ_Ratio_R_60"], iso["HQ_Ratio_L_60"])
    cols = OUTCOMES + PREDICTORS + [ZIGZAG, WEAK_TORQUE, WEAK_HQ, "Category"]
    return iso[cols].dropna().copy()


def fit_arm(df: pd.DataFrame, arm: str, predictors: list[str], torque: str) -> tuple[list[dict], list[str]]:
    rows, text = [], []
    for outcome in OUTCOMES:
        ols = ols_continuous(df, outcome, predictors)
        text.append(f"  {outcome}: R² = {ols['r_squared']:.3f}, adj. R² = {ols['r_squared_adj']:.3f}")
        for c in ols["coefs"]:
            if c["param"] == "const":
                continue
            text.append(f"    {c['param']:<28s} {c['estimate']:+.3f} [{c['lower_95']:+.3f}, "
                        f"{c['upper_95']:+.3f}] " + ("p<0.001" if c["p_value"] < 0.001 else f"p={c['p_value']:.3f}"))
            rows.append({"arm": arm, "n": len(df), "outcome": outcome, "param": c["param"],
                         "estimate": c["estimate"], "lower_95": c["lower_95"],
                         "upper_95": c["upper_95"], "p": c["p_value"],
                         "r_squared": ols["r_squared"], "r_squared_adj": ols["r_squared_adj"]})
    pr = partial(df, torque, ZIGZAG, SPRINT)
    text.append(f"  Partial r({torque}, zigzag time | sprint time) = {pr['r']:+.3f} "
                f"[{pr['lower_95']:+.3f}, {pr['upper_95']:+.3f}], p = {pr['p']:.3f}")
    rows.append({"arm": arm, "n": len(df), "outcome": ZIGZAG, "param": f"partial r | {SPRINT}: {torque}",
                 "estimate": pr["r"], "lower_95": pr["lower_95"], "upper_95": pr["upper_95"],
                 "p": pr["p"], "r_squared": float("nan"), "r_squared_adj": float("nan")})
    return rows, text


def run() -> tuple[pd.DataFrame, list[str]]:
    df = load_sample()
    u17 = df[df["Category"] == "U17"]
    arms = [
        ("primary (n = 22)", df, PREDICTORS, TORQUE),
        ("Under-17 only", u17, PREDICTORS, TORQUE),
        ("weaker limb", df, [WEAK_TORQUE, WEAK_HQ, RSI], WEAK_TORQUE),
    ]
    rows, text = [], []
    for arm, data, predictors, torque in arms:
        text += ["=" * 78, f"{arm}: n = {len(data)}", "=" * 78]
        r, t = fit_arm(data, arm, predictors, torque)
        rows += r
        text += t + [""]
    return pd.DataFrame(rows), text


def write_outputs(coefs: pd.DataFrame, text: list[str]) -> None:
    lines = ["=" * 78, "Under-17 athletes only, and the weaker limb", "=" * 78, "",
             build_file_header().rstrip(), "",
             "Predictors standardised to z within each analysed set (population SD, ddof = 0);",
             "outcomes in original units. β [95 % CI] p, least squares.", ""]
    lines += text
    (RESULTS_DIR / "r1_subgroup_summary.txt").write_text("\n".join(lines))
    coefs.to_csv(RESULTS_DIR / "r1_subgroup_coefs.csv", index=False)
    for name in ["r1_subgroup_summary.txt", "r1_subgroup_coefs.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    write_outputs(*run())
