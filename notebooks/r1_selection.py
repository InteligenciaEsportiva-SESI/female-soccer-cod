"""Are the tested athletes and the two categories comparable?

Isokinetic testing was performed in 22 of the 43 athletes, almost entirely
along the age category. This script describes two contrasts across the field
battery of the full cohort (n = 43):

* Under-17 versus Under-15
* tested on the dynamometer versus not tested

For each variable: n, mean and SD per group, and the standardised mean
difference (Hedges g) with a 95 % CI. Purely descriptive; no hypothesis
tests are run.

Outputs (idempotent):
    results/r1_selection_table.csv
    results/r1_selection_summary.txt

Run from notebooks/:
    ../.venv/bin/python r1_selection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from _common import RESULTS_DIR, build_file_header, hedges_g  # noqa: E402
from data_prep import get_field_sample, get_iso_sample, load_data  # noqa: E402

# Performance measures of the field battery; the "largest difference" line
# of the summary is restricted to these (age and anthropometry excluded;
# height and BMI are available for 30 of the 43 athletes only).
PERFORMANCE = [
    "SJ_Max", "CMJ_Max", "CMJ_Free_Max", "Horiz_Jump_Max",
    "Sprint_20m_Best", "ZigZag_Best", "CODD_Rel", "RSI_DJ30",
]

VARIABLES = [
    "Age", "Body_Mass", "Height", "BMI",
    "SJ_Max", "CMJ_Max", "CMJ_Free_Max", "Horiz_Jump_Max",
    "Sprint_20m_Best", "ZigZag_Best", "CODD_Rel", "RSI_DJ30",
]


def contrast(df: pd.DataFrame, mask: pd.Series, label: str, name_a: str, name_b: str) -> list[dict]:
    rows = []
    for var in VARIABLES:
        a, b = df.loc[mask, var].dropna(), df.loc[~mask, var].dropna()
        g = hedges_g(a, b)
        rows.append({
            "contrast": label, "variable": var,
            "group_a": name_a, "n_a": len(a), "mean_a": a.mean(), "sd_a": a.std(ddof=1),
            "group_b": name_b, "n_b": len(b), "mean_b": b.mean(), "sd_b": b.std(ddof=1),
            "hedges_g": g["g"], "g_lower_95": g["lower_95"], "g_upper_95": g["upper_95"],
        })
    return rows


def run() -> tuple[pd.DataFrame, dict]:
    df = load_data()
    field = get_field_sample(df)
    iso_index = get_iso_sample(df).index
    tested = pd.Series(field.index.isin(iso_index), index=field.index)
    u17 = field["Category"] == "U17"

    rows = contrast(field, u17, "category", "U17", "U15")
    rows += contrast(field, tested, "dynamometry", "tested", "not tested")
    counts = {
        "n_field": len(field),
        "tested_U17": int((tested & u17).sum()), "total_U17": int(u17.sum()),
        "tested_U15": int((tested & ~u17).sum()), "total_U15": int((~u17).sum()),
    }
    return pd.DataFrame(rows), counts


def write_outputs(table: pd.DataFrame, counts: dict) -> None:
    lines = ["=" * 78, "Comparability of categories and of tested athletes",
             "=" * 78, "", build_file_header().rstrip(), "",
             f"Field cohort: n = {counts['n_field']}",
             f"Tested on the dynamometer: {counts['tested_U17']} of {counts['total_U17']} Under-17; "
             f"{counts['tested_U15']} of {counts['total_U15']} Under-15",
             "Hedges g = (group A − group B) / pooled SD (sample SDs, ddof = 1), small-sample corrected; 95 % CI.", ""]
    for label, sub in table.groupby("contrast", sort=False):
        a, b = sub["group_a"].iloc[0], sub["group_b"].iloc[0]
        lines += ["=" * 78, f"Contrast: {a} versus {b}", "=" * 78,
                  f"  {'variable':<18s} {'n':>3s} {'mean':>8s} {'SD':>7s}   {'n':>3s} {'mean':>8s} {'SD':>7s}   "
                  f"{'g':>6s}  95% CI"]
        for _, r in sub.iterrows():
            lines.append(f"  {r['variable']:<18s} {r['n_a']:>3d} {r['mean_a']:>8.2f} {r['sd_a']:>7.2f}   "
                         f"{r['n_b']:>3d} {r['mean_b']:>8.2f} {r['sd_b']:>7.2f}   "
                         f"{r['hedges_g']:>+6.2f}  [{r['g_lower_95']:+.2f}, {r['g_upper_95']:+.2f}]")
        perf = sub[sub["variable"].isin(PERFORMANCE)]
        top = perf.loc[perf["hedges_g"].abs().idxmax()]
        lines += ["", f"  Largest |g| among the performance measures: {top['variable']} "
                      f"(g = {top['hedges_g']:+.2f})", ""]
    (RESULTS_DIR / "r1_selection_summary.txt").write_text("\n".join(lines))
    table.to_csv(RESULTS_DIR / "r1_selection_table.csv", index=False)
    for name in ["r1_selection_summary.txt", "r1_selection_table.csv"]:
        print(f"Wrote: {RESULTS_DIR / name}")


if __name__ == "__main__":
    tbl, n = run()
    write_outputs(tbl, n)
