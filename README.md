# Relative Knee Extensor Torque, Linear Sprint, and Change-of-Direction Performance in Youth Female Soccer Players: A Cross-Sectional Study

**Cross-sectional associations between concentric knee extensor torque, muscular balance, linear sprint time, zigzag change-of-direction time, and change-of-direction deficit in youth female soccer players.**

This repository hosts the statistical analysis code, generated figures, and supporting scripts for the manuscript of the same name. It is intended to support transparent peer review and replication: the manuscript's primary regression models and sensitivity analyses can all be re-executed from the source files here against the de-identified dataset deposited on Zenodo.

## Status

Manuscript under peer review (second revision).

## Authors

1. **Aldo Seffrin** — SESI-SP — SESI Sport Program, São Paulo, Brazil. ORCID: [0000-0001-8229-8565](https://orcid.org/0000-0001-8229-8565)
2. **Ronaldo Kobal de Oliveira Alves Cardoso** — Brazilian Football Confederation (CBF), Rio de Janeiro, Brazil. ORCID: [0000-0003-0243-2133](https://orcid.org/0000-0003-0243-2133)
3. **Paulo Henrique Silva Marques de Azevedo** — Federal University of São Paulo (UNIFESP), Santos, Brazil. ORCID: [0000-0002-4293-9214](https://orcid.org/0000-0002-4293-9214)
4. **Rodrigo Fernandes** — SESI-SP — SESI Sport Program, São Paulo, Brazil
5. **Cesar Cavinato Cal Abad** — SESI-SP — SESI Sport Program, São Paulo, Brazil *(corresponding author — cesar.abad@sesisp.org.br)*. ORCID: [0000-0003-4988-5076](https://orcid.org/0000-0003-4988-5076)

## Study summary

A cross-sectional study of youth female soccer players from a sports programme (Under-15 and Under-17 squads). Twenty-two athletes (the isokinetic analytical sample) underwent concentric isokinetic dynamometry of the knee extensors and flexors, providing the mechanical predictors for the central analyses; the broader field battery cohort (n = 43, including those 22 athletes) additionally completed jump, sprint, change-of-direction, and intermittent-endurance assessments for descriptive context. Multiple linear regression with three standardised predictors (relative knee extensor peak torque, the hamstring-to-quadriceps (H:Q) ratio, and the reactive strength index from a 30-cm drop jump) was applied to two outcomes, 20-m sprint time and the relative change of direction deficit (CODD). These two models are the primary analysis. Because relative CODD is computed from sprint time, zigzag time was also modelled with sprint time as a covariate, and the primary models were examined in a set of sensitivity analyses (Bayesian regression with prior sensitivity, leave-one-out and influence diagnostics, chronological age as a covariate, alternative strength predictors, the Under-17 athletes alone, the weaker limb in place of the bilateral mean, and a comparison of athletes tested and not tested on the dynamometer).

**Main result.** Higher relative concentric knee extensor torque was associated with faster 20-m sprint times (β = −0.106 s per SD; 95% CI −0.158 to −0.053) and with a larger relative CODD (β = +5.32 percentage points per SD; 95% CI 1.27 to 9.37), but not with zigzag time, including after adjustment for sprint time (partial r = 0.08; 95% CI −0.37 to 0.49). Because relative CODD is computed from sprint time, the larger deficit of stronger athletes reflected their faster sprinting rather than slower change-of-direction performance. The sample is small (n = 22) and the zigzag test had moderate reliability (ICC = 0.65); the findings are exploratory.

## Data availability

The de-identified analysis dataset is deposited on Zenodo with a citable DOI under a restricted-access licence (to protect the privacy of the minor participants):

**DOI: [10.5281/zenodo.20274968](https://doi.org/10.5281/zenodo.20274968)**

Access may be granted by the corresponding author upon a reasonable request stating the intended use, in accordance with the ethical consent framework. The dataset is not committed to this repository. The Zenodo record holds the file `Database_Soccer_anon.csv`; save it as `data/Database_Soccer_ana02.csv`, the path the notebooks read.

## Repository contents

```
female-soccer-cod/
├── notebooks/                    # Analysis pipeline
│   ├── data_prep.py                  # Shared data loader + derived variables
│   ├── _common.py                    # Shared constants + helpers
│   ├── reliability.py                # Within-session reliability (ICC, CV%)
│   ├── descriptives.py               # Descriptive statistics + sample profile
│   ├── inferential.py                # Pearson correlations + primary regression models
│   ├── robustness_check.py           # Primary models by OLS + Bayesian regression
│   ├── r1_coupling.py                # Zigzag time and CODD adjusted for sprint time
│   ├── r1_robustness.py              # Leave-one-out, influence, bootstrap, effect sizes
│   ├── r1_prior_sensitivity.py       # Bayesian models under alternative priors
│   ├── r1_age_covariate.py           # Chronological age as a covariate
│   ├── r1_predictors.py              # Flexor torque, 240°/s torque, asymmetry
│   ├── r1_selection.py               # Categories; tested vs not tested athletes
│   ├── r1_subgroup.py                # Under-17 athletes only; weaker limb
│   ├── figures.py                    # Publication figures (TIFF 300 dpi)
│   └── results/                      # Generated outputs (idempotent re-runs)
│       ├── reliability_*.{txt,csv}
│       ├── descriptives_*.{txt,csv}
│       ├── inferential_*.{txt,csv}
│       ├── robustness_check_*.{txt,csv}
│       └── r1_*.{txt,csv}
├── figures/                      # Publication figures (TIFF 300 dpi)
│   ├── Figure1_TorqueAssociations.tiff
│   ├── Figure2_CoefficientForest.tiff
│   ├── Figure3_SprintZigzagPlane.tiff
│   ├── SupplementaryFigureS1_MedianSplit.tiff
│   └── SupplementaryFigureS2_ZigzagCourse.tiff
├── requirements.txt              # Python dependencies (pinned versions)
├── CITATION.cff                  # Citation metadata for the code
├── LICENSE                       # MIT
└── README.md                     # This file
```

## Reproducing the analyses

1. Clone this repository.
2. Request the dataset from the corresponding author (or the Zenodo deposit) and place the de-identified CSV at `data/Database_Soccer_ana02.csv`.
3. Create the Python environment from `requirements.txt`:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Run the analysis pipeline (Python modules, idempotent):
   ```bash
   cd notebooks
   ../.venv/bin/python reliability.py
   ../.venv/bin/python descriptives.py
   ../.venv/bin/python inferential.py
   ../.venv/bin/python robustness_check.py
   ../.venv/bin/python r1_coupling.py
   ../.venv/bin/python r1_robustness.py
   ../.venv/bin/python r1_prior_sensitivity.py
   ../.venv/bin/python r1_age_covariate.py
   ../.venv/bin/python r1_predictors.py
   ../.venv/bin/python r1_selection.py
   ../.venv/bin/python r1_subgroup.py
   ../.venv/bin/python figures.py
   ```
   Outputs are written to `notebooks/results/` and `figures/`. Random seeds are fixed, so re-running the pipeline in the pinned environment reproduces the result files.

## Analysis modules

The pipeline is broken into small, single-purpose modules. Predictors are standardised to z-scores with the population SD (denominator n) throughout.

- **`reliability.py`** — within-session reliability of the field battery, from the two trials of each test (Supplementary Table S1). Reports ICC(3,1) (two-way mixed, consistency, single rater) with its 95% confidence interval, within-subject CV%, and SEM. Includes relative CODD computed trial by trial.
- **`descriptives.py`** — descriptive statistics for the isokinetic analytical group (n = 22; Table 1) and the broader field battery cohort (n = 43; Table 2): mean, SD, t-based 95% CI, Shapiro–Wilk normality.
- **`inferential.py`** — Pearson correlations (Table 3) and the two primary multiple linear regression models with all three mechanical predictors retained (Tables 4 and 5), plus a descriptive median-split comparison (Supplementary Table S2).
- **`robustness_check.py`** — the primary models by least squares and by Bayesian regression in PyMC (NUTS, 4 chains × 2000 draws + 1000 tune, target_accept = 0.95, seed = 42). The outcome is standardised before fitting, so the weakly informative priors have the same meaning for both outcomes, and posterior estimates are converted back to the original units (Supplementary Section S4).
- **`r1_coupling.py`** — zigzag time, absolute CODD and relative CODD regressed on sprint time and the three predictors, with zero-order and partial correlations (Table 6).
- **`r1_robustness.py`** — leave-one-out refits, Cook's distance, DFBETAS, bootstrap confidence intervals, and effect sizes with confidence intervals for the primary models (Tables 4 and 5; Supplementary Section S6).
- **`r1_prior_sensitivity.py`** — the Bayesian models under a narrower and a wider prior and with the outcome in its original units (Supplementary Section S4).
- **`r1_age_covariate.py`** — the primary models with chronological age as a fourth covariate (Supplementary Section S4B).
- **`r1_predictors.py`** — correlations among predictors; models with relative knee flexor torque in place of the H:Q ratio and with torque measured at 240°·s⁻¹; description of bilateral asymmetry indices (Supplementary Section S7).
- **`r1_selection.py`** — field-battery comparison of the two categories and of athletes tested and not tested on the dynamometer (Supplementary Table S3).
- **`r1_subgroup.py`** — the primary models in the Under-17 athletes alone (n = 18) and with the weaker limb in place of the bilateral mean (Supplementary Section S9).
- **`figures.py`** — regenerates the five publication figures (TIFF 300 dpi): Figure 1 (relative torque against sprint time, zigzag time and relative CODD), Figure 2 (standardised coefficients of the primary models), Figure 3 (athletes on the plane of sprint time and zigzag time, with lines of constant relative CODD), Supplementary Figure S1 (median-split comparison), and Supplementary Figure S2 (schematic of the zigzag course).

## Citation

The manuscript is under peer review; this citation block will be updated upon acceptance.

For the dataset alone:

> Seffrin, A., Kobal de Oliveira Alves Cardoso, R., Azevedo, P., Fernandes, R., & Cal Abad, C. C. (2026). *De-identified dataset: relative knee extensor torque, sprint speed, and change-of-direction deficit in youth female soccer players* [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.20274968>

## Ethics

The study was conducted in accordance with the Declaration of Helsinki and approved by the Research Ethics Committee of the Centro Universitário FIEO (UNIFIEO), Osasco, Brazil (Opinion 5.021.137; CAAE 51970721.7.0000.5435). All participants were minors. Written informed consent was obtained from a parent or legal guardian of each athlete, and written assent, in age-appropriate language, was obtained from each athlete, before any assessment.

## License

Code and documentation: MIT — see [`LICENSE`](LICENSE).
Dataset: restricted-access via Zenodo (see *Data availability* above).
