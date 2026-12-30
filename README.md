# Heart Failure Survival Analysis

**Time-to-event modeling · Statistical inference · Survival machine learning · Deep learning**

An end-to-end research project comparing survival methods for right-censored heart failure clinical records. The goal is to estimate clinical associations and assess how statistical, ensemble, and neural survival models generalize to unseen patients.

**299 patients** · **96 deaths** · **203 censored** · **11 baseline features** · **75 held-out patients**

![Original holdout model comparison](results/figures/original_model_comparison.png)

## Research findings

Original STA 7719 results, on a stratified 75-patient holdout:

| Model | C-index ↑ | 95% bootstrap CI | Mean dynamic AUC ↑ | Integrated Brier ↓ |
|---|---:|---:|---:|---:|
| Cox PH | 0.718 | 0.609–0.828 | 0.744 | 0.171 |
| Random Survival Forest | **0.773** | 0.679–0.864 | **0.812** | **0.169** |
| Neural Cox | 0.720 | 0.621–0.823 | 0.749 | 0.178 |

RSF achieved the best observed holdout metrics, but confidence intervals overlap and the improvement in Brier score was small. This is an exploratory comparison, not proof of superiority.

![Kaplan–Meier curves](results/figures/grouped_km.png)

The original log-rank comparisons found evidence of survival-curve differences for high blood pressure (p = 0.0358) and ejection fraction above 38% (p = 0.00209). These are unadjusted exploratory comparisons. Covariate-adjusted Cox estimates implicated age, ejection fraction, serum creatinine and high blood pressure; ejection fraction showed possible non-proportional hazards (Schoenfeld test p = 0.0206). Associations do not establish causation.

![Cox hazard ratios](results/figures/clinical_hazard_ratios.png)

## Methodology

1. Validate the data and distinguish observed deaths from right-censored follow-up.
2. Estimate Kaplan–Meier curves and log-log confidence intervals; compare strata using log-rank tests.
3. Fit Efron-tie Cox proportional hazards regression and Weibull/exponential AFT models on the full cohort for descriptive inference.
4. Hold out 25% of patients, stratified by event status, for prediction. Keep follow-up time and death status out of the feature matrix.
5. Fit penalized Cox, an educational random survival forest with log-rank splits, and a small neural Cox network using Breslow risk sets and training-only early stopping.
6. Evaluate on common time horizons (AUC: 30, 90, 180, 240 days; Brier: 30–240 days in ten-day increments), with bootstrap C-index intervals and censoring-aware weights.

The original study used lifelines, scikit-survival and TensorFlow. The new lightweight implementation uses NumPy, SciPy and scikit-learn to allow a full local run without heavyweight dependencies. It is an independent implementation, not an exact reproduction of the original RSF/neural models. Original and new results are stored separately.

## Run locally

Python 3.12 recommended. The public dataset is included.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.run
python -m src.visualize
```

Use `python -m src.run --trees 128` for a larger educational forest. This may take longer; keep the original results separate.

### Interactive dashboard

Open **dashboard.html** directly in a browser, no server required. Switch between original and independent benchmarks, choose a metric, explore the subgroup plots and download the displayed results.

For a Python dashboard:

```bash
streamlit run app.py
```

### Research API

```bash
uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000/docs and inspect GET /schema. POST /survival accepts the listed feature values plus requested follow-up days. The included JSON artifact is the trained lightweight Cox model. The response is a research demonstration, not an individual medical prognosis.

## Repository

```text
data/          original UCI dataset and citation
notebooks/     modular walkthrough and historical exploratory notebook
src/           statistical estimators, ML models, evaluation, API and figures
results/       original tables, independent benchmark and figures
models/        fitted Cox JSON artifact
reports/       corrected original report and original presentation
tests/         split, leakage, estimator and model checks
dashboard.html offline interactive results dashboard
app.py         Streamlit dashboard
.github/       continuous integration
```

The uploaded exploratory notebook contains older analyses and claims superseded by the corrected final report, including earlier PH-test interpretations and model configurations. Treat the corrected report and original CSVs as authoritative historical evidence. The corrected report appendix contains the original final code; `requirements-original.txt` lists optional dependencies. The new modular notebook and scripts are the recommended runnable workflow.

## Verification

All seven unit tests passed; the three-model independent benchmark executed, and the Cox API passed HTTP request/validation tests. Original log-rank values, Cox concordance and both AFT AIC values matched the independent run to displayed precision. The offline dashboard JavaScript syntax and switching logic were checked; full browser rendering and Streamlit runtime were not tested in this environment.

## Limitations

Only 299 patients and 24 held-out deaths. A single split is insufficient for clinical validation. The PH signal for ejection fraction warrants caution. Confidence intervals are conditional on the fitted models and held-out sample. Time-dependent metrics require censoring-weight assumptions and supported follow-up horizons. Do not compare Cox partial AIC directly to full-likelihood AFT AIC. No external validation or clinical calibration is established.

**For education and research only. Not a medical diagnostic, prognosis or treatment tool.**

## Credits

Original academic project: **Sami Ahmed Mohammed**, STA 7719 Survival Analysis, University of Central Florida, Fall 2026. Original report identifies AI assistance in code and writing. Portfolio additions include a modular independent implementation, documentation, dashboard, tests and API.

Data: [UCI Heart Failure Clinical Records](https://doi.org/10.24432/C5Z89R), CC BY 4.0. See data/README.md.
