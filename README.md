# Student Performance Prediction

Estimate a student's final Portuguese course grade from two prior grades, study habits and attendance. This supervised regression project takes a real school dataset from source validation to a tested Streamlit interface.

**Scope.** The observed outcome is the final course grade on a 0–100 scale, used as an **exam-score proxy**. A standalone exam mark was not collected. The model is designed for reflection after period two. It should not determine grades, admissions or interventions.

![Streamlit estimator with a worked example](visualizations/prediction.png)

## Quick start

Use 64-bit Python 3.10. Run from the repository root in PowerShell.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open [localhost:8503](http://127.0.0.1:8503). On Windows, use **Start-Student.cmd** on subsequent launches. On macOS/Linux use `python3.10 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`.

Training downloads the original archive if absent. To fetch a new verified copy explicitly, run `python -m src.data` with the environment activated. Training replaces the derived CSV, metrics, plots and fitted models. The bundled app can use the existing artifacts offline after dependency setup. Only load trusted joblib files.

### Try a prediction

```powershell
.\.venv\Scripts\python.exe predict.py --hours 1 --attendance 95 --sessions 100 --first 70 --second 75
```

Expected output with the supplied model is **77.6/100**. This input is a worked example, not an extra training observation. The prediction is 2.6 points above the latest grade. A mean absolute error of 3.88 points across the holdout does not define a personal confidence interval.

## 1. Define the prediction moment and source

[Cortez, P. (2008), Student Performance, UCI Machine Learning Repository](https://doi.org/10.24432/C5TG7T), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Portuguese course contains 649 real records from two secondary schools. Using one subject avoids mixing overlapping student populations. The [data card](data/README.md) documents the archive, checksum, terms and transformations.

| User entry | Mapping to training data |
|---|---|
| Average study hours per day | Multiply by seven and use the recorded weekly band. Exactly five hours maps to band 3 by convention. |
| Attendance percentage and scheduled sessions | Estimate missed sessions as total × (100 − attendance) / 100, rounding halves up. Enter totals for the same observation window. |
| Two previous scores | Enter period one and two out of 100. Source G1 and G2 are multiplied by five. |
| Prediction | Final grade G3 × 5, bounded to [0, 100] for evaluation and serving. |

Two students with 95% attendance over 100 and 200 sessions missed 5 and 10 sessions respectively. This is why the form asks for a denominator. The original absence unit may differ from local sessions. The charts use observed absence counts rather than inventing historical percentages.

## 2. Clean, split and explore

The [audit](reports/audit.json) found 33 original columns, no exact duplicate rows, no missing entries in the selected fields and no invalid selected codes. All 15 zero final grades are within the published scale. They were kept. Missing predictors would use a training-only median for numeric fields and the most frequent study band. Missing targets are dropped. Invalid codes become missing before imputation.

The same four predictor values can occur for different students. Preserve these records and keep identical profiles together by hashing predictors only. A grouped shuffle split (seed 42) reserves 20% of the **435 profiles**. This yields 537 training and 112 test rows with zero profile overlap. There are no reliable individual IDs to prove identity separation. The charts and correlations below use training rows only.

| Study time by weekly band | Attendance by recorded absences |
|---|---|
| ![Study bands](visualizations/study.png) | ![Absences](visualizations/attendance.png) |
| **Rank correlations** | **Distribution of final grades** |
| ![Correlations](visualizations/correlations.png) | ![Distribution](visualizations/distribution.png) |

![Earlier scores compared with final grade](visualizations/previous.png)

Training grades average 59.23 with a median of 60. The second-period grade has the strongest Spearman rank correlation with the final grade (0.944), followed by period one (0.877). Study band is weakly positive (0.265), and absences are weakly negative (−0.183). Spearman uses ranks so ordered study bands need no equally spaced numeric interpretation. Multiple students can share a point on a scatterplot.

## 3. Fit and explain the models

Linear Regression is the prespecified primary estimator. Grades are continuous after rescaling, the earlier grades show a roughly linear relationship with the final grade, and the small sample rewards a simple model. Ordinary least squares chooses coefficients that minimize the sum of squared training residuals. A residual is the observed grade minus its prediction.

The pipeline one-hot encodes study bands so the effect of moving between bands need not be constant. The lowest band is the reference. From [the fitted coefficients](reports/coefficients.json), the prediction before bounding is approximately

```text
−2.742 + 0.167 × period_1 + 0.897 × period_2
       + 0.110 × absences + study_band_adjustment

Weekly band       <2       2 to <5      5 to 10       >10
Adjustment       0.000      0.847         0.837       −0.485
```

For the example, seven weekly study hours give band 3. Five missed sessions, 70 and 75 produce −2.742 + 11.687 + 67.298 + 0.551 + 0.837 ≈ 77.6. Raising the second-period score by one point changes the raw estimate by about 0.897 when other inputs stay fixed. The small positive conditional absence coefficient differs from the negative raw correlation. Neither suggests skipping class improves grades. Student differences, correlated inputs and recording practices can change these relationships.

A **Decision Tree** uses successive threshold rules with at least eight training samples per leaf. A **Random Forest** averages 250 trees with at least three samples per leaf. Both can learn interactions. The forest runs on one worker for reproducible aggregation. Five-fold GroupKFold estimates generalization within the training partition. Each fold refits preprocessing and the model. We then refit on all training rows and evaluate the three fixed specifications on the same holdout.

## 4. Evaluate the results

| Model | Train MAE | CV MAE ± SD | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 3.909 | 3.975 ± 0.448 | 3.877 | 39.721 | 6.302 | 0.861 |
| Decision Tree | 3.416 | 4.174 ± 0.451 | 4.512 | 66.729 | 8.169 | 0.766 |
| Random Forest | 3.097 | 4.105 ± 0.429 | 4.413 | 61.863 | 7.865 | 0.783 |
| Use period 2 unchanged | — | — | 3.705 | 42.188 | 6.495 | 0.852 |

![Model comparison in Streamlit](visualizations/evaluation.png)

- **MAE** averages absolute misses in grade points. Lower is better.
- **MSE** averages squared misses, so large errors matter more. Its unit is squared points.
- **RMSE** takes the square root of MSE. It restores grade units while retaining sensitivity to larger errors.
- **R²** is one minus the model's squared error divided by squared deviations from the test mean. Here 0.861 represents about 86% of holdout variation explained. It is not classification accuracy.

**Engineering decision.** Linear Regression has the lowest CV MAE among the trained models and the best holdout RMSE. The forest's training MAE is lower, yet its validation MAE is higher, a sign of overfitting. The simple last-grade baseline actually wins on holdout MAE. If absolute error is the only cost, consider that simpler rule. Differences are based on one small split and do not establish dominance.

[Full metrics](reports/metrics.csv) · [Baseline](reports/last_grade_baseline.json) · [Model comparison chart](visualizations/models.png)

### Leakage and limits

G1 and G2 must already be known, so this cannot serve as an early-term predictor. They may also contribute directly to G3. The source does not identify the cutoff date for absences or self-reported study habits. For a [sensitivity check](reports/without_absences.json), making absences constant on the same split changed MAE to 3.903 and RMSE to 6.316. That small difference is descriptive. Only a time-stamped future cohort could validate prospective use. Keep the test set out of further tuning.

## 5. Engineering guide

| Path | Responsibility |
|---|---|
| [src/data.py](src/data.py) | Download and verify the nested archive, check ranges, remove exact duplicate records and retain only needed columns. |
| [src/model.py](src/model.py) | Validate finite inputs, convert units, create preprocessing pipelines and bound scores consistently. |
| [src/plots.py](src/plots.py) | Generate the five EDA graphics and four-metric comparison. |
| [train.py](train.py) | Split profiles, cross-validate, evaluate, persist, reload and verify each model. |
| [predict.py](predict.py) | Invoke the same prediction logic without a browser. |
| [app/main.py](app/main.py) | Collect inputs, explain the result and display metrics. |
| [notebooks/01_walkthrough.ipynb](notebooks/01_walkthrough.ipynb) | Explore training data and reconstruct a prediction from coefficients. Open in Jupyter using the project interpreter. |
| [tests/test_project.py](tests/test_project.py) | Seven checks covering source cleaning, validation, group isolation, reloaded scores, boundary cases and form submission. |
| [tests/screenshots.py](tests/screenshots.py) | Optional Chrome acceptance test. With the server running and Chrome installed, install playwright==1.66.1 and run this script to refresh both screenshots. |
| models/ · reports/ · visualizations/ | Three fitted pipelines, numerical evidence, plots and app screenshots. |
| [requirements.txt](requirements.txt) · .streamlit/config.toml | Pinned direct dependencies and local server settings. |

**Why these libraries?** Pandas maintains labeled data and supports audits. NumPy handles vectors and numerical checks. SciPy supplies numerical routines used by scikit-learn, which provides preprocessing, splitting, regressors and metrics. Seaborn produces statistical charts on Matplotlib figures. Joblib stores preprocessing and estimation together. Streamlit turns the shared Python inference logic into a form. Python's unittest runs the automated checks.

**Learning exercise.** Keep the earlier grades and attendance fixed. Compare 1.0 and 1.2 hours per day. Both map to band 3, so the estimate stays unchanged. Then change the second-period grade by five points and predict the change by hand before submitting. This shows exactly what information the model can use.
