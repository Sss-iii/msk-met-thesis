# Classifying survival status in the MSK-MET metastatic cancer cohort

Code and summarized results of a master's thesis in Data Science & Society (Tilburg University).
We compare four machine learning models that classify, from routinely recorded features, whether a
patient with metastatic cancer had died by the last follow-up. We also look at which features the
models rely on, and whether their errors differ between race groups.

**Research questions (short form)**

- **Main RQ.** To what extent can logistic regression, random forest, XGBoost and TabNet identify,
  from routinely recorded features (demographic, clinical, metastatic and genomic), which patients
  with metastatic cancer have died by their last follow-up? Which features do they rely on, and do
  their errors differ between White, Black and Asian patients?
- **RQ1.** How do random forest, XGBoost and TabNet compare with each other and with a logistic
  regression baseline (ROC-AUC, Brier score, calibration)?
- **RQ1b.** How does a model trained on all cancer types compare with a model trained on a single
  cancer type, for each of the five leading causes of cancer death (non-small cell lung, colorectal,
  breast, pancreatic and prostate cancer), as measured by ROC-AUC and Brier score?
- **RQ2.** Which features do the four models rely on most (permutation importance)?
- **RQ3.** To what extent do the errors of the four models differ between White, Black and Asian
  patients (ROC-AUC, Brier score, false negative rate, false positive rate)?

## Data (not included)

The data are **not** in this repository. Only summarized results are included, with no patient-level
rows and no patient IDs.

- Dataset: MSK-MET (Nguyen et al., 2022, *Cell*), study `msk_met_2021` on cBioPortal:
  <https://www.cbioportal.org/study?id=msk_met_2021>. This is the address given in the data
  availability section of the paper; the page itself is *to verify*.
- How to get it: on the study page, open the clinical data view and download the patient/sample
  clinical data as a TSV file *(menu names to verify)*.
- Where to put it: `Data/msk_met_2021_clinical_data (1).tsv`. This exact file name, including
  " (1)", is set in `src/config.py` (`RAW_FILE`). Change it there if your file has another name.
- Integrity check: every script that reads the raw file first checks its SHA-256 against
  `config.RAW_SHA256` (`c4ece63d…cc909`) and stops if the file differs.
- Licence: see "Licenses" below. The data and any patient-level derivatives are not redistributed
  here.
- Please cite the data source: Nguyen, B., et al. (2022). Genomic characterization of metastatic
  patterns from prospective clinical sequencing of 25,000 patients. *Cell, 185*(3), 563–575.e11.
  https://doi.org/10.1016/j.cell.2022.01.003. Data also on Zenodo:
  https://doi.org/10.5281/zenodo.5801902. Cite cBioPortal as its website asks.

## Installation

- Python **3.13.0** (the version used for the results).
- Install the pinned packages:

  ```
  pip install -r requirements.txt
  ```

  The main packages are scikit-learn 1.8.0, xgboost 3.4.1, pytorch-tabnet 4.1.0, torch 2.14.1 and
  pingouin 0.6.1. All runs used the CPU only.
- Run every script from the repository root, for example `python src/01_cleaning_eda.py`. The
  scripts import each other from `src/`.

## Scripts in order of execution

Section numbers refer to Chapter 4 (Methodology and Experimental Setup) of the thesis.

| # | Script | What it does | Methods section |
|---|---|---|---|
| 1 | `src/01_cleaning_eda.py` | Fixed-rule cleaning before any split: metastatic cohort, target (deceased), race group (not a feature), columns dropped for leakage, identifiers and redundancy, recoding. Writes `data_processed/msk_met_clean.csv`. Then the descriptive EDA tables and figure data. | 4.2 Data, 4.3 Preprocessing and features |
| 2 | `src/folds.py` | The 50 outer test folds (5 folds × 10 repeats, stratified on deceased × race group), defined once for all RQs. | 4.5 Validation and hyperparameter tuning |
| – | `src/pilot/rf_depth_check.py` | Check before the main run, on training folds only, that removed random-forest depths whose train–validation ROC-AUC gap exceeded 0.10. Optional. Its output goes to `outputs/archive/`, which is not included. | 4.5 |
| 3 | `src/02_rq1_models.py` | RQ1: repeated nested cross-validation of LR, RF, XGBoost and TabNet. Preprocessing sits inside the pipeline, so it is fitted on training data only. Inner 5-fold grid search on ROC-AUC. Writes fold scores, test-fold predictions, chosen hyperparameters, the naive baseline and calibration data. `--timing` runs one fold per model as a feasibility check. | 4.3, 4.4 Models, 4.5, 4.6 |
| 4 | `src/06_statistics.py` | Corrected repeated k-fold t-test (Nadeau & Bengio) with Holm correction for all model pairs, and the best-model rule. Run it here once, so that steps 5 and 7 know the best model. | 4.6 Evaluation and statistical comparison |
| 5 | `src/03_rq1b_cancer_types.py` | RQ1b: the best model retrained per cancer type on the same 50 folds and compared with the pan-cancer predictions for the same test patients. | 4.7 RQ1b |
| 6 | `src/04_rq2_importance.py` | RQ2: permutation importance (accuracy, 100 repeats) on every outer test fold for all four models. | 4.8 RQ2 |
| 7 | `src/05_rq3_errors.py` | RQ3 for the best model: per race group ROC-AUC, Brier score, FNR and FPR at the training-fold base rate (main) and at 0.5; gaps relative to White; confusion matrices; calibration per group. | 4.9 RQ3 |
| 8 | `src/06_statistics.py` | Run again: adds the RQ1b and RQ3 tests. | 4.6, 4.7, 4.9 |
| 9 | `src/08_rq3_all_models.py` | RQ3 gap tests for all four models, from the saved predictions (no retraining). | 4.9 |
| 10 | `src/07_figures_tables.py` | All figures, display tables (`*_display.csv`) and their LaTeX versions (`*_display.tex`), from saved results only. Also draws the flowchart (`flowchart.py`) and the TabNet diagram (`tabnet_diagram.py`). | all |

**Shared modules:**

- `config.py`: every pre-specified choice (paths, seeds, feature lists, grids, thresholds, Holm
  families).
- `models.py`: preprocessing and model pipelines.
- `tabnet_wrapper.py`: TabNet as a scikit-learn estimator with an internal early-stopping set.
- `utils.py`: hash check, logging and output folders.
- `plot_style.py`: figure style.

**Safeguards:**

- `02_rq1_models.py` and `03_rq1b_cancer_types.py` refuse to overwrite finished results; move the
  old results away first.
- The run-time table in `07` (`A_methods_tab04_runtime_display`) is read from the run logs of steps
  3, 5 and 6 (`logs/`, not included). The finished table is included as a CSV.

## Seeds and fixed settings

- **Outer folds:** repeat *r* (0–9) uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=r)`.
- **Models, inner CV and the TabNet early-stopping split:** `random_state = 42`.
- **Permutation importance:** `random_state` = the seed of the fold's repeat.
- **Figures:** the jitter of the dots uses `numpy.random.default_rng(0)`; this has no effect on
  results.
- All values are in `src/config.py`.

## Expected run time and hardware

The results were produced on Windows 11 with an Intel CPU with 8 logical cores (Intel64 Family 6
Model 140) and about 16 GB RAM *(RAM to verify)*, using the CPU only.

| Step | Run time |
|---|---|
| `02_rq1_models.py` | about 20.5 h (LR 1.5 min, RF 36 min, XGBoost 4.2 h, TabNet 15.6 h) |
| `03_rq1b_cancer_types.py` | about 8.6 h |
| `04_rq2_importance.py` | about 6.5 h |
| all other scripts | seconds to a few minutes each |
| `check_rq2.py`, `check_rq1b.py` | longer than the other checks (they refit or recompute one fold per model or cancer type) |

The run times per model are in `outputs/05_methods/tables/A_methods_tab04_runtime_display.csv`.
The saved fold models need about 375 MB of disk space.

## Where the output goes

Each script writes to `outputs/<step>/` with four subfolders:

- `figures/`: 300 dpi PNG;
- `figure_data/`: the plotted numbers as CSV;
- `tables/`: result tables; `*_display.csv` and `*_display.tex` are the rounded versions shown in
  the thesis;
- `raw/`: per-fold scores and summaries.

The file prefix gives the place in the thesis: `M` = Methods, `R` = Results, `A` = Appendix.

Not included, and blocked by `.gitignore`:

- `data_processed/`;
- per-patient predictions (`raw/predictions_*.csv`);
- fitted models (`raw/*.joblib`);
- the list of individual outlier values behind the boxplot figure;
- logs;
- the run record `raw/run_info.json` and the output of the `--timing` feasibility check, written
  by `02_rq1_models.py` but not used in the thesis.

Every file in `outputs/` is either shown in the thesis or needed to produce a number, table or
figure in it. The `raw/` files hold per-fold scores and summaries (one row per model, fold,
feature or group), never one row per patient.

## Results

| RQ / part | Folder | Main files | Made by |
|---|---|---|---|
| Data and EDA | `outputs/00_data/` | `M_data_tab01_dataset` (feature groups), `M_data_fig02_target_by_race`, `M_data_fig03_cancer_types`, `A_data_*` (features, missingness, numeric summary, correlations, rare categories, features by outcome), `cleaning_summary` | `01_cleaning_eda.py`, `07_figures_tables.py` |
| Methods | `outputs/05_methods/` | `M_methods_fig01_flowchart`, `M_methods_fig02_tabnet`, `M_methods_tab01_search_ranges` (grids and chosen values), `M_methods_tab02_models`, `A_methods_tab02_outer_fold_composition`, `A_methods_tab03_libraries`, `A_methods_tab04_runtime` | `folds.py`, `07_figures_tables.py` |
| RQ1 model comparison | `outputs/01_rq1/` | `R_rq1_tab01_performance` (test ROC-AUC, Brier, calibration), `R_rq1_fig01_fold_scores` (50 folds per model, significance brackets), `R_rq1_fig02_calibration`, `A_rq1_tab02_pairwise_tests` and `R_rq1_fig04_pairwise_differences` (corrected t-tests, Holm), `A_rq1_tab03_train_validation_test`, `R_rq1_tab02_ranking`, `best_model_rq1.json`; `raw/fold_scores_rq1.csv`, `raw/summary_rq1.csv`, `raw/hyperparameters_rq1.csv` | `02_rq1_models.py`, `06_statistics.py`, `07_figures_tables.py` |
| RQ1b pan-cancer vs cancer-specific | `outputs/02_rq1b/` | `R_rq1b_tab01_comparison` (per cancer type, Holm), `R_rq1b_fig01_cancer_types` (differences with 95% CI), `A_rq1b_tab01_overfitting`; `raw/fold_scores_rq1b.csv`, `raw/summary_rq1b.csv` | `03_rq1b_cancer_types.py`, `06_statistics.py`, `07_figures_tables.py` |
| RQ2 feature importance | `outputs/03_rq2/` | `R_rq2_fig01_permutation` (top 10 per model), `R_rq2_fig02_rank_heatmap`, `A_rq2_tab01_importance` (all 34 features), `A_rq2_tab02_baseline_accuracy`; `raw/importance_per_fold_rq2.csv` | `04_rq2_importance.py`, `07_figures_tables.py` |
| RQ3 errors by race group | `outputs/04_rq3/` | `R_rq3_tab01_group_metrics`, `R_rq3_fig02_confusion_matrices`, `R_rq3_tab02_gap_tests` (best model, Holm), `R_rq3_fig03_gaps_all_models` and `A_rq3_tab03_gap_tests_all_models` (all four models), `A_rq3_fig01_calibration_by_group`, `A_rq3_tab02_gap_tests_threshold_05` (threshold 0.5); `raw/group_scores_rq3.csv`, `raw/gaps_rq3.csv`, `raw/group_scores_all_models_rq3.csv` | `05_rq3_errors.py`, `06_statistics.py`, `08_rq3_all_models.py`, `07_figures_tables.py` |

Numbers quoted in the Results text that are not in a display table are in
`outputs/01_rq1/tables/R_rq1_text_numbers.csv`, `outputs/03_rq2/tables/R_rq2_text_numbers.csv`
and `outputs/04_rq3/tables/R_rq3_text_numbers.csv`.

## Check scripts

Each check recomputes the saved results on an independent code path and prints PASS/FAIL per check.
It exits with code 1 if any check fails. The checks need the data and the full outputs, including
the per-patient predictions and fitted models that are not in this repository.

```
python src/checks/check_data.py                 # data and EDA numbers, from the raw file (30 checks)
python src/checks/check_rq1.py                  # RQ1 scores, baseline, calibration, tests, best model (35)
python src/checks/check_rq1b.py                 # RQ1b, incl. a refit of one fold per cancer type (41)
python src/checks/check_rq2.py                  # RQ2, incl. a recomputation of one fold per model (18)
python src/checks/check_rq3.py                  # RQ3 thresholds, error rates, gaps and tests (29)
python src/checks/check_statistics_pingouin.py  # t-tests and Holm verified against pingouin (8)
python src/checks/check_displays.py             # display tables, figure data, LaTeX tables (23)
```

All checks passed on the final results.

## Model info sheet

`model_info_sheet.md` answers the questions of the model info sheet of Kapoor & Narayanan. It
explains, step by step, how the split between training and test data was kept, and why each
feature is legitimate (no data leakage).

## Licenses

- **Code (`src/`):** MIT License, see `LICENSE`. The MIT License covers **only the code**.
- **Data:** the MSK-MET data are **not** included and are **not** covered by the MIT License. They
  remain the property of their owners (Memorial Sloan Kettering Cancer Center) and are
  available through cBioPortal under the
  [Creative Commons BY-NC-ND 4.0 license](https://creativecommons.org/licenses/by-nc-nd/4.0/).
  Anyone who downloads the data must follow its terms:
  - attribution;
  - no commercial use;
  - no redistribution of adapted versions of the data.
- **Results (`outputs/`):** aggregated results derived from the MSK-MET data (performance per
  model and fold, summary statistics, figures). They contain no patient-level records. They are
  shared for transparency and reproducibility of the thesis, for non-commercial use only. They are
  not covered by the MIT License and are subject to the data license and its attribution
  requirement.

## Code notes

Comments of the form `# adapted from Lecture N, cell M` mark code that closely follows a course
lecture notebook.
