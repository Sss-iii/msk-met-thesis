# Model info sheet

This sheet follows the *Model Info Sheet for Detecting and Preventing Leakage in ML-based Science*
(Kapoor & Narayanan; template at <https://reproducible.cs.princeton.edu>). It explains, step by
step, why the models in this thesis do not use information they should not have.

"The thesis" means the master's thesis this repository belongs to. Section numbers refer to its
Chapter 4 (Methodology and Experimental Setup).

## Section 1: Information about the report

1. **Author(s):** the author of the master's thesis (Data Science & Society, Tilburg University).
   GitHub user name: Sss-iii.
2. **Title:** *Predicting Mortality Risk in Metastatic Cancer Patients: A Comparative Study of
   Logistic Regression, Random Forest, XGBoost, and TabNet.*
3. **Permanent link:** <https://github.com/Sss-iii/msk-met-thesis> (code and summarized results).
4. **License:**
   - Code: MIT License (`LICENSE`).
   - Data: MSK-MET, not included in this repository; available through cBioPortal under the
     Creative Commons BY-NC-ND 4.0 license.
   - No fitted models are shared.
5. **Contact:** via GitHub (<https://github.com/Sss-iii>).

## Section 2: Scientific claims

6. **Claims.** All claims are about the MSK-MET metastatic cohort and come from internal
   validation (50 test folds). They are not claims of clinical usefulness.
   1. XGBoost ranked patients who had died above patients who were alive best (mean test ROC-AUC
      0.811). This was significantly higher than logistic regression, but by only 0.011. TabNet
      (0.793) did not improve on logistic regression (0.800).
   2. For the five leading causes of cancer death (non-small cell lung, colorectal, breast,
      pancreatic, prostate), a model trained on all cancer types was never significantly worse
      than a model trained on one type only.
   3. Cancer type, subtype and liver metastases contributed most to the predictions of logistic
      regression, random forest and XGBoost; the number of metastases contributed most for TabNet
      (permutation importance).
   4. At the base-rate threshold, XGBoost flagged surviving Black patients as high risk more often
      than surviving White patients (false positive rate 5.5 percentage points higher; significant
      after Holm correction). All four models showed a gap in this direction.

   Source: `outputs/01_rq1/raw/summary_rq1.csv`,
   `outputs/01_rq1/tables/A_rq1_tab02_pairwise_tests.csv`,
   `outputs/02_rq1b/tables/R_rq1b_tab01_comparison.csv`,
   `outputs/03_rq2/tables/A_rq2_tab01_importance.csv`,
   `outputs/04_rq3/tables/R_rq3_tab02_gap_tests.csv`,
   `outputs/04_rq3/tables/A_rq3_tab03_gap_tests_all_models.csv`.
7. **Population and sample** (all claims):
   - (a) Population: patients with metastatic cancer.
   - (b) Sample: the 21,546 patients with metastatic disease in the public MSK-MET data set
     (Nguyen et al., 2022). All were treated at Memorial Sloan Kettering Cancer Center and had
     tumors sequenced with MSK-IMPACT between November 2013 and January 2020.

   Source: `outputs/00_data/tables/cleaning_summary.json`; thesis 4.2.
8. **Subsets.** The claims apply to patients sequenced at this one cancer center. They may not
   generalize to other centers, other periods or other sequencing tests, because there was no
   external validation. Claim 2 holds only for the five cancer types studied. Claim 4 compares
   only White, Black and Asian patients; the Other/Unknown group was not compared, because it
   combines several small categories and missing values.

## Section 3: Train-test split is maintained across all steps

9. **Split type: repeated nested cross-validation.**
   - Outer loop: 5 folds × 10 repeats = 50 test folds, stratified on outcome × race group. Repeat
     *r* uses seed *r* (0–9).
   - Inner loop: 5 folds within each outer training part, stratified on outcome (seed 42), for
     hyperparameter tuning.
   - There is no separate holdout set: each outer test fold is held out from all fitting and
     tuning of the models scored on it.

   Code: `src/folds.py`, `src/02_rq1_models.py`; thesis 4.5.
10. **Duplicates.** One row per patient: 21,546 rows and 21,546 unique patient IDs
    (`cleaning_summary.json`, step `unique_patient_id`). No patient appears in both the training
    and the test part of a split.
11. **Dependencies.** One sequenced sample per patient (the data hold one representative sample
    per patient; Nguyen et al., 2022). Rows are independent patients, so no grouped split was
    needed.
12. **Pre-processing steps.**
    - *Before any split* (fixed rules, nothing learned from the data):
      - selecting patients with metastatic disease;
      - coding the outcome (deceased = 1, alive = 0);
      - dropping columns (see 21);
      - coding the empty sample-site field of primary tumors as "primary sample";
      - setting negative MSI scores to missing;
      - coding the 21 metastasis flags as 0/1.
    - *Inside the model pipeline* (learned from data):
      - median imputation of numeric features;
      - robust scaling (median and IQR) for logistic regression and TabNet;
      - most-frequent imputation and one-hot encoding of categorical features.

    Code: `src/01_cleaning_eda.py`, `src/models.py`; thesis 4.3.
13. **How the split was kept during pre-processing.**
    - The fixed-rule steps use only the values in each patient's own row, or a constant list of
      columns. They use no statistics from other patients.
    - Every learned step is part of one scikit-learn `Pipeline`. That pipeline is the estimator
      inside `GridSearchCV`, which is itself the estimator inside `cross_validate`. Imputation
      values, scaling parameters and one-hot categories are therefore learned from the training
      data of each fold only (`src/02_rq1_models.py`, section 8).
14. **Modeling steps.**
    1. Choice of the hyperparameter grids, including the limit on random-forest depth (5 or 10).
    2. Hyperparameter tuning: inner 5-fold grid search on ROC-AUC, then a refit on the whole outer
       training part.
    3. Early stopping for TabNet: at most 200 epochs, patience 10.
    4. Choice of the best model for RQ1b and the detailed RQ3 analysis: the highest mean test
       ROC-AUC, as described in thesis 4.6.
    5. RQ1b: the best model retrained per cancer type with the same pipeline and grid.
15. **How the split was kept during modeling.**
    1. The grids and the depth limit were fixed before the main run, using only inner-validation
       and training scores, never test-fold scores. The depth check kept the depths whose gap
       between training and validation ROC-AUC was at most 0.10 on the training folds
       (`src/pilot/rf_depth_check.py`).
    2. Tuning used only the inner folds of the outer training part. The test fold was not seen.
    3. The TabNet early-stopping set is a stratified 20% of the data being fitted, so it is taken
       from training data only, never from a validation or test fold (`src/tabnet_wrapper.py`).
    4. The best model was chosen from the test scores of the four models. This is a choice
       between four finished models, not a tuning step: no setting of any model was changed
       after test scores were seen. RQ1b and RQ3 then evaluate this model on the same 50 test
       folds.
    5. Each cancer-specific model was tuned and trained only on the training-fold patients of its
       type, and scored on the test-fold patients of that type (`src/03_rq1b_cancer_types.py`).
16. **Evaluation steps.**
    - Test ROC-AUC and Brier score per outer test fold.
    - Calibration curves: 10 equal-sized groups per repeat, averaged over the 10 repeats.
    - Training and inner-validation ROC-AUC, as an overfitting check.
    - Naive baseline: the training-fold share of deceased patients as the prediction for
      everyone.
    - Corrected repeated k-fold t-test (Nadeau & Bengio) with Holm correction, verified against
      pingouin.
    - Permutation importance on each test fold (RQ2).
    - Error rates per race group on each test fold (RQ3).
    - Independent check scripts recompute every reported number (`src/checks/`).
17. **How the split was kept during evaluation.**
    - Every score is computed on the held-out outer test fold, with the pipeline fitted on the
      matching training part.
    - All models use the same 50 folds, so the comparisons are paired.
    - The naive baseline and the RQ3 decision threshold (the training-fold share of deceased
      patients, 0.452) are computed from training data only.
    - Permutation importance shuffles features within the test fold and uses the model fitted on
      the training part.

## Section 4: Test set is drawn from the distribution of interest

18. **Why the test sets are representative of the cohort.**
    - Each outer test fold is a random, stratified fifth of the whole cohort. Every test fold had
      the same share of deceased patients (45.2%) and about the same number of patients per race
      group (`outputs/05_methods/tables/A_methods_tab02_outer_fold_composition.csv`).
    - Over each repeat, every patient is tested exactly once.
19. **How the test sets were selected, and why this adds no selection bias to learning.**
    - The test folds were drawn at random (stratified), with fixed seeds, before any model was
      fitted, and they are the same for every model and research question (`src/folds.py`).
    - The only selection of patients, keeping those with metastatic disease, is a fixed rule on a
      field of the data set and does not depend on the outcome.
    - The cohort comes from one cancer center. This limits how far the results generalize (see 8)
      but does not create a difference between the training and test parts.
20. **Training data from earlier dates than test data.** The task is not a forecast over
    calendar time: patients were assigned to folds at random, not by date.
    - The outcome is the survival status at last follow-up. "Alive" therefore partly means "not
      yet seen to die" (thesis, Discussion, first limitation).
    - The metastatic-site features were recorded over the whole course of the disease (Nguyen et
      al., 2022). Some metastases may have appeared after the moment at which a prediction would
      be made, so these features may carry information from after that moment. This is a
      possible source of temporal leakage. It is named as the second limitation in the thesis
      Discussion; dated metastasis records would be needed to remove it.

## Section 5: Each feature used in the model is legitimate for the task

21. **Features (34) and why they are legitimate.** The full list is in the thesis, Appendix,
    table of all features; see also `outputs/00_data/tables/A_data_tab01_features.csv`.
    - **Demographic (2): age at sequencing, sex.** Known when the tumor is sequenced.
    - **Clinical (5): cancer type, cancer subtype, sample type (primary or metastasis), site of
      the sequenced sample, tumor purity.** Set by diagnosis and pathology at the time of
      sequencing.
    - **Genomic (4): tumor mutational burden, fraction of the genome altered, MSI score, MSI
      type.** Results of the sequencing test itself, so available at the time of sequencing.
    - **Metastatic (23): 21 yes/no flags of metastases per organ site, the number of metastases
      and the number of affected sites.** Routinely recorded in clinical care, and none is a
      direct proxy of death. They were recorded over the whole disease course, so some values may
      postdate the moment of prediction (see 20). This is the one feature group with a possible
      leakage risk, and the thesis reports it as a limitation.
    - **Race group is not a feature.** It was used only to stratify the splits and to compare
      errors between groups.

    **Removed columns:**
    - *Removed because they are only known once the outcome is known* (they would leak the
      outcome): overall survival time (months), age at death, age at last contact.
    - *Removed as identifiers or constants:* study ID, sample ID, number of samples per patient,
      the metastatic-patient flag (constant after selection).
    - *Removed as redundant duplicates of kept features:* for example the second FGA column,
      detailed cancer type, Oncotree code.
    - *Removed as technical sequencing variables:*
      - gene panel: a proxy for sequencing period and thus follow-up length;
      - sample coverage: a quality measure;
      - mutation count: depends on panel size; TMB is the normalized version.

    Code: `src/config.py` (`DROP_*` lists), `src/01_cleaning_eda.py`; thesis 4.3.

## Reference

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based
science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Nguyen, B., et al. (2022). Genomic characterization of metastatic patterns from prospective
clinical sequencing of 25,000 patients. *Cell, 185*(3), 563–575.e11.
https://doi.org/10.1016/j.cell.2022.01.003
