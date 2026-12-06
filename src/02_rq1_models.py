# %% [markdown]
# # 02 RQ1: model comparison with repeated nested cross-validation
#
# **RQ1.** How do random forest, XGBoost and TabNet compare with each other and with a
# logistic regression baseline in classifying survival status at last follow-up in the
# MSK-MET metastatic cohort, as measured by ROC-AUC, Brier score and calibration?
#
# **Evaluation design**: 50 outer test folds (5 folds x 10 repeats, made in
# `folds.py`, stratified on deceased x race group). Within each outer training part a 5-fold
# inner grid search (stratified on deceased) selects hyperparameters on ROC-AUC; the selected
# pipeline is refitted on that training part and evaluated on the held-out fold. All four models
# share the same 50 folds, so their scores can be compared pairwise.
#
# Run modes:
# - `python src/02_rq1_models.py --timing`: repeat 0 / fold 0 only, for every model, plus the time of
#   permutation importance and the size of one saved fold model (feasibility check before the main run; not part of the results). Output in
#   `outputs/01_rq1/raw/timing/`.
# - `python src/02_rq1_models.py`: the main run (once, after the code freeze).
#
# Code comments saying "adapted from Lecture N, cell M" mark code that follows a lecture notebook closely.

# %% [markdown]
# ## 1. Packages

# %%
import argparse
import json
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

# evaluation
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

# project modules
import config
from folds import load_outer_folds
from models import build_pipeline, read_library_defaults
from utils import output_dirs, setup_logging

# versions for the run record
import sklearn, xgboost, torch, matplotlib                                       # noqa: E401
from importlib.metadata import version
VERSIONS = {"Python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "pytorch-tabnet": version("pytorch-tabnet"),
            "torch": torch.__version__, "pandas": pd.__version__, "numpy": np.__version__,
            "matplotlib": matplotlib.__version__}

# %% [markdown]
# ## 2. Settings
# All design choices come from `config.py` (fixed before the main run).

# %%
parser = argparse.ArgumentParser()
parser.add_argument("--timing", action="store_true", help="one outer fold per model (feasibility check)")
args, _ = parser.parse_known_args()
TIMING = args.timing

SEEDS = config.OUTER_SEEDS
random_state = config.RANDOM_STATE               # models and inner CV
outer_split_num = config.N_OUTER_FOLDS
inner_split_num = config.N_INNER_FOLDS

dirs = output_dirs(config.OUT_RQ1)
OUT = dirs["raw"] / "timing" if TIMING else dirs["raw"]
OUT.mkdir(parents=True, exist_ok=True)
RUN = "timing" if TIMING else "main"
log = setup_logging(f"02_rq1_{RUN}")

# a finished main run is part of the pre-registered evidence: refuse to replace it
if not TIMING and (OUT / "fold_scores_rq1.csv").exists():
    sys.exit(f"Main-run results already in {OUT}; archive them before rerunning.")

log.info("Versions: %s", VERSIONS)
log.info("Mode: %s | seeds %s | outer folds %d | inner folds %d | random_state %d",
         RUN, SEEDS, outer_split_num, inner_split_num, random_state)

# %% [markdown]
# ## 3. Data
# The cleaned file (`01_cleaning_eda.py`) has only fixed-rule steps; everything that learns
# from data (imputation, scaling, one-hot categories) happens inside the Pipeline.

# %%
df = pd.read_csv(config.CLEAN_FILE)
y_binary = df[config.TARGET].astype(int)
base_rate = y_binary.mean()

# the cohort must match the cleaning summary before any model is fitted
assert len(df) == config.EXPECTED["n_cohort"], f"cohort size {len(df)} differs from the cleaning step"
assert round(100 * base_rate, 1) == config.EXPECTED["pct_deceased"], f"share deceased {base_rate:.3f} unexpected"
log.info("cohort: %d patients, %.2f%% deceased", len(df), 100 * base_rate)

# %% [markdown]
# ## 4. Features
# Three column types with their own preprocessing (Lecture 1 cell 28): 7 numeric, 6 categorical,
# and 21 binary mets_* flags that are passed through unchanged.

# %%
numerical_cols = config.NUMERIC_FEATURES
categorical_cols = config.CATEGORICAL_FEATURES
binary_cols = [c for c in df.columns if c.startswith("mets_")]
X = df[numerical_cols + categorical_cols + binary_cols]

assert X.shape[1] == config.N_FEATURES_EXPECTED, f"{X.shape[1]} features instead of 34"
assert config.GROUP_COL not in X.columns, "race_group must not be a predictor"
text_cols = [c for c in numerical_cols + binary_cols if not pd.api.types.is_numeric_dtype(X[c])]
assert not text_cols, f"non-numeric values in numeric/binary columns: {text_cols}"
assert not X[binary_cols].isna().any().any(), "mets_* flags are passed through, so they may not be missing"
log.info("X shape = %s (%d numeric, %d categorical, %d binary)", X.shape,
         len(numerical_cols), len(categorical_cols), len(binary_cols))

# %% [markdown]
# ## 5. Outer folds
# The fold assignment in `data_processed/outer_folds.csv` is turned into (train, test) row
# indices; passing this list to cross_validate gives every model identical test patients.

# %%
folds = load_outer_folds()
row_of = pd.Series(np.arange(len(df)), index=df[config.ID_COL])
cv_splits, fold_meta = [], []
for (repeat, fold), g in folds.groupby(["repeat", "fold"]):
    test_idx = np.sort(row_of.loc[g[config.ID_COL]].values)
    train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
    cv_splits.append((train_idx, test_idx))
    fold_meta.append({"repeat": int(repeat), "seed": int(g["seed"].iloc[0]), "fold": int(fold)})

# inner CV (stratified on deceased only); GridSearchCV applies it to the training rows it receives
inner_cv = StratifiedKFold(n_splits=inner_split_num, shuffle=True, random_state=random_state)

# split integrity: disjoint train/test rows, and each repeat is a partition of the cohort
assert len(cv_splits) == len(SEEDS) * outer_split_num
assert all(np.intersect1d(tr, te).size == 0 and tr.size + te.size == len(df) for tr, te in cv_splits)
for r in range(len(SEEDS)):
    test_rows = np.concatenate([te for (_, te), i in zip(cv_splits, fold_meta) if i["repeat"] == r])
    assert np.array_equal(np.sort(test_rows), np.arange(len(df))), f"repeat {r} is not a partition"
log.info("%d outer splits; train = %d, test = %d patients", len(cv_splits),
         len(cv_splits[0][0]), len(cv_splits[0][1]))

if TIMING:                                              # one outer fold per model
    cv_splits, fold_meta = cv_splits[:1], fold_meta[:1]

# %% [markdown]
# ## 6. Library defaults and hyperparameter grids
# Defaults are read from the installed packages, never typed by hand.
# Every grid must contain the default (Lecture 1 cell 30), except where config.GRID_DEFAULT_EXCLUDED
# names a logged exception (RF max_depth).

# %%
defaults = read_library_defaults()
grid_records = []
for name, grid in config.GRIDS.items():
    for param, values in grid.items():
        default = defaults[name][config.GRID_DEFAULT_KEYS[name][param]]
        in_grid = any((v is None and default is None) or (v is not None and default is not None
                      and np.isclose(float(v), float(default))) for v in values)
        excluded = config.GRID_DEFAULT_EXCLUDED.get((name, param))
        if excluded:                                   # documented exception (config.py)
            assert not in_grid, f"{name} {param}: listed as excluded but the default is in the grid"
            log.info("%s %s: default %s left out of the grid on purpose (%s)", name, param, default, excluded)
        else:
            assert in_grid, f"{name} {param}: default {default} is not in the grid {values}"
        grid_records.append({"model": name, "param": param.replace("model__", ""),
                          "grid": str(values), "default": default, "default_in_grid": in_grid})
    n_configs = int(np.prod([len(v) for v in grid.values()]))
    log.info("%s: %d settings tried in every outer fold; defaults %s", name, n_configs, defaults[name])
pd.DataFrame(grid_records).to_csv(OUT / "grids_and_defaults.csv", index=False)
# run record (settings and versions); not used in the thesis
(OUT / "run_info.json").write_text(json.dumps({
    "run": RUN, "versions": VERSIONS, "seeds": SEEDS, "outer_folds": outer_split_num,
    "inner_folds": inner_split_num, "random_state": random_state,
    "outer_stratification": "deceased x race_group", "inner_stratification": "deceased",
    "tuning_scoring": config.TUNING_SCORING, "grids": {k: str(v) for k, v in config.GRIDS.items()},
    "library_defaults": defaults, "lr_max_iter": config.LR_MAX_ITER, "tabnet": {"max_epochs": config.TABNET_MAX_EPOCHS,
                                             "patience": config.TABNET_PATIENCE,
                                             "early_stopping_set": config.TABNET_ES_SIZE},
}, indent=2, default=str))

# %% [markdown]
# ## 7. Preprocessing and models
# One preprocessor for non-tree models (LR, TabNet: median imputation + RobustScaler) and one for
# tree models (RF, XGBoost: median imputation only); categorical: most frequent + one-hot
# Fitted inside every fold because it sits inside the Pipeline.

# %%
# build_pipeline (models.py) holds the shared preprocessing + model definitions
pipelines = {name: build_pipeline(name, numerical_cols, categorical_cols, random_state) for name in config.MODELS}

# %% [markdown]
# ## 8. Nested cross-validation per model
# Nested CV as in Lecture 1, cell 32: GridSearchCV is the estimator inside cross_validate.
# Differences: the outer splits are our fixed list; train scores are kept (overfitting check);
# the validation score is `best_score_` (ROC-AUC only, the tuning metric).

# %%
score_records, prob_records, elapsed, timing_records = [], [], {}, []
for name in config.MODELS:
    start = time.time()
    pipeline = pipelines[name]

    # adapted from Lecture 1, cell 32
    grid_search = GridSearchCV(estimator=pipeline, param_grid=config.GRIDS[name], cv=inner_cv,
                               scoring=config.TUNING_SCORING, n_jobs=-1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv_results = cross_validate(estimator=grid_search, X=X, y=y_binary, cv=cv_splits,
                                    scoring=["roc_auc", "neg_brier_score"],
                                    return_train_score=True, return_estimator=True)
    elapsed[name] = time.time() - start
    # warnings from parallel workers do not always reach this process, so for LR the refitted
    # models are also checked directly: n_iter_ equal to max_iter means lbfgs stopped unconverged
    conv = [str(w.message)[:200] for w in caught if "converge" in str(w.message).lower()]
    if name == "LR":
        conv += [f"refit fold {i}: n_iter_ = max_iter" for i, g in enumerate(cv_results["estimator"])
                 if g.best_estimator_.named_steps["model"].n_iter_[0] >= g.best_estimator_.named_steps["model"].max_iter]
    log.info("%s done in %.1f min; convergence problems: %d", name, elapsed[name] / 60, len(conv))
    for msg in sorted(set(conv)):
        log.warning("%s: %s", name, msg)

    # per outer fold: scores, chosen setting, and test-fold probabilities (for calibration, RQ1b, RQ3)
    for i, ((train_idx, test_idx), grid) in enumerate(zip(cv_splits, cv_results["estimator"])):
        score_records.append({
            "model": name, **fold_meta[i], "n_train": len(train_idx), "n_test": len(test_idx),
            "train_auc": cv_results["train_roc_auc"][i],
            "val_auc": grid.best_score_,
            "test_auc": cv_results["test_roc_auc"][i],
            "train_brier": -cv_results["train_neg_brier_score"][i],      # scorer is the negated Brier
            "test_brier": -cv_results["test_neg_brier_score"][i],
            "best_params": json.dumps(grid.best_params_)})
        if name == "TabNet":
            score_records[-1]["tabnet_epochs"] = grid.best_estimator_.named_steps["model"].n_epochs_
        prob_records.append(pd.DataFrame({
            "model": name, **fold_meta[i],
            config.ID_COL: df[config.ID_COL].iloc[test_idx].values,
            "y_true": y_binary.iloc[test_idx].values,
            "y_prob": grid.predict_proba(X.iloc[test_idx])[:, 1],
            config.GROUP_COL: df[config.GROUP_COL].iloc[test_idx].values,
            "cancer_type": df["cancer_type"].iloc[test_idx].values}))

    # ---- save the fold models (RQ2 computes permutation importance on them)
    model_file = OUT / f"models_rq1_{name}.joblib"
    joblib.dump({"estimators": cv_results["estimator"], "fold_meta": fold_meta,
                 "feature_columns": list(X.columns)}, model_file, compress=3)
    size_mb = model_file.stat().st_size / 1e6

    if TIMING:
        # permutation importance on the test fold of this outer fold
        test_idx = cv_splits[0][1]
        t0 = time.time()
        permutation_importance(cv_results["estimator"][0], X.iloc[test_idx], y_binary.iloc[test_idx],
                               scoring="accuracy", n_repeats=config.PERM_REPEATS,
                               random_state=fold_meta[0]["seed"], n_jobs=-1)
        perm_s = time.time() - t0
        timing_records.append({"model": name, "cv_one_fold_min": elapsed[name] / 60,
                            "perm_one_fold_min": perm_s / 60, "saved_model_one_fold_mb": size_mb,
                            "convergence_warnings": len(conv),
                            "est_cv_50_folds_h": 50 * elapsed[name] / 3600,
                            "est_perm_50_folds_h": 50 * perm_s / 3600,
                            "est_models_50_folds_mb": 50 * size_mb})
        log.info("%s: permutation importance %.1f min; saved model %.1f MB", name, perm_s / 60, size_mb)

fold_scores = pd.DataFrame(score_records)
predictions = pd.concat(prob_records, ignore_index=True)
fold_scores.to_csv(OUT / "fold_scores_rq1.csv", index=False)
predictions.to_csv(OUT / "predictions_rq1.csv", index=False)

# %% [markdown]
# ## 9. Naive baseline
# Predicts the base rate of the training fold for everyone:
# ROC-AUC = 0.5 by construction; Brier = mean squared error of that constant.

# %%
naive_records = []
for (train_idx, test_idx), info in zip(cv_splits, fold_meta):
    p = y_binary.iloc[train_idx].mean()
    y_te = y_binary.iloc[test_idx]
    naive_records.append({"model": "Naive", **info, "n_train": len(train_idx), "n_test": len(test_idx),
                       "train_brier": brier_score_loss(y_binary.iloc[train_idx], np.full(len(train_idx), p)),
                       "test_brier": brier_score_loss(y_te, np.full(len(test_idx), p)),
                       "test_auc": roc_auc_score(y_te, np.full(len(test_idx), p))})
naive = pd.DataFrame(naive_records)
naive.to_csv(OUT / "fold_scores_rq1_naive.csv", index=False)

# %% [markdown]
# ## 10. Results: train / validation / test (mean ± SD over the outer folds)
# The SD is the spread across folds, not a confidence interval (Lecture 1 cell 33, Pitfall 2).

# %%
metrics = ["train_auc", "val_auc", "test_auc", "train_brier", "test_brier"]
summary = pd.concat([fold_scores, naive]).groupby("model", sort=False)[metrics].agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary["auc_gap_train_test"] = summary["train_auc_mean"] - summary["test_auc_mean"]
summary["auc_gap_val_test"] = summary["val_auc_mean"] - summary["test_auc_mean"]
summary.to_csv(OUT / "summary_rq1.csv")
log.info("Summary (mean over outer folds):\n%s", summary.round(4).to_string())

# %% [markdown]
# ## 11. Hyperparameter choices across folds
# Lecture 1 cells 33-34 (Pitfall 3): each outer fold chooses its own setting, so we summarise the
# choices per hyperparameter: counts per value, the modal value, and the share of folds at the
# lowest/highest grid value.

# %%
hp_records = []
for name in config.MODELS:
    picks = pd.DataFrame([json.loads(s) for s in fold_scores.loc[fold_scores["model"] == name, "best_params"]])
    for param, options in config.GRIDS[name].items():
        tally = picks[param].value_counts(dropna=False)
        finite = [v for v in options if v is not None]
        hp_records.append({
            "model": name, "hyperparameter": param.replace("model__", ""), "grid": str(options),
            "n_folds_per_value": json.dumps({str(k): int(v) for k, v in tally.items()}),
            "modal_value": tally.index[0], "n_folds_modal": int(tally.iloc[0]), "n_folds": len(picks),
            "pct_folds_at_grid_min": 100 * (picks[param] == min(finite)).mean() if finite else np.nan,
            "pct_folds_at_grid_max": 100 * (picks[param] == max(finite)).mean() if finite else np.nan})
pd.DataFrame(hp_records).to_csv(OUT / "hyperparameters_rq1.csv", index=False)

# %% [markdown]
# ## 12. Calibration curves (figure data)
# 10 equal-count (quantile) bins, per repeat over all test predictions of that repeat, then
# averaged over the repeats (Lecture 4 cells 21-22).

# %%
calib_records = []
for name in config.MODELS:
    p = predictions[predictions["model"] == name]
    for r, pr in p.groupby("repeat"):
        frac_pos, mean_pred = calibration_curve(pr["y_true"], pr["y_prob"], n_bins=10, strategy="quantile")
        calib_records += [{"model": name, "repeat": r, "bin": b, "mean_predicted": mp, "fraction_deceased": fp}
                     for b, (mp, fp) in enumerate(zip(mean_pred, frac_pos))]
cal = pd.DataFrame(calib_records)
cal.to_csv(OUT / "calibration_per_repeat_rq1.csv", index=False)

if TIMING:
    t = pd.DataFrame(timing_records)
    t.to_csv(OUT / "timing_rq1.csv", index=False)
    log.info("Timing (one outer fold per model):\n%s", t.round(2).to_string(index=False))
    log.info("Estimated total for 50 folds: CV %.1f h, permutation importance %.1f h, models %.0f MB",
             t["est_cv_50_folds_h"].sum(), t["est_perm_50_folds_h"].sum(), t["est_models_50_folds_mb"].sum())
else:
    # figure data for 07_figures_tables.py
    fold_scores[["model", "repeat", "fold", "test_auc", "test_brier"]].to_csv(
        dirs["figure_data"] / "R_rq1_fig01_fold_scores.csv", index=False)
    cal.groupby(["model", "bin"])[["mean_predicted", "fraction_deceased"]].mean().reset_index().to_csv(
        dirs["figure_data"] / "R_rq1_fig02_calibration.csv", index=False)

    # paired tests (06_statistics.py) need 50 scores for every model
    counts = fold_scores.groupby("model").size()
    assert (counts == len(config.OUTER_SEEDS) * outer_split_num).all(), f"unequal fold counts: {counts.to_dict()}"
    log.info("saved to %s | %d models x %d outer folds", OUT, len(counts), counts.iloc[0])
