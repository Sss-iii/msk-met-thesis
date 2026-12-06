# %% [markdown]
# # 03 RQ1b: pan-cancer vs cancer-specific training
#
# **RQ1b.** How does a model trained on all cancer types compare with a model trained on a single
# cancer type, for each of the five leading causes of cancer death (non-small cell lung, colorectal,
# breast, pancreatic and prostate cancer), as measured by ROC-AUC and Brier score?
#
# Only the training data change: the best RQ1 model (selection rule in 06_statistics.py), with the same
# pipeline and grid, is trained per outer fold on the training patients of type X only, and
# scored on the test patients of type X in the same fold. The pan-cancer prediction for those
# patients is the RQ1 run of the same model (no extra run). Features: 33 (cancer_type is constant).
#
# Run: python src/03_rq1b_cancer_types.py   (after 02_rq1_models.py and 06_statistics.py)

# %% [markdown]
# ## 1. Packages and settings

# %%
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import config
from folds import load_outer_folds
from models import build_pipeline
from utils import output_dirs, setup_logging

log = setup_logging("03_rq1b")
dirs_rq1 = output_dirs(config.OUT_RQ1)
dirs = output_dirs(config.OUT_RQ1B)
random_state = config.RANDOM_STATE

if (dirs["raw"] / "fold_scores_rq1b.csv").exists():
    raise SystemExit(f"RQ1b results already in {dirs['raw']}; archive them before rerunning.")

best = json.loads((dirs_rq1["tables"] / "best_model_rq1.json").read_text())["best_model"]
log.info("Best RQ1 model (selection rule in 06_statistics.py): %s", best)

# %% [markdown]
# ## 2. Data, features and folds

# %%
df = pd.read_csv(config.CLEAN_FILE)
y_binary = df[config.TARGET].astype(int)
numerical_cols = config.NUMERIC_FEATURES
categorical_cols = [c for c in config.CATEGORICAL_FEATURES if c != "cancer_type"]   # constant within a type
binary_cols = [c for c in df.columns if c.startswith("mets_")]
X = df[numerical_cols + categorical_cols + binary_cols]
assert X.shape[1] == config.N_FEATURES_EXPECTED - 1, "cancer-specific models use 33 features"

folds = load_outer_folds()
row_of = pd.Series(np.arange(len(df)), index=df[config.ID_COL])
cv_splits, fold_meta = [], []
for (repeat, fold), g in folds.groupby(["repeat", "fold"]):
    test_idx = np.sort(row_of.loc[g[config.ID_COL]].values)
    cv_splits.append((np.setdiff1d(np.arange(len(df)), test_idx), test_idx))
    fold_meta.append({"repeat": int(repeat), "seed": int(g["seed"].iloc[0]), "fold": int(fold)})

# pan-cancer predictions of the best model from the RQ1 run (same folds, same patients)
pan = pd.read_csv(dirs_rq1["raw"] / "predictions_rq1.csv")
pan = pan[pan["model"] == best].set_index(["repeat", "fold", config.ID_COL])["y_prob"]

# inner CV for the cancer-specific models: stratified on deceased, as in RQ1
inner_cv = StratifiedKFold(n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=random_state)

# %% [markdown]
# ## 3. Cancer-specific models: one per type and outer fold

# %%
records, prob_records = [], []
start = time.time()
for (train_idx, test_idx), meta in zip(cv_splits, fold_meta):
    for ctype in config.RQ1B_CANCER_TYPES:
        tr = train_idx[df["cancer_type"].iloc[train_idx].values == ctype]
        te = test_idx[df["cancer_type"].iloc[test_idx].values == ctype]
        grid_search = GridSearchCV(estimator=build_pipeline(best, numerical_cols, categorical_cols, random_state),
                                   param_grid=config.GRIDS[best], cv=inner_cv,
                                   scoring=config.TUNING_SCORING, n_jobs=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)   # unseen one-hot levels are expected
            grid_search.fit(X.iloc[tr], y_binary.iloc[tr])
        p_specific = grid_search.predict_proba(X.iloc[te])[:, 1]
        ids = df[config.ID_COL].iloc[te].values
        p_pan = pan.loc[[(meta["repeat"], meta["fold"], i) for i in ids]].values
        y_te = y_binary.iloc[te].values
        records.append({
            **meta, "cancer_type": ctype, "n_train": len(tr), "n_test": len(te),
            "pct_deceased_test": 100 * y_te.mean(),
            "auc_specific": roc_auc_score(y_te, p_specific), "auc_pan": roc_auc_score(y_te, p_pan),
            "brier_specific": brier_score_loss(y_te, p_specific), "brier_pan": brier_score_loss(y_te, p_pan),
            "val_auc_specific": grid_search.best_score_,
            # overfitting check: train vs validation ROC-AUC of the cancer-specific model
            "train_auc_specific": roc_auc_score(y_binary.iloc[tr], grid_search.predict_proba(X.iloc[tr])[:, 1]),
            "best_params": json.dumps(grid_search.best_params_)})
        prob_records.append(pd.DataFrame({**meta, "cancer_type": ctype, config.ID_COL: ids,
                                          "y_true": y_te, "y_prob_specific": p_specific, "y_prob_pan": p_pan}))
    log.info("repeat %d fold %d done (%.1f min elapsed)", meta["repeat"], meta["fold"], (time.time() - start) / 60)

scores = pd.DataFrame(records)
scores["gap_train_val_specific"] = scores["train_auc_specific"] - scores["val_auc_specific"]
scores.to_csv(dirs["raw"] / "fold_scores_rq1b.csv", index=False)
pd.concat(prob_records, ignore_index=True).to_csv(dirs["raw"] / "predictions_rq1b.csv", index=False)

# %% [markdown]
# ## 4. Summary per type (mean ± SD over the 50 folds); tests are in 06_statistics.py

# %%
summary = scores.groupby("cancer_type", sort=False).agg(
    n_test_mean=("n_test", "mean"), n_train_mean=("n_train", "mean"),
    auc_specific_mean=("auc_specific", "mean"), auc_specific_sd=("auc_specific", "std"),
    auc_pan_mean=("auc_pan", "mean"), auc_pan_sd=("auc_pan", "std"),
    brier_specific_mean=("brier_specific", "mean"), brier_specific_sd=("brier_specific", "std"),
    brier_pan_mean=("brier_pan", "mean"), brier_pan_sd=("brier_pan", "std"),
    train_auc_specific_mean=("train_auc_specific", "mean"), val_auc_specific_mean=("val_auc_specific", "mean"),
    gap_train_val_specific_mean=("gap_train_val_specific", "mean"),
    n_folds_gap_above_0_10=("gap_train_val_specific", lambda g: int((g > 0.10).sum())))
type_counts = df[df["cancer_type"].isin(config.RQ1B_CANCER_TYPES)].groupby("cancer_type")[config.TARGET]
summary["n_cohort"] = type_counts.size()
summary["pct_deceased_cohort"] = 100 * type_counts.mean()
summary.to_csv(dirs["raw"] / "summary_rq1b.csv")
log.info("RQ1b summary:\n%s", summary.round(4).to_string())
assert (scores.groupby("cancer_type").size() == len(cv_splits)).all(), "every type needs 50 folds"
