# %% [markdown]
# # 04 RQ2: permutation importance of the four models
#
# **RQ2.** Which features do logistic regression, random forest, XGBoost and TabNet rely on most
# for classifying survival status, as measured by permutation importance?
#
# - Model-agnostic, so the four models can be compared (Lecture 1 cell 39).
# - Computed per outer fold on its own held-out test fold with the fold's refitted pipeline
#   (Lecture 1 cells 39-41; Lecture 3 cell 19), then mean ± SD over the 50 folds.
# - Unit: the 34 original input columns of the pipeline (no one-hot aggregation needed).
# - scoring = accuracy (the default score of a classifier), n_repeats = 100,
#   random_state = the seed of the fold's repeat.
# - Importance = drop in test accuracy when one column is shuffled: predictive relevance,
#   not a causal effect; correlated features share their importance.
#
# Run: python src/04_rq2_importance.py   (after 02_rq1_models.py). Results are saved per model,
# so an interrupted run continues with the models that are not done yet.

# %% [markdown]
# ## 1. Packages and settings

# %%
import gc
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config
from folds import load_outer_folds
from utils import output_dirs, setup_logging

log = setup_logging("04_rq2")
dirs_rq1 = output_dirs(config.OUT_RQ1)
dirs = output_dirs(config.OUT_RQ2)
PART = dirs["raw"] / "per_model"
PART.mkdir(exist_ok=True)

# %% [markdown]
# ## 2. Data and outer folds (identical to the RQ1 run)

# %%
df = pd.read_csv(config.CLEAN_FILE)
y_binary = df[config.TARGET].astype(int)
binary_cols = [c for c in df.columns if c.startswith("mets_")]
X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + binary_cols]
assert X.shape[1] == config.N_FEATURES_EXPECTED

folds = load_outer_folds()
row_of = pd.Series(np.arange(len(df)), index=df[config.ID_COL])
test_rows = {(int(r), int(f)): np.sort(row_of.loc[g[config.ID_COL]].values)
             for (r, f), g in folds.groupby(["repeat", "fold"])}

# %% [markdown]
# ## 3. Permutation importance per model and outer fold

# %%
for name in config.MODELS:
    out_file = PART / f"importance_rq2_{name}.csv"
    if out_file.exists():
        log.info("%s already done (%s)", name, out_file.name)
        continue
    start = time.time()
    saved = joblib.load(dirs_rq1["raw"] / f"models_rq1_{name}.joblib")
    assert saved["feature_columns"] == list(X.columns), "column order differs from the RQ1 run"
    assert len(saved["estimators"]) == len(test_rows)

    records = []
    for grid, meta in zip(saved["estimators"], saved["fold_meta"]):
        test_idx = test_rows[(meta["repeat"], meta["fold"])]
        X_test, y_test = X.iloc[test_idx], y_binary.iloc[test_idx]
        pipe = grid.best_estimator_
        # adapted from Lecture 3, cell 20 (scoring = accuracy; seed = the seed of the fold's repeat)
        result = permutation_importance(pipe, X_test, y_test, scoring="accuracy",
                                        n_repeats=config.PERM_REPEATS, random_state=meta["seed"], n_jobs=-1)
        base_acc = (pipe.predict(X_test) == y_test.values).mean()
        records.append(pd.DataFrame({"model": name, **meta, "feature": X.columns,
                                     "importance_mean": result.importances_mean,
                                     "importance_sd_within_fold": result.importances_std,
                                     "baseline_accuracy": base_acc}))
    pd.concat(records, ignore_index=True).to_csv(out_file, index=False)
    log.info("%s done in %.1f min", name, (time.time() - start) / 60)
    del saved, records
    gc.collect()

# %% [markdown]
# ## 4. Mean ± SD over the 50 folds and rank per model

# %%
imp = pd.concat([pd.read_csv(PART / f"importance_rq2_{m}.csv") for m in config.MODELS], ignore_index=True)
counts = imp.groupby("model")[["repeat", "fold"]].apply(lambda d: len(d.drop_duplicates()))
assert (counts == len(test_rows)).all(), f"folds per model: {counts.to_dict()}"
imp.to_csv(dirs["raw"] / "importance_per_fold_rq2.csv", index=False)

summary = (imp.groupby(["model", "feature"])["importance_mean"].agg(["mean", "std"]).reset_index()
           .rename(columns={"mean": "importance_mean", "std": "importance_sd_folds"}))
summary["rank"] = summary.groupby("model")["importance_mean"].rank(ascending=False, method="min").astype(int)
summary["model"] = pd.Categorical(summary["model"], config.MODELS, ordered=True)
summary = summary.sort_values(["model", "rank"])
summary.to_csv(dirs["tables"] / "A_rq2_tab01_importance.csv", index=False)
summary.to_csv(dirs["figure_data"] / "R_rq2_fig01_permutation.csv", index=False)

acc = imp.drop_duplicates(["model", "repeat", "fold"]).groupby("model")["baseline_accuracy"].agg(["mean", "std"])
acc.to_csv(dirs["tables"] / "A_rq2_tab02_baseline_accuracy.csv")
log.info("Baseline test accuracy (threshold 0.5):\n%s", acc.round(4).to_string())
log.info("Top 10 per model:\n%s", summary[summary["rank"] <= 10].round(4).to_string(index=False))
