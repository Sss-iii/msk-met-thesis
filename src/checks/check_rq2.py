"""Check every reported RQ2 number on an independent code path.

Recomputes, on an own code path, from the per-fold importance files, the RQ1 test-fold
predictions and the saved fold models: the design (4 models x 50 folds x 34 features, seeds),
the summary (mean, SD over folds, rank), the figure data and the baseline accuracy. One outer
fold per model is recomputed with permutation_importance (the settings of 04_rq2_importance.py) to
reproduce the saved importances.
Run: python src/checks/check_rq2.py   -> PASS/FAIL per check; exits 1 on any FAIL.
"""
import gc

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from common import check, close, finish
import config

raw, tab, figd = config.OUT_RQ2 / "raw", config.OUT_RQ2 / "tables", config.OUT_RQ2 / "figure_data"
imp = pd.read_csv(raw / "importance_per_fold_rq2.csv")
summ = pd.read_csv(tab / "A_rq2_tab01_importance.csv")
acc_tab = pd.read_csv(tab / "A_rq2_tab02_baseline_accuracy.csv", index_col="model")
df = pd.read_csv(config.CLEAN_FILE)
folds = pd.read_csv(config.OUTER_FOLDS_FILE)
binary_cols = [c for c in df.columns if c.startswith("mets_")]
features = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + binary_cols
n_folds = config.N_REPEATS * config.N_OUTER_FOLDS

# ---- design
check("all four models", sorted(imp["model"].unique()) == sorted(config.MODELS))
per = imp.groupby(["model", "repeat", "fold"])["feature"].apply(list)
check("50 folds per model", (per.groupby("model").size() == n_folds).all())
check("34 original input columns per fold, in pipeline order", per.map(lambda f: f == features).all()
      and len(features) == config.N_FEATURES_EXPECTED)
check("random_state = seed of the repeat", (imp["seed"] == imp["repeat"].map(dict(enumerate(config.OUTER_SEEDS)))).all())
parts = pd.concat([pd.read_csv(raw / "per_model" / f"importance_rq2_{m}.csv") for m in config.MODELS], ignore_index=True)
num = ["repeat", "seed", "fold", "importance_mean", "importance_sd_within_fold", "baseline_accuracy"]
check("per-fold file = the four per-model files (labels)", parts[["model", "feature"]].equals(imp[["model", "feature"]]))
close("per-fold file = the four per-model files (values; CSV round-off only)", parts[num], imp[num], tol=1e-15)

# ---- summary: mean and SD (ddof = 1) over the 50 folds, rank 1 = largest mean
g = imp.groupby(["model", "feature"])["importance_mean"]
re = pd.DataFrame({"m": g.mean(), "sd": g.std(ddof=1)}).reset_index()
re["r"] = re.groupby("model")["m"].rank(ascending=False, method="min")
j = summ.merge(re, on=["model", "feature"])
check("summary rows = 4 x 34", len(j) == 4 * len(features) == len(summ))
close("importance mean over folds", j["m"], j["importance_mean"])
close("importance SD over folds", j["sd"], j["importance_sd_folds"])
close("rank per model", j["r"], j["rank"])
fd = pd.read_csv(figd / "R_rq2_fig01_permutation.csv")
check("figure data = table", fd.equals(summ))

# ---- baseline accuracy: predicted class (probability > 0.5, as predict) from the RQ1 predictions
pred = pd.read_csv(config.OUT_RQ1 / "raw" / "predictions_rq1.csv")
pred["correct"] = ((pred["y_prob"] > 0.5).astype(int) == pred["y_true"])
acc = pred.groupby(["model", "repeat", "fold"])["correct"].mean()
b = imp.drop_duplicates(["model", "repeat", "fold"]).set_index(["model", "repeat", "fold"])["baseline_accuracy"]
close("baseline accuracy per fold (200)", acc.reindex(b.index), b, tol=1e-12)
close("baseline accuracy mean", acc.groupby("model").mean().reindex(acc_tab.index), acc_tab["mean"], tol=1e-12)
close("baseline accuracy SD", acc.groupby("model").std(ddof=1).reindex(acc_tab.index), acc_tab["std"], tol=1e-12)

# ---- reproduction: repeat 0, fold 0, permutation_importance with the settings of 04
X = df[features]
y = df[config.TARGET].astype(int)
test_ids = set(folds[(folds["repeat"] == 0) & (folds["fold"] == 0)][config.ID_COL])
te = df[config.ID_COL].isin(test_ids).values
for name in config.MODELS:
    saved = joblib.load(config.OUT_RQ1 / "raw" / f"models_rq1_{name}.joblib")
    i = [k for k, mt in enumerate(saved["fold_meta"]) if mt["repeat"] == 0 and mt["fold"] == 0][0]
    pipe = saved["estimators"][i].best_estimator_
    res = permutation_importance(pipe, X[te], y[te], scoring="accuracy", n_repeats=config.PERM_REPEATS,
                                 random_state=config.OUTER_SEEDS[0], n_jobs=-1)
    s = imp[(imp.model == name) & (imp.repeat == 0) & (imp.fold == 0)]
    close(f"{name}: repeat 0 fold 0 recomputed (n_repeats {config.PERM_REPEATS})",
          np.c_[res.importances_mean, res.importances_std], s[["importance_mean", "importance_sd_within_fold"]],
          tol=1e-12)
    del saved, pipe
    gc.collect()

finish()
