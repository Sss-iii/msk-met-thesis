"""RF depth check before the main run (training data only).

RF only, repeat 0, its 5 outer TRAINING parts; the inner grid search keeps the inner train
scores, so the train - validation ROC-AUC gap per max_depth uses training data only.
Outer test folds are never scored. Rule (fixed before the run): keep every max_depth with a
mean gap <= 0.10; if fewer than two qualify, repeat with the next smaller depths (3, 2, 1).

Run: python src/pilot/rf_depth_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from folds import load_outer_folds  # noqa: E402
from models import build_pipeline  # noqa: E402

MAX_GAP = 0.10
OUT = config.OUTPUTS / "archive" / "pilot_rf_check"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(config.CLEAN_FILE)
y_binary = df[config.TARGET].astype(int)
binary_cols = [c for c in df.columns if c.startswith("mets_")]
X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + binary_cols]

folds = load_outer_folds()
folds = folds[folds["repeat"] == 0]
inner_cv = StratifiedKFold(n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

def run_check(depths):
    rows = []
    grid = {**config.GRIDS["RF"], "model__max_depth": depths}
    for fold, g in folds.groupby("fold"):
        train_mask = ~df[config.ID_COL].isin(g[config.ID_COL])        # outer training part only
        grid_search = GridSearchCV(build_pipeline("RF", config.NUMERIC_FEATURES, config.CATEGORICAL_FEATURES),
                                   param_grid=grid, cv=inner_cv, scoring=config.TUNING_SCORING,
                                   return_train_score=True, n_jobs=-1)
        grid_search.fit(X[train_mask], y_binary[train_mask])
        res = pd.DataFrame(grid_search.cv_results_)
        rows.append(pd.DataFrame({"fold": fold, "max_depth": res["param_model__max_depth"].astype(int),
                                  "n_estimators": res["param_model__n_estimators"].astype(int),
                                  "train_auc": res["mean_train_score"], "val_auc": res["mean_test_score"],
                                  "chosen": res["rank_test_score"] == 1}))
        print(f"depths {depths}: outer training part {fold} done", flush=True)
    return pd.concat(rows, ignore_index=True)


detail = run_check(config.GRIDS["RF"]["model__max_depth"])
smaller = [3, 2, 1]
while True:
    detail["gap"] = detail["train_auc"] - detail["val_auc"]
    gaps = detail.groupby("max_depth")["gap"].mean()
    keep = sorted(int(d) for d in gaps.index if gaps[d] <= MAX_GAP)
    if len(keep) >= 2 or not smaller:
        break
    extra = run_check([smaller.pop(0)])                                # next smaller depth, same check
    detail = pd.concat([detail, extra], ignore_index=True)

detail.to_csv(OUT / "rf_depth_check_detail.csv", index=False)
per_depth = detail.groupby("max_depth")[["train_auc", "val_auc", "gap"]].mean()
per_depth["kept"] = per_depth.index.isin(keep)
per_depth.to_csv(OUT / "rf_depth_check_summary.csv")
print(per_depth.round(4).to_string())
print("max_depth grid after the rule:", keep)
