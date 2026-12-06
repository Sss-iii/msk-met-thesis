# %% [markdown]
# # 05 RQ3: errors of the best model by race group
#
# **RQ3.** To what extent do the errors of logistic regression, random forest, XGBoost and TabNet
# differ between White, Black and Asian patients when classifying survival status, as measured by
# ROC-AUC, Brier score, and false negative and false positive rates?
#
# This script analyses the best model in full; 08_rq3_all_models.py repeats the gap tests for all four.
#
# - Model: best RQ1 model (selection rule in 06_statistics.py); its outer-test predictions from the RQ1 run.
# - Threshold: the share deceased in the outer training fold (main); 0.5 (sensitivity analysis).
#   One threshold for all groups, computed from training data only.
# - Per fold and group: n, ROC-AUC, Brier, FNR, FPR; signed gaps Black - White and
#   Asian - White (tests in 06_statistics.py). ROC-AUC and Brier do not depend on the threshold.
#   Calibration per group: 10 quantile bins per repeat, averaged over repeats (shown; the
#   tested Brier gap includes calibration). Confusion matrices normalised by the true label.
# - Other/Unknown stays in training; only its n is reported.
#
# Run: python src/05_rq3_errors.py   (after 02_rq1_models.py and 06_statistics.py)

# %% [markdown]
# ## 1. Packages and settings

# %%
import json

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

import config
from folds import load_outer_folds
from utils import output_dirs, setup_logging

log = setup_logging("05_rq3")
dirs_rq1 = output_dirs(config.OUT_RQ1)
dirs = output_dirs(config.OUT_RQ3)
GROUPS = config.RQ3_GROUPS                     # ["White", "Black", "Asian"]; White = reference

best = json.loads((dirs_rq1["tables"] / "best_model_rq1.json").read_text())["best_model"]
log.info("Best RQ1 model (selection rule in 06_statistics.py): %s", best)

# %% [markdown]
# ## 2. Predictions and training-fold thresholds

# %%
df = pd.read_csv(config.CLEAN_FILE)
pred = pd.read_csv(dirs_rq1["raw"] / "predictions_rq1.csv")
pred = pred[pred["model"] == best].copy()

# main threshold per outer fold = share deceased among that fold's TRAINING patients
folds = load_outer_folds().merge(df[[config.ID_COL, config.TARGET]], on=config.ID_COL)
n_all, dead_all = folds.groupby("repeat")[config.TARGET].agg(["size", "sum"]).values.T
per_fold = folds.groupby(["repeat", "fold"])[config.TARGET].agg(["size", "sum"]).reset_index()
per_fold["threshold_base_rate"] = [
    (dead_all[r] - s) / (n_all[r] - n) for r, n, s in zip(per_fold["repeat"], per_fold["size"], per_fold["sum"])]
pred = pred.merge(per_fold[["repeat", "fold", "threshold_base_rate"]], on=["repeat", "fold"])
log.info("Training-fold base-rate thresholds: %.4f - %.4f",
         per_fold["threshold_base_rate"].min(), per_fold["threshold_base_rate"].max())

# %% [markdown]
# ## 3. Per fold and group: n, ROC-AUC, FNR, FPR (both thresholds)

# %%
def error_rates(y, flagged):
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {"fnr": fn / (fn + tp), "fpr": fp / (fp + tn),
            "cm_tn": tn, "cm_fp": fp, "cm_fn": fn, "cm_tp": tp}


records = []
for (repeat, fold), p in pred.groupby(["repeat", "fold"]):
    for threshold_name in ("base_rate", "0.5"):
        thr = p["threshold_base_rate"].iloc[0] if threshold_name == "base_rate" else 0.5
        for g in GROUPS + [config.RACE_OTHER]:
            q = p[p[config.GROUP_COL] == g]
            rec = {"repeat": repeat, "fold": fold, "threshold": threshold_name, "threshold_value": thr,
                   "group": g, "n": len(q), "n_deceased": int(q["y_true"].sum())}
            if g in GROUPS:
                rec["auc"] = roc_auc_score(q["y_true"], q["y_prob"])
                rec["brier"] = brier_score_loss(q["y_true"], q["y_prob"])
                rec.update(error_rates(q["y_true"], (q["y_prob"] >= thr).astype(int)))
            records.append(rec)
group_scores = pd.DataFrame(records)
group_scores.to_csv(dirs["raw"] / "group_scores_rq3.csv", index=False)

# %% [markdown]
# ## 4. Signed gaps per fold (Black - White, Asian - White); tests in 06_statistics.py

# %%
gap_records = []
for (repeat, fold, thr), s in group_scores[group_scores["group"].isin(GROUPS)].groupby(["repeat", "fold", "threshold"]):
    s = s.set_index("group")
    for g in GROUPS[1:]:
        gap_records.append({"repeat": repeat, "fold": fold, "threshold": thr, "comparison": f"{g} - White",
                            **{f"gap_{c}": s.loc[g, c] - s.loc["White", c] for c in ("auc", "brier", "fnr", "fpr")}})
gaps = pd.DataFrame(gap_records)
gaps.to_csv(dirs["raw"] / "gaps_rq3.csv", index=False)

summary = (group_scores[group_scores["group"].isin(GROUPS)]
           .groupby(["threshold", "group"], sort=False)[["n", "auc", "brier", "fnr", "fpr"]].agg(["mean", "std"]))
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.to_csv(dirs["tables"] / "R_rq3_tab01_group_metrics.csv")
log.info("RQ3 per group (mean over folds):\n%s", summary.round(4).to_string())
other_n = group_scores[(group_scores["group"] == config.RACE_OTHER) & (group_scores["threshold"] == "base_rate")]["n"]
log.info("Other/Unknown per test fold: n %d-%d (not compared)", other_n.min(), other_n.max())

# %% [markdown]
# ## 5. Confusion matrices per group, normalised by the true label (mean over folds)

# %%
cm = group_scores[group_scores["group"].isin(GROUPS)].copy()
cm["tnr"] = cm["cm_tn"] / (cm["cm_tn"] + cm["cm_fp"])
cm["tpr"] = cm["cm_tp"] / (cm["cm_tp"] + cm["cm_fn"])
cm_mean = cm.groupby(["threshold", "group"], sort=False)[["tnr", "fpr", "fnr", "tpr"]].mean().reset_index()
cm_mean.to_csv(dirs["figure_data"] / "R_rq3_fig02_confusion_matrices.csv", index=False)

# %% [markdown]
# ## 6. Calibration per group (figure data): 10 quantile bins per repeat, averaged over repeats

# %%
cal_records = []
for g in GROUPS:
    for r, q in pred[pred[config.GROUP_COL] == g].groupby("repeat"):
        frac_pos, mean_pred = calibration_curve(q["y_true"], q["y_prob"], n_bins=10, strategy="quantile")
        cal_records += [{"group": g, "repeat": r, "bin": b, "mean_predicted": mp, "fraction_deceased": fp}
                        for b, (mp, fp) in enumerate(zip(mean_pred, frac_pos))]
cal = pd.DataFrame(cal_records)
cal.to_csv(dirs["raw"] / "calibration_per_repeat_rq3.csv", index=False)
cal.groupby(["group", "bin"])[["mean_predicted", "fraction_deceased"]].agg(["mean", "std"]).reset_index().to_csv(
    dirs["figure_data"] / "A_rq3_fig01_calibration_by_group.csv", index=False)
assert gaps.groupby(["threshold", "comparison"]).size().eq(len(config.OUTER_SEEDS) * config.N_OUTER_FOLDS).all()
