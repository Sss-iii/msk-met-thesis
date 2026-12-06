# %% [markdown]
# # 08 RQ3 for all four models
#
# 05_rq3_errors.py analyses the best model (XGBoost) in full. Here the gap analysis is
# done for all four models (LR, RF, XGBoost, TabNet) with the saved outer-test predictions of the RQ1 run, so no model is
# retrained. Same thresholds (training-fold base rate; 0.5 as sensitivity analysis), same criteria
# (ROC-AUC, Brier, FNR, FPR), same gaps (Black - White, Asian - White), same Holm family (four criteria
# per comparison), now per model. The corrected resampled t-test is computed from pingouin's paired
# t-test with the Nadeau-Bengio variance correction (as verified in check_statistics_pingouin.py).
# XGBoost is recomputed as a consistency check against R_rq3_tab02_gap_tests.csv.
#
# Run: python src/08_rq3_all_models.py   (after 02_rq1_models.py, 05_rq3_errors.py, 06_statistics.py)

# %%
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import t as t_dist
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

import config
from folds import load_outer_folds
from utils import output_dirs, setup_logging

log = setup_logging("08_rq3_all_models")
dirs_rq1 = output_dirs(config.OUT_RQ1)
dirs = output_dirs(config.OUT_RQ3)
GROUPS = config.RQ3_GROUPS                                   # White = reference
CRITERIA = ("auc", "brier", "fnr", "fpr")

df = pd.read_csv(config.CLEAN_FILE)
pred = pd.read_csv(dirs_rq1["raw"] / "predictions_rq1.csv")
scores = pd.read_csv(dirs_rq1["raw"] / "fold_scores_rq1.csv")
ratio = (scores["n_test"] / scores["n_train"]).mean()        # about 0.25, as in 06_statistics.py

# training-fold base rate per outer fold (same computation as 05_rq3_errors.py)
folds = load_outer_folds().merge(df[[config.ID_COL, config.TARGET]], on=config.ID_COL)
n_all, dead_all = folds.groupby("repeat")[config.TARGET].agg(["size", "sum"]).values.T
per_fold = folds.groupby(["repeat", "fold"])[config.TARGET].agg(["size", "sum"]).reset_index()
per_fold["threshold_base_rate"] = [
    (dead_all[r] - s) / (n_all[r] - n) for r, n, s in zip(per_fold["repeat"], per_fold["size"], per_fold["sum"])]
pred = pred.merge(per_fold[["repeat", "fold", "threshold_base_rate"]], on=["repeat", "fold"])


def rates(y, flagged):
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return fn / (fn + tp), fp / (fp + tn)


# %% per model, fold, threshold and group
rec = []
for (model, repeat, fold), p in pred.groupby(["model", "repeat", "fold"]):
    for thr_name in ("base_rate", "0.5"):
        thr = p["threshold_base_rate"].iloc[0] if thr_name == "base_rate" else 0.5
        for g in GROUPS:
            q = p[p[config.GROUP_COL] == g]
            fnr, fpr = rates(q["y_true"], (q["y_prob"] >= thr).astype(int))
            rec.append({"model": model, "repeat": repeat, "fold": fold, "threshold": thr_name, "group": g,
                        "auc": roc_auc_score(q["y_true"], q["y_prob"]),
                        "brier": brier_score_loss(q["y_true"], q["y_prob"]), "fnr": fnr, "fpr": fpr})
gs = pd.DataFrame(rec)
gs.to_csv(dirs["raw"] / "group_scores_all_models_rq3.csv", index=False)


# %% corrected resampled t-test on the per-fold gaps (pingouin t, Nadeau-Bengio correction), Holm per family
def corrected_test(d):
    m = len(d)
    r = pg.ttest(d, 0)
    factor = np.sqrt((1 / m) / (1 / m + ratio))
    t_corr = float(r["T"].iloc[0]) * factor
    dof = float(r["dof"].iloc[0])
    half = t_dist.ppf(1 - config.ALPHA / 2, dof) * abs(d.mean() / float(r["T"].iloc[0])) / factor
    return {"mean_diff": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half,
            "t": t_corr, "df": dof, "p": 2 * t_dist.sf(abs(t_corr), dof)}


tests = []
for (model, thr), s in gs.groupby(["model", "threshold"]):
    w = s.pivot_table(index=["repeat", "fold"], columns="group", values=list(CRITERIA))
    for g in GROUPS[1:]:
        for c in CRITERIA:
            tests.append({"model": model, "threshold": thr, "comparison": f"{g} - White", "criterion": c,
                          **corrected_test((w[(c, g)] - w[(c, "White")]).to_numpy())})
tests = pd.DataFrame(tests)
tests["p_holm"] = np.nan
for key, g in tests.groupby(["model", "threshold", "comparison"]):
    _, padj = pg.multicomp(g["p"].to_numpy(), alpha=config.ALPHA, method="holm")
    tests.loc[g.index, "p_holm"] = padj
tests["significant"] = tests["p_holm"] < config.ALPHA
tests.to_csv(dirs["tables"] / "A_rq3_tab03_gap_tests_all_models.csv", index=False)

# consistency: XGBoost must reproduce the RQ3 tests of 06_statistics.py
ref = pd.read_csv(dirs["tables"] / "R_rq3_tab02_gap_tests.csv", dtype={"threshold": str})
x = tests[tests["model"] == "XGBoost"].merge(ref, on=["threshold", "comparison", "criterion"], suffixes=("", "_ref"))
dev = max(np.max(np.abs(x[c] - x[f"{c}_ref"])) for c in ("mean_diff", "ci_low", "ci_high", "t", "p", "p_holm"))
assert len(x) == 16 and dev < 1e-9, f"XGBoost does not reproduce RQ3 (max diff {dev})"
log.info("XGBoost reproduces the RQ3 tests (max abs diff %.1e)", dev)
log.info("Significant gaps (Holm) per model, base-rate threshold:\n%s",
         tests[(tests["threshold"] == "base_rate")].pivot_table(index=["model", "comparison"], columns="criterion",
                                                                values="p_holm").round(3).to_string())
summ = gs.groupby(["model", "threshold", "group"])[list(CRITERIA)].mean().reset_index()
log.info("done")
