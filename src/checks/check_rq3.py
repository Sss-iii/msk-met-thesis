"""Check every reported RQ3 number on an independent code path.

Recomputes, on an own code path, from the RQ1 test-fold predictions of the best model, the
outer-fold file and the cleaned data: the thresholds (training-fold base rate; 0.5), per fold
and group n, ROC-AUC, FNR, FPR and the confusion matrix (counted with numpy), the gaps,
the group table, the confusion-matrix figure data, the calibration per group (quantile bins),
and the corrected t-tests with Holm (4 criteria per comparison and threshold).
Run: python src/checks/check_rq3.py   -> PASS/FAIL per check; exits 1 on any FAIL.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import check, close, corrected_t, finish, holm_loop, quantile_bins
import config

raw, tab, figd = config.OUT_RQ3 / "raw", config.OUT_RQ3 / "tables", config.OUT_RQ3 / "figure_data"
gs = pd.read_csv(raw / "group_scores_rq3.csv")
gaps = pd.read_csv(raw / "gaps_rq3.csv")
tests = pd.read_csv(tab / "R_rq3_tab02_gap_tests.csv")
df = pd.read_csv(config.CLEAN_FILE)
folds = pd.read_csv(config.OUTER_FOLDS_FILE)
best = json.loads((config.OUT_RQ1 / "tables" / "best_model_rq1.json").read_text())["best_model"]
pred = pd.read_csv(config.OUT_RQ1 / "raw" / "predictions_rq1.csv")
pred = pred[pred["model"] == best]
n_folds = config.N_REPEATS * config.N_OUTER_FOLDS
groups = config.RQ3_GROUPS
CRITERIA = ("auc", "brier", "fnr", "fpr")

check(f"best model only: {best}", len(pred) == config.N_REPEATS * len(df))
race = df.set_index(config.ID_COL)[config.GROUP_COL]
check("race_group in predictions = cleaned data", (pred[config.ID_COL].map(race).values == pred[config.GROUP_COL].values).all())

# ---- thresholds: share deceased among the TRAINING patients of each outer fold
y = df.set_index(config.ID_COL)[config.TARGET].astype(int)
thr = {(r, f): y.drop(g[config.ID_COL]).mean() for (r, f), g in folds.groupby(["repeat", "fold"])}
b = gs[gs["threshold"] == "base_rate"]
close("base-rate threshold per fold", [thr[(r, f)] for r, f in zip(b["repeat"], b["fold"])], b["threshold_value"])
check("sensitivity threshold = 0.5", np.allclose(gs.loc[gs["threshold"] == "0.5", "threshold_value"], 0.5))

# ---- per fold x group x threshold: n, deceased, ROC-AUC, confusion matrix, FNR, FPR (numpy counts)
rows = []
for (r, f), p in pred.groupby(["repeat", "fold"]):
    for name, t in (("base_rate", thr[(r, f)]), ("0.5", 0.5)):
        for g in groups + [config.RACE_OTHER]:
            q = p[p[config.GROUP_COL] == g]
            yt, flag = q["y_true"].values, (q["y_prob"].values >= t)
            row = {"repeat": r, "fold": f, "threshold": name, "group": g, "n_re": len(q), "dead_re": yt.sum()}
            if g in groups:
                tp, fn = np.sum(flag & (yt == 1)), np.sum(~flag & (yt == 1))
                fp, tn = np.sum(flag & (yt == 0)), np.sum(~flag & (yt == 0))
                row.update(auc_re=roc_auc_score(yt, q["y_prob"]), brier_re=np.mean((q["y_prob"].values - yt) ** 2), tn_re=tn, fp_re=fp, fn_re=fn, tp_re=tp,
                           fnr_re=fn / (fn + tp), fpr_re=fp / (fp + tn))
            rows.append(row)
re = pd.DataFrame(rows)
j = gs.merge(re, on=["repeat", "fold", "threshold", "group"])
check("rows: 50 folds x 2 thresholds x 4 groups", len(j) == len(gs) == n_folds * 2 * 4)
close("n per group", j["n_re"], j["n"])
close("n deceased per group", j["dead_re"], j["n_deceased"])
jg = j[j["group"].isin(groups)]
close("ROC-AUC per fold and group", jg["auc_re"], jg["auc"])
close("Brier per fold and group", jg["brier_re"], jg["brier"])
close("confusion matrix counts", jg[["tn_re", "fp_re", "fn_re", "tp_re"]], jg[["cm_tn", "cm_fp", "cm_fn", "cm_tp"]])
close("FNR", jg["fnr_re"], jg["fnr"])
close("FPR", jg["fpr_re"], jg["fpr"])
check("Other/Unknown: n only, not compared", j.loc[j["group"] == config.RACE_OTHER, "auc"].isna().all())
nb = j[(j["threshold"] == "base_rate")].groupby("group")["n"].agg(["min", "mean", "max"])
print("      test-fold n per group (min / mean / max):", nb.round(1).to_dict("index"))

# ---- gaps per fold: Black - White, Asian - White
w = jg.set_index(["repeat", "fold", "threshold", "group"])
ok = True
for _, row in gaps.iterrows():
    g, key = row["comparison"].split(" - ")[0], (row["repeat"], row["fold"], row["threshold"])
    for c in ("auc", "brier", "fnr", "fpr"):
        exp = w.loc[(*key, g), f"{c}_re"] - w.loc[(*key, "White"), f"{c}_re"]
        ok &= np.isclose(exp, row[f"gap_{c}"], atol=1e-12)
check("gaps per fold (2 comparisons x 2 thresholds x 50)", ok and len(gaps) == 2 * 2 * n_folds)

# ---- group table (mean, SD ddof = 1) and confusion-matrix figure data (row-normalised, mean over folds)
gt = pd.read_csv(tab / "R_rq3_tab01_group_metrics.csv")
agg = jg.groupby(["threshold", "group"])[["n_re", "auc_re", "brier_re", "fnr_re", "fpr_re"]].agg(["mean", "std"])
agg.columns = [f"{a.replace('_re', '')}_{s}" for a, s in agg.columns]
m = gt.merge(agg.reset_index(), on=["threshold", "group"], suffixes=("", "_x"))
cols = [c for c in agg.columns]
close("group table mean/SD", m[[c + "_x" for c in cols]], m[cols])
cm = pd.read_csv(figd / "R_rq3_fig02_confusion_matrices.csv")
jg = jg.assign(tnr_x=jg["tn_re"] / (jg["tn_re"] + jg["fp_re"]), tpr_x=jg["tp_re"] / (jg["tp_re"] + jg["fn_re"]),
               fpr_x=jg["fpr_re"], fnr_x=jg["fnr_re"])
cmx = jg.groupby(["threshold", "group"])[["tnr_x", "fpr_x", "fnr_x", "tpr_x"]].mean().reset_index()
mm = cm.merge(cmx, on=["threshold", "group"])
close("confusion-matrix figure data", mm[["tnr_x", "fpr_x", "fnr_x", "tpr_x"]], mm[["tnr", "fpr", "fnr", "tpr"]])
check("normalised by the true label (rows sum to 1)", np.allclose(cm["tnr"] + cm["fpr"], 1) and np.allclose(cm["fnr"] + cm["tpr"], 1))

# ---- calibration per group: 10 quantile bins per repeat, mean (and SD) over the repeats
cal = pd.read_csv(raw / "calibration_per_repeat_rq3.csv")
out = []
for g in groups:
    for r, q in pred[pred[config.GROUP_COL] == g].groupby("repeat"):
        out += [{"group": g, "repeat": r, "bin": k, "mp": a, "fp": c}
                for k, (a, c) in enumerate(quantile_bins(q["y_true"], q["y_prob"]))]
cc = cal.merge(pd.DataFrame(out), on=["group", "repeat", "bin"])
check("10 bins per group x repeat", (cal.groupby(["group", "repeat"]).size() == 10).all() and len(cc) == len(cal))
close("calibration mean_predicted", cc["mp"], cc["mean_predicted"])
close("calibration fraction_deceased", cc["fp"], cc["fraction_deceased"])
fd = pd.read_csv(figd / "A_rq3_fig01_calibration_by_group.csv", header=[0, 1])
fd.columns = ["group", "bin", "mp_mean", "mp_sd", "fp_mean", "fp_sd"]
av = cal.groupby(["group", "bin"]).agg(a=("mean_predicted", "mean"), b=("mean_predicted", "std"),
                                       c=("fraction_deceased", "mean"), d=("fraction_deceased", "std")).reset_index()
fm = fd.merge(av, on=["group", "bin"])
close("calibration figure data (mean, SD over repeats)", fm[["a", "b", "c", "d"]], fm[["mp_mean", "mp_sd", "fp_mean", "fp_sd"]])

# ---- corrected t-tests on the gaps; ratio from the RQ1 outer folds; Holm over 4 criteria
s1 = pd.read_csv(config.OUT_RQ1 / "raw" / "fold_scores_rq1.csv")
ratio = (s1["n_test"] / s1["n_train"]).mean()
rows = []
for (t, comp), q in gaps.groupby(["threshold", "comparison"]):
    q = q.sort_values(["repeat", "fold"])
    res = [corrected_t(q[f"gap_{c}"], ratio) for c in CRITERIA]
    adj = holm_loop([x[4] for x in res])
    rows += [{"threshold": t, "comparison": comp, "criterion": c, "d": x[0], "lo": x[1], "hi": x[2], "t_re": x[3],
              "p_re": x[4], "ph": a} for c, x, a in zip(CRITERIA, res, adj)]
tj = tests.merge(pd.DataFrame(rows), on=["threshold", "comparison", "criterion"])
check("16 tests (4 criteria x 2 comparisons x 2 thresholds)", len(tj) == 16 == len(tests))
close("mean gap", tj["d"], tj["mean_diff"])
close("CI low/high", tj[["lo", "hi"]], tj[["ci_low", "ci_high"]])
close("t", tj["t_re"], tj["t"], tol=1e-8)
close("p", tj["p_re"], tj["p"], tol=1e-10)
close("p Holm", tj["ph"], tj["p_holm"], tol=1e-10)
check("significant = p_holm < 0.05", ((tj["ph"] < config.ALPHA) == tj["significant"]).all())
check("df = 49", (tests["df"] == n_folds - 1).all())

finish()
