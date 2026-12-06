"""Check every reported RQ1b number on an independent code path.

Recomputes, on an own code path, from the saved predictions (RQ1 and RQ1b), the outer-fold file
and the cleaned data: the design (types, folds, test and training patients), the pan-cancer
probabilities, per-fold ROC-AUC and Brier, the overfitting gap, the summary, the corrected
t-tests with Holm (5 types per metric) and the figure data. One fold per cancer type is refitted
with the chosen setting to reproduce the saved cancer-specific probabilities.
Run: python src/checks/check_rq1b.py   -> PASS/FAIL per check; exits 1 on any FAIL.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import check, close, corrected_t, finish, holm_loop
import config
from models import build_pipeline

raw, tab, figd = config.OUT_RQ1B / "raw", config.OUT_RQ1B / "tables", config.OUT_RQ1B / "figure_data"
scores = pd.read_csv(raw / "fold_scores_rq1b.csv")
pred = pd.read_csv(raw / "predictions_rq1b.csv")
summ = pd.read_csv(raw / "summary_rq1b.csv", index_col="cancer_type")
tests = pd.read_csv(tab / "R_rq1b_tab01_comparison.csv")
df = pd.read_csv(config.CLEAN_FILE)
folds = pd.read_csv(config.OUTER_FOLDS_FILE)
best = json.loads((config.OUT_RQ1 / "tables" / "best_model_rq1.json").read_text())["best_model"]
keys = ["repeat", "fold", "cancer_type"]
n_folds = config.N_REPEATS * config.N_OUTER_FOLDS

# ---- design: 5 pre-specified types x 50 folds; test patients = type-X patients of the outer test fold
check("cancer types = config", sorted(scores["cancer_type"].unique()) == sorted(config.RQ1B_CANCER_TYPES))
check("50 folds per type", (scores.groupby("cancer_type").size() == n_folds).all())
ctype = df.set_index(config.ID_COL)["cancer_type"]
f = folds.assign(cancer_type=folds[config.ID_COL].map(ctype))
f = f[f["cancer_type"].isin(config.RQ1B_CANCER_TYPES)]
exp_sets = f.groupby(keys)[config.ID_COL].apply(frozenset)
got_sets = pred.groupby(keys)[config.ID_COL].apply(frozenset)
check("test patients = type-X patients of each outer test fold", exp_sets.sort_index().equals(got_sets.sort_index()))
n_type = df["cancer_type"].value_counts()
s = scores.set_index(keys).sort_index()
close("n_test per fold", exp_sets.map(len).sort_index(), s["n_test"])
close("n_train = type-X patients outside the test fold", n_type.reindex(s.index.get_level_values("cancer_type")).values
      - s["n_test"].values, s["n_train"])
y = df.set_index(config.ID_COL)[config.TARGET].astype(int)
check("y_true equals the cleaned outcome", (pred[config.ID_COL].map(y).values == pred["y_true"].values).all())

# ---- pan-cancer probabilities = the RQ1 predictions of the best model (no extra run)
p1 = pd.read_csv(config.OUT_RQ1 / "raw" / "predictions_rq1.csv")
p1 = p1[p1["model"] == best][["repeat", "fold", config.ID_COL, "y_prob"]]
m = pred.merge(p1, on=["repeat", "fold", config.ID_COL], how="left")
close(f"y_prob_pan = RQ1 predictions of {best}", m["y_prob"], m["y_prob_pan"], tol=0)

# ---- per-fold ROC-AUC and Brier, recomputed
rec = pred.groupby(keys).apply(lambda g: pd.Series({
    "auc_s": roc_auc_score(g["y_true"], g["y_prob_specific"]), "auc_p": roc_auc_score(g["y_true"], g["y_prob_pan"]),
    "br_s": np.mean((g["y_prob_specific"] - g["y_true"]) ** 2),
    "br_p": np.mean((g["y_prob_pan"] - g["y_true"]) ** 2),
    "pct": 100 * g["y_true"].mean()}), include_groups=False)
j = s.join(rec)
close("auc_specific per fold (250)", j["auc_s"], j["auc_specific"], tol=1e-7)
close("auc_pan per fold (250)", j["auc_p"], j["auc_pan"])
close("brier_specific per fold (250)", j["br_s"], j["brier_specific"], tol=1e-7)
close("brier_pan per fold (250)", j["br_p"], j["brier_pan"])
close("pct_deceased_test", j["pct"], j["pct_deceased_test"])

# ---- overfitting gap and chosen settings inside the frozen grid
close("gap = train_auc - val_auc", s["train_auc_specific"] - s["val_auc_specific"], s["gap_train_val_specific"])
grid = config.GRIDS[best]
inside = s["best_params"].map(lambda t: all(v in grid[k] for k, v in json.loads(t).items())
                              and set(json.loads(t)) == set(grid))
check(f"best_params within the {best} grid", inside.all())

# ---- summary per type (mean, SD ddof = 1, cohort counts)
g = scores.groupby("cancer_type")
for col in ["auc_specific", "auc_pan", "brier_specific", "brier_pan"]:
    close(f"summary {col} mean", g[col].mean().reindex(summ.index), summ[f"{col}_mean"])
    close(f"summary {col} sd", g[col].std(ddof=1).reindex(summ.index), summ[f"{col}_sd"])
for col in ["train_auc_specific", "val_auc_specific", "gap_train_val_specific", "n_test", "n_train"]:
    name = f"{col}_mean"
    close(f"summary {name}", g[col].mean().reindex(summ.index), summ[name])
close("summary folds with gap > 0.10", g["gap_train_val_specific"].apply(lambda x: (x > 0.10).sum()).reindex(summ.index),
      summ["n_folds_gap_above_0_10"])
close("summary n_cohort", n_type.reindex(summ.index), summ["n_cohort"])
close("summary pct_deceased_cohort", 100 * df.groupby("cancer_type")[config.TARGET].mean().reindex(summ.index),
      summ["pct_deceased_cohort"])

# ---- corrected t-tests, cancer-specific minus pan-cancer; Holm over 5 types per metric
rows = []
for met in ("auc", "brier"):
    for ct in config.RQ1B_CANCER_TYPES:
        q = scores[scores["cancer_type"] == ct].sort_values(["repeat", "fold"])
        d, lo, hi, t, p = corrected_t(q[f"{met}_specific"] - q[f"{met}_pan"], (q["n_test"] / q["n_train"]).mean())
        rows.append({"metric": met, "cancer_type": ct, "d": d, "lo": lo, "hi": hi, "t_re": t, "p_re": p})
re = pd.DataFrame(rows)
re["p_holm_re"] = np.concatenate([holm_loop(re.loc[re.metric == m, "p_re"]) for m in ("auc", "brier")])
jj = tests.merge(re, on=["metric", "cancer_type"])
check("10 tests (5 types x 2 metrics)", len(jj) == 10)
close("mean difference", jj["d"], jj["mean_diff"])
close("CI low/high", jj[["lo", "hi"]], jj[["ci_low", "ci_high"]])
close("t", jj["t_re"], jj["t"], tol=1e-8)
close("p", jj["p_re"], jj["p"], tol=1e-10)
close("p Holm", jj["p_holm_re"], jj["p_holm"], tol=1e-10)
check("significant = p_holm < 0.05", ((jj["p_holm_re"] < config.ALPHA) == jj["significant"]).all())
check("df = 49", (tests["df"] == n_folds - 1).all())
fd = pd.read_csv(figd / "R_rq1b_fig01_cancer_types.csv")
close("figure data = test table", fd[["mean_diff", "ci_low", "ci_high"]], tests[["mean_diff", "ci_low", "ci_high"]])

# ---- reproduction: refit repeat 0, fold 0 per type with the chosen setting
binary_cols = [c for c in df.columns if c.startswith("mets_")]
cat_cols = [c for c in config.CATEGORICAL_FEATURES if c != "cancer_type"]
X = df[config.NUMERIC_FEATURES + cat_cols + binary_cols]
check("33 features (cancer_type left out)", X.shape[1] == config.N_FEATURES_EXPECTED - 1)
test_ids = set(folds[(folds["repeat"] == 0) & (folds["fold"] == 0)][config.ID_COL])
max_diff = 0.0
for ct in config.RQ1B_CANCER_TYPES:
    is_type = df["cancer_type"] == ct
    tr, te = is_type & ~df[config.ID_COL].isin(test_ids), is_type & df[config.ID_COL].isin(test_ids)
    params = json.loads(s.loc[(0, 0, ct), "best_params"])
    pipe = build_pipeline(best, config.NUMERIC_FEATURES, cat_cols).set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pipe.fit(X[tr], y.values[tr])
    p_new = pd.Series(pipe.predict_proba(X[te])[:, 1], index=df.loc[te, config.ID_COL])
    saved = pred[(pred.repeat == 0) & (pred.fold == 0) & (pred.cancer_type == ct)].set_index(config.ID_COL)
    max_diff = max(max_diff, np.abs(p_new.reindex(saved.index).values - saved["y_prob_specific"].values).max())
    train_auc = roc_auc_score(y.values[tr], pipe.predict_proba(X[tr])[:, 1])
    max_diff = max(max_diff, abs(train_auc - s.loc[(0, 0, ct), "train_auc_specific"]))
check("refit of repeat 0 fold 0 reproduces probabilities and train AUC (5 types)", max_diff < 1e-6,
      f"max abs diff {max_diff:.2e}")

finish()
