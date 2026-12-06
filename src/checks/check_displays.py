"""Check the display tables, the extra figure data and the LaTeX tables.

The display tables only format numbers that check_rq1/1b/2/3 already verify. This script reads
the numbers back from every formatted cell and compares them with the checked source tables
(to the shown precision), checks the significance stars (Holm: * < 0.05, ** < 0.01, *** < 0.001) and
the bold best values, recomputes the extra figure
data from the source tables or the cleaned data, and checks that every display CSV has a LaTeX
version with the same number of rows.
Run: python src/checks/check_displays.py   -> PASS/FAIL per check; exits 1 on any FAIL.
"""
import json
import re

import numpy as np
import pandas as pd

from common import check, close, finish
import config

NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def nums(text):
    return [float(x.replace(",", "")) for x in NUM.findall(str(text))]


def n_stars(cell):
    c = str(cell).strip("*") if str(cell).startswith("**") else str(cell)
    return len(c) - len(c.rstrip("*"))


def stars_ok(cell, p_holm):
    """Number of trailing stars matches the Holm-adjusted p-value (0 stars = not significant)."""
    want = 3 if p_holm < 0.001 else 2 if p_holm < 0.01 else 1 if p_holm < 0.05 else 0
    return n_stars(cell) == want


def match(cell, values, decimals):
    """True if the numbers in the cell equal the source values rounded to the shown decimals."""
    got = nums(cell)
    return len(got) >= len(values) and np.allclose(got[:len(values)], np.round(values, decimals), atol=10 ** -decimals / 2 + 1e-12)


# ---- RQ1b comparison display
t = pd.read_csv(config.OUT_RQ1B / "tables" / "R_rq1b_tab01_comparison.csv")
d = pd.read_csv(config.OUT_RQ1B / "tables" / "R_rq1b_tab01_comparison_display.csv")
ok = len(d) == 5 and len(t) == 10
for _, s in t.iterrows():
    name = "ROC-AUC" if s["metric"] == "auc" else "Brier score"
    r = d.iloc[list(config.RQ1B_CANCER_TYPES).index(s["cancer_type"])]
    pan, spec, p = r[f"{name} | Pan-cancer"], r[f"{name} | Cancer-specific"], r[f"{name} | p (Holm)"]
    ok &= match(pan, [s["mean_pan"]], 3) and match(spec, [s["mean_specific"]], 3) and match(p, [s["p_holm"]], 3)
    ok &= stars_ok(p, s["p_holm"]) and (n_stars(p) > 0) == bool(s["significant"])
    spec_better = s["mean_specific"] > s["mean_pan"] if s["metric"] == "auc" else s["mean_specific"] < s["mean_pan"]
    if round(s["mean_pan"], 3) == round(s["mean_specific"], 3):          # tie after rounding: both bold
        ok &= str(spec).startswith("**") and str(pan).startswith("**")
    else:
        ok &= str(spec).startswith("**") == spec_better and str(pan).startswith("**") != spec_better
check("RQ1b comparison display (5 rows, metrics side by side; values, stars = significant, bold = better approach or tie)", ok)
summ = pd.read_csv(config.OUT_RQ1B / "raw" / "summary_rq1b.csv", index_col="cancer_type")
o = pd.read_csv(config.OUT_RQ1B / "tables" / "A_rq1b_tab01_overfitting_display.csv")
ok = all(match(r["Gap"], [summ.loc[ct, "gap_train_val_specific_mean"]], 3)
         and nums(r["Folds with gap > 0.10"])[0] == summ.loc[ct, "n_folds_gap_above_0_10"]
         for (_, r), ct in zip(o.iterrows(), config.RQ1B_CANCER_TYPES))
check("RQ1b overfitting display", ok)

# ---- RQ2 importance display (34 features x 4 models) and baseline accuracy
imp = pd.read_csv(config.OUT_RQ2 / "tables" / "A_rq2_tab01_importance.csv").set_index(["model", "feature"])
di = pd.read_csv(config.OUT_RQ2 / "tables" / "A_rq2_tab01_importance_display.csv")
check("RQ2 importance display has 34 rows", len(di) == config.N_FEATURES_EXPECTED)
fig = pd.read_csv(config.OUT_RQ2 / "figure_data" / "R_rq2_fig02_rank_heatmap.csv", index_col="feature")
order = imp.reset_index().groupby("feature")["rank"].mean().sort_values().index
ok = True
for f, (_, r) in zip(order, di.iterrows()):
    for m in config.MODELS:
        s = imp.loc[(m, f)]
        v = nums(r[config.MODEL_NAMES[m]])
        ok &= np.allclose(v[:2], np.round([s["importance_mean"], s["importance_sd_folds"]], 4), atol=5e-5) and v[2] == s["rank"]
check("RQ2 importance display (mean, SD, rank for 4 x 34)", ok)
ranks = imp["rank"].unstack(0)[config.MODELS]
exp = ranks[(ranks <= 10).any(axis=1)]
check("RQ2 rank heatmap data = ranks of features in any top 10", set(exp.index) == set(fig.index)
      and np.array_equal(exp.loc[fig.index].values, fig[config.MODELS].values))

# ---- RQ3 displays
tests = pd.read_csv(config.OUT_RQ3 / "tables" / "R_rq3_tab02_gap_tests.csv", dtype={"threshold": str})
crit = {"ROC-AUC": ("auc", 1, 4), "Brier score": ("brier", 1, 4), "False negative rate": ("fnr", 100, 1),
        "False positive rate": ("fpr", 100, 1)}
ok = True
for thr, name in (("base_rate", "R_rq3_tab02_gap_tests_display.csv"), ("0.5", "A_rq3_tab02_gap_tests_threshold_05_display.csv")):
    dd = pd.read_csv(config.OUT_RQ3 / "tables" / name)
    ok &= len(dd) == 8
    for _, r in dd.iterrows():
        c, scale, dec = crit[r["Criterion"]]
        s = tests[(tests.threshold == thr) & (tests.comparison == r["Comparison"]) & (tests.criterion == c)].iloc[0]
        ok &= match(r["Gap [95% CI]"], [scale * s["mean_diff"], scale * s["ci_low"], scale * s["ci_high"]], dec)
        ok &= stars_ok(r["Gap [95% CI]"], s["p_holm"]) and (n_stars(r["Gap [95% CI]"]) > 0) == bool(s["significant"])
check("RQ3 gap-test displays (2 thresholds x 8 rows; values, stars = significant)", ok)
pw = pd.read_csv(config.OUT_RQ1 / "tables" / "A_rq1_tab02_pairwise_tests.csv")
pwd = pd.read_csv(config.OUT_RQ1 / "tables" / "A_rq1_tab02_pairwise_tests_display.csv")
check("RQ1 pairwise display (12 rows; stars = Holm-adjusted p)", len(pwd) == len(pw) == 12 and all(
    stars_ok(r["Mean difference [95% CI]"], s["p_holm"]) and match(r["Mean difference [95% CI]"], [s["mean_diff"]], 4)
    for (_, r), (_, s) in zip(pwd.iterrows(), pw.iterrows())))
gm = pd.read_csv(config.OUT_RQ3 / "tables" / "R_rq3_tab01_group_metrics.csv", dtype={"threshold": str})
ok = True
for thr, name in (("base_rate", "R_rq3_tab01_group_metrics_display.csv"),):
    dd = pd.read_csv(config.OUT_RQ3 / "tables" / name)
    for _, r in dd.iterrows():
        s = gm[(gm.threshold == thr) & (gm.group == r["Group"])].iloc[0]
        ok &= match(r["ROC-AUC"], [s["auc_mean"], s["auc_std"]], 3) and match(r["Brier"], [s["brier_mean"], s["brier_std"]], 3)
        ok &= match(r["FNR (%)"], [100 * s["fnr_mean"], 100 * s["fnr_std"]], 1) and match(r["FPR (%)"], [100 * s["fpr_mean"], 100 * s["fpr_std"]], 1)
check("RQ3 group-metric display (main threshold, 3 groups)", ok)

# ---- extra figure data
rq1 = pd.read_csv(config.OUT_RQ1 / "raw" / "summary_rq1.csv", index_col="model")

# ---- R_rq1_fig04: pairwise-difference figure data = the checked pairwise tests
pw = pd.read_csv(config.OUT_RQ1 / "tables" / "A_rq1_tab02_pairwise_tests.csv")
pf = pd.read_csv(config.OUT_RQ1 / "figure_data" / "R_rq1_fig04_pairwise_differences.csv")
cols = ["mean_diff", "ci_low", "ci_high", "p_holm"]
ok = len(pf) == len(pw) == 12 and (pf[["metric", "model_1", "model_2"]].values == pw[["metric", "model_1", "model_2"]].values).all()
ok = ok and np.allclose(pf[cols].values, pw[cols].values) and (pf["significant"] == (pw["p_holm"] < config.ALPHA)).all()
check("R_rq1_fig04 data = pairwise tests (12 rows; differences, CIs, filled = p_Holm < alpha)", ok)
df = pd.read_csv(config.CLEAN_FILE)
m3 = pd.read_csv(config.OUT_DATA / "figure_data" / "M_data_fig03_cancer_types.csv").set_index("cancer_type")
g = df.groupby("cancer_type")[config.TARGET]
close("M_data_fig03: n per type (cleaned data)", g.size().reindex(m3.index), m3["n"])
close("M_data_fig03: % deceased per type (cleaned data)", 100 * g.mean().reindex(m3.index), m3["pct_deceased"])

# ---- flowchart numbers: recomputed from the cleaned data, the outer folds and config
fc = pd.read_csv(config.OUT_METHODS / "figure_data" / "M_methods_fig01_flowchart.csv", index_col="quantity")["value"]
raw = pd.read_csv(config.RAW_FILE, sep="	", low_memory=False)
f1 = pd.read_csv(config.OUT_RQ1 / "raw" / "fold_scores_rq1.csv")
exp = {"n_raw": len(raw), "n_cohort": len(df), "n_excluded": len(raw) - len(df),
       "pct_deceased": round(100 * df[config.TARGET].mean(), 1), "n_features": config.N_FEATURES_EXPECTED,
       "n_metastatic": sum(c.startswith("mets_") for c in df.columns) + 2,
       "n_train_min": f1["n_train"].min(), "n_test_max": f1["n_test"].max(), "repeats": config.N_REPEATS,
       "outer_folds": config.N_OUTER_FOLDS, "inner_folds": config.N_INNER_FOLDS, "perm_repeats": config.PERM_REPEATS}
close("flowchart numbers (raw file, cleaned data, folds, config)", [exp[k] for k in exp], [fc[k] for k in exp])

# ---- TabNet diagram: library defaults (read again here) and the number of features
import inspect
from pytorch_tabnet.tab_model import TabNetClassifier
tn = pd.read_csv(config.OUT_METHODS / "figure_data" / "M_methods_fig02_tabnet.csv", index_col="quantity")["value"]
sig = inspect.signature(TabNetClassifier.__init__).parameters
check("TabNet diagram = installed library defaults and 34 features",
      all(str(sig[k].default) == str(tn[k]) for k in ("n_steps", "n_shared", "n_independent", "mask_type", "gamma"))
      and int(tn["n_features"]) == config.N_FEATURES_EXPECTED)

# ---- Methods appendix displays: features list and outer-fold composition
fd = pd.read_csv(config.OUT_DATA / "tables" / "A_data_tab01_features_display.csv")
fs = pd.read_csv(config.OUT_DATA / "tables" / "A_data_tab01_features.csv")
miss = df[fs["feature"]].isna().sum().values
check("features display: 34 rows, missing counts = cleaned data",
      len(fd) == config.N_FEATURES_EXPECTED and all(nums(a)[0] == b for a, b in zip(fd["Missing"], miss)))
comp = pd.read_csv(config.OUT_METHODS / "tables" / "A_methods_tab02_outer_fold_composition.csv")
cd = pd.read_csv(config.OUT_METHODS / "tables" / "A_methods_tab02_outer_fold_composition_display.csv").set_index("Quantity")
fo = pd.read_csv(config.OUTER_FOLDS_FILE).merge(df[[config.ID_COL, config.TARGET, config.GROUP_COL]], on=config.ID_COL)
grp = fo.groupby(["repeat", "fold"])
ok = (grp.size().min() == nums(cd.loc["Patients per test fold", "Minimum"])[0]
      and grp.size().max() == nums(cd.loc["Patients per test fold", "Maximum"])[0])
for g in config.RACE_GROUPS:
    k = fo[fo[config.GROUP_COL] == g].groupby(["repeat", "fold"]).size()
    ok &= k.min() == nums(cd.loc[f"{g} patients", "Minimum"])[0] and k.max() == nums(cd.loc[f"{g} patients", "Maximum"])[0]
check("fold-composition display = outer_folds.csv (min/max per group)", ok and len(comp) == 50)

# ---- run-time table: minutes as printed in the logs
rt = pd.read_csv(config.OUT_METHODS / "tables" / "A_methods_tab04_runtime_display.csv")
logs = {"RQ1 nested CV (02)": "run_02_rq1_main.log", "RQ2 permutation importance (04)": "run_04_rq2.log"}
ok = True
for _, r in rt.iterrows():
    if r["Step"] in logs:
        name = {v: k for k, v in config.MODEL_NAMES.items()}[r["Model"]]
        text = (config.LOGS / logs[r["Step"]]).read_text(encoding="utf8")
        ok &= f"{name} done in {float(str(r['Minutes']).replace(',', '')):.1f} min" in text
check("run-time table = minutes in the run logs", ok)

# ---- features by outcome: recomputed from the cleaned data
bo = pd.read_csv(config.OUT_DATA / "tables" / "A_data_tab06_by_outcome.csv")
bd = pd.read_csv(config.OUT_DATA / "tables" / "A_data_tab06_by_outcome_display.csv")
d1, d0 = df[df[config.TARGET] == 1], df[df[config.TARGET] == 0]
bad = [] if len(bo) == len(bd) == config.N_FEATURES_EXPECTED else ["row count"]
if str(len(d1)) not in bd.columns[2].replace(",", ""):
    bad.append("n deceased in header")
for (_, r), (_, s) in zip(bo.iterrows(), bd.iterrows()):
    x = r["feature"]
    if r["type"] == "numeric":
        exp = [d1[x].median(), d1[x].quantile(.25), d1[x].quantile(.75), d0[x].median(), d0[x].quantile(.25), d0[x].quantile(.75)]
        got = list(np.abs(nums(s.iloc[2]))[:3]) + list(np.abs(nums(s.iloc[3]))[:3])   # "a-b" range: '-' is not a sign
        good = np.allclose(got, exp, atol=0.0051)
    else:
        lev = 1 if r["type"] == "binary" else df[x].mode().iloc[0]
        exp = [100 * (g[x] == lev).sum() / g[x].notna().sum() for g in (d1, d0)]
        good = np.allclose([nums(s.iloc[2])[-1], nums(s.iloc[3])[-1]], exp, atol=0.051)
    if not good:
        bad.append(x)
check(f"features-by-outcome table = cleaned data (median/IQR or % per outcome){': ' + str(bad) if bad else ''}",
      not bad)

# ---- numbers quoted in the Results text (R_rq1_text_numbers, R_rq2_text_numbers), from the raw files
fs = pd.read_csv(config.OUT_RQ1 / "raw" / "fold_scores_rq1.csv")
fs = fs[fs["model"].isin(config.MODELS)]
tn1 = pd.read_csv(config.OUT_RQ1 / "tables" / "R_rq1_text_numbers.csv").set_index("model")
win = fs.loc[fs.groupby(["repeat", "fold"])["test_auc"].idxmax(), "model"].value_counts()
calr = pd.read_csv(config.OUT_RQ1 / "raw" / "calibration_per_repeat_rq1.csv")
ok = all(np.isclose(tn1.loc[m, "test_auc_min"], fs.loc[fs.model == m, "test_auc"].min())
         and np.isclose(tn1.loc[m, "test_auc_max"], fs.loc[fs.model == m, "test_auc"].max())
         and tn1.loc[m, "n_folds_highest_auc"] == win.get(m, 0) for m in config.MODELS) and win.sum() == 50
check("RQ1 text numbers (AUC range, folds with highest AUC) = fold_scores_rq1.csv", ok)
cm = calr.groupby(["model", "bin"])[["mean_predicted", "fraction_deceased"]].mean()
dev = (cm["mean_predicted"] - cm["fraction_deceased"]).abs().groupby(level="model").max()
close("RQ1 text numbers: largest calibration deviation per model (calibration_per_repeat_rq1.csv)",
      dev.reindex(config.MODELS).values, tn1.loc[config.MODELS, "calibration_max_abs_dev"].values)
c3 = pd.read_csv(config.OUT_RQ3 / "raw" / "calibration_per_repeat_rq3.csv")
c3m = c3.groupby(["group", "bin"])[["mean_predicted", "fraction_deceased"]].agg(["mean", "std"])
d3 = (c3m[("mean_predicted", "mean")] - c3m[("fraction_deceased", "mean")]).abs().groupby(level="group").max()
s3 = c3m[("fraction_deceased", "std")].groupby(level="group").max()
tn3 = pd.read_csv(config.OUT_RQ3 / "tables" / "R_rq3_text_numbers.csv").set_index("group")
close("RQ3 text numbers: calibration deviation and SD per group (calibration_per_repeat_rq3.csv)",
      list(d3.reindex(config.RQ3_GROUPS)) + list(s3.reindex(config.RQ3_GROUPS)),
      list(tn3["calibration_max_abs_dev"]) + list(tn3["observed_sd_max"]))
imp2 = pd.read_csv(config.OUT_RQ2 / "tables" / "A_rq2_tab01_importance.csv")
tn2 = pd.read_csv(config.OUT_RQ2 / "tables" / "R_rq2_text_numbers.csv").set_index("model")
check("RQ2 text numbers (max importance, features below 0.001) = importance table",
      all(np.isclose(tn2.loc[m, "max_importance"], imp2.loc[imp2.model == m, "importance_mean"].max())
          and tn2.loc[m, "n_features_below_0_001"] == (imp2.loc[imp2.model == m, "importance_mean"] < 0.001).sum()
          for m in config.MODELS))

# ---- Methods search-range table = config grids and all chosen values (number of folds) per hyperparameter
sr = pd.read_csv(config.OUT_METHODS / "tables" / "M_methods_tab01_search_ranges_display.csv")
hp = pd.read_csv(config.OUT_RQ1 / "raw" / "hyperparameters_rq1.csv")
ok = len(sr) == len(hp) == sum(len(g) for g in config.GRIDS.values())
for (_, s), (_, h) in zip(sr.iterrows(), hp.iterrows()):
    counts = json.loads(h["n_folds_per_value"])
    top = max(counts.values())
    ok &= np.allclose(nums(s["Search range"]), config.GRIDS[h["model"]]["model__" + h["hyperparameter"]])
    got = nums(s["Chosen values (folds of 50)"])
    shown = dict(zip(got[0::2], got[1::2]))
    ok &= sum(shown.values()) == 50 and all(np.isclose(shown.get(float(v), -1), c) for v, c in counts.items())
check("grid table = config grids and all chosen values (folds) per hyperparameter", ok)

# ---- LaTeX: one .tex per display CSV, same number of data rows
ok = True
for f in config.OUTPUTS.glob("0*/tables/*_display.csv"):
    tex = f.with_suffix(".tex")
    text = tex.read_text(encoding="utf8") if tex.exists() else ""
    if r"\endlastfoot" in text:                     # long table: header once + body rows after the page furniture
        text = "header \\\\\n" + text.split(r"\endlastfoot", 1)[1]
    rows = [ln for ln in text.splitlines() if ln.endswith(r"\\") and not ln.startswith(r"\multicolumn")]
    ok &= tex.exists() and len(rows) == len(pd.read_csv(f)) + 1      # group headings are not data rows
check("every display CSV has a LaTeX table with the same rows (group headings excluded)", ok)

finish()
