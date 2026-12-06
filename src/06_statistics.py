# %% [markdown]
# # 06 Statistics: paired model comparisons on the outer folds
#
# Trains nothing; reads the 50 paired outer-fold scores written by the model scripts.
# - Test: corrected repeated k-fold t-test (Nadeau & Bengio), df = 49, on per-fold differences
#   (Lecture 2 cells 13-14).
# - Effect size: mean difference with 95 % CI from the same corrected variance; t and p reported
#   (Lecture 2 cell 15). CIs are not adjusted for multiplicity.
# - Multiplicity: Holm within each pre-specified family (config.HOLM_FAMILIES).
# - Best model for RQ1b and RQ3: rule in section 6, on outer-fold scores.
#
# Sections for RQ1b and RQ3 read the files of 03_rq1b_cancer_types.py and 05_rq3_errors.py.
# Run: python src/06_statistics.py [--fold-scores PATH]   (PATH only for testing the code)

# %% [markdown]
# ## 1. Packages and settings

# %%
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

import config
from utils import output_dirs, setup_logging

parser = argparse.ArgumentParser()
parser.add_argument("--fold-scores", default=None, help="alternative RQ1 fold-score file (code test only)")
args, _ = parser.parse_known_args()

log = setup_logging("06_statistics")
ALPHA = config.ALPHA
dirs_rq1 = output_dirs(config.OUT_RQ1)

# %% [markdown]
# ## 2. Test functions
# Corrected variance: s_d^2 (1/m + n_test/n_train), m = number of paired folds (Lecture 2 cell 13).

# %%
def corrected_ttest(differences, n_train, n_test, alpha=ALPHA):
    """Nadeau & Bengio corrected paired t-test, with the mean difference and its CI."""
    # adapted from Lecture 2, cell 14 (function corrected_ttest), extended with the CI
    differences = np.asarray(differences, dtype=float)
    m = len(differences)
    df = m - 1
    mean_diff = np.mean(differences)
    var_diff = np.var(differences, ddof=1)
    corrected_var = var_diff * (1.0 / m + (n_test / n_train))
    corrected_std = np.sqrt(corrected_var)
    t_stat = mean_diff / corrected_std
    p_val = 2 * t_dist.sf(np.abs(t_stat), df)
    half_width = t_dist.ppf(1 - alpha / 2, df) * corrected_std
    return {"mean_diff": mean_diff, "ci_low": mean_diff - half_width, "ci_high": mean_diff + half_width,
            "t": t_stat, "df": df, "p": p_val}


def holm(p_values):
    """Holm step-down adjusted p-values (family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adjusted_sorted = np.maximum.accumulate((k - np.arange(k)) * p[order])
    adjusted = np.empty(k)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


# self-checks against the formulas (no results involved)
_d = np.array([0.01, 0.03, -0.005, 0.02, 0.015])
_r = corrected_ttest(_d, n_train=80, n_test=20)
assert np.isclose(_r["t"], _d.mean() / np.sqrt(_d.var(ddof=1) * (1 / 5 + 20 / 80)))
assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
assert np.allclose(holm([0.02, 0.5]), [0.04, 0.5])

# %% [markdown]
# ## 3. RQ1: fold scores and pairing check

# %%
fs_path = Path(args.fold_scores) if args.fold_scores else dirs_rq1["raw"] / "fold_scores_rq1.csv"
# a code test writes next to its own input, never into outputs/
TAB = fs_path.parent if args.fold_scores else dirs_rq1["tables"]
scores = pd.read_csv(fs_path)
n_folds = len(config.OUTER_SEEDS) * config.N_OUTER_FOLDS

# every model must have been scored on the same 50 folds (paired design)
fold_sets = scores.groupby("model")[["repeat", "fold"]].apply(lambda g: frozenset(zip(g["repeat"], g["fold"])))
assert fold_sets.nunique() == 1 and len(fold_sets.iloc[0]) == n_folds, "models are not paired on the same folds"
ratio = (scores["n_test"] / scores["n_train"]).mean()          # about 0.25
log.info("RQ1: %d models x %d paired folds; n_test/n_train = %.3f", scores["model"].nunique(), n_folds, ratio)


def fold_vector(model, metric):
    s = scores[scores["model"] == model].sort_values(["repeat", "fold"])
    return s[metric].to_numpy()


# %% [markdown]
# ## 4. RQ1: all model pairs, per metric (Holm family = 6 pairs per metric)
# Difference = first model minus second model, in the metric's own units.
# ROC-AUC: positive = first model better. Brier: negative = first model better.

# %%
METRICS = config.RQ1_METRICS                                 # {"test_auc": "higher", "test_brier": "lower"}
pair_records = []
for metric, better in METRICS.items():
    for a, b in itertools.combinations(config.MODELS, 2):
        r = corrected_ttest(fold_vector(a, metric) - fold_vector(b, metric), n_train=1, n_test=ratio)
        pair_records.append({"family": f"RQ1 {metric}", "metric": metric, "model_1": a, "model_2": b,
                             "mean_1": fold_vector(a, metric).mean(), "mean_2": fold_vector(b, metric).mean(),
                             **r})
pairs = pd.DataFrame(pair_records)
pairs["p_holm"] = pairs.groupby("family")["p"].transform(holm)
pairs["significant"] = pairs["p_holm"] < ALPHA
pairs["better_model"] = [
    (r.model_1 if (r.mean_diff > 0) == (METRICS[r.metric] == "higher") else r.model_2) if r.significant else "n.s."
    for r in pairs.itertuples()]
pairs.to_csv(TAB / "A_rq1_tab02_pairwise_tests.csv", index=False)
log.info("RQ1 pairwise tests:\n%s", pairs.drop(columns=["family"]).round(4).to_string(index=False))

# %% [markdown]
# ## 5. RQ1: ranking per metric
# Best mean per metric, plus the models that do not differ significantly from it (Holm), so no
# single winner is named when the difference is not significant (Lecture 1 cell 38).

# %%
rank_records = []
for metric, better in METRICS.items():
    means = {m: fold_vector(m, metric).mean() for m in config.MODELS}
    best = max(means, key=means.get) if better == "higher" else min(means, key=means.get)
    for m in config.MODELS:
        if m == best:
            tied = True
        else:
            row = pairs[(pairs["metric"] == metric) & (pairs[["model_1", "model_2"]].isin([m, best]).all(axis=1))]
            tied = not bool(row["significant"].iloc[0])
        rank_records.append({"metric": metric, "model": m, "mean": means[m], "is_best": m == best,
                             "not_different_from_best": tied})
ranking = pd.DataFrame(rank_records)
ranking.to_csv(TAB / "R_rq1_tab02_ranking.csv", index=False)

# %% [markdown]
# ## 6. Best model for RQ1b and RQ3 (rule fixed before the main run)
# 1. Highest mean outer-fold ROC-AUC.
# 2. If it does not differ significantly (Holm) from the second-highest: the lower mean Brier of the two.

# %%
auc_means = {m: fold_vector(m, "test_auc").mean() for m in config.MODELS}
first, second = sorted(auc_means, key=auc_means.get, reverse=True)[:2]
row = pairs[(pairs["metric"] == "test_auc") & (pairs[["model_1", "model_2"]].isin([first, second]).all(axis=1))].iloc[0]
if row["significant"]:
    best_model, step = first, "1: highest mean ROC-AUC, significantly higher than the second"
else:
    brier_means = {m: fold_vector(m, "test_brier").mean() for m in (first, second)}
    best_model = min(brier_means, key=brier_means.get)
    step = "2: top two not significantly different in ROC-AUC (Holm); lower mean Brier chosen"
decision = {"best_model": best_model, "rule_step": step, "highest_auc": first, "second_auc": second,
            "auc_p_holm_top_two": float(row["p_holm"]), "auc_means": auc_means,
            "brier_means": {m: fold_vector(m, "test_brier").mean() for m in config.MODELS}}
(TAB / "best_model_rq1.json").write_text(json.dumps(decision, indent=2))
log.info("Best model: %s (rule step %s)", best_model, step)

# %% [markdown]
# ## 7. RQ1b: cancer-specific minus pan-cancer, per type (Holm family = 5 types per metric)
# Difference per fold = cancer-specific minus pan-cancer, on the same test patients of type X.
# ROC-AUC: positive = cancer-specific better. Brier: negative = cancer-specific better.
# The correction term uses that type's own n_test/n_train (about 0.25, as in RQ1).

# %%
dirs_rq1b = output_dirs(config.OUT_RQ1B)
rq1b_file = dirs_rq1b["raw"] / "fold_scores_rq1b.csv"
if rq1b_file.exists() and not args.fold_scores:
    s1b = pd.read_csv(rq1b_file)
    rq1b_records = []
    for metric in ("auc", "brier"):
        for ctype in config.RQ1B_CANCER_TYPES:
            s = s1b[s1b["cancer_type"] == ctype].sort_values(["repeat", "fold"])
            assert len(s) == n_folds, f"{ctype}: {len(s)} folds"
            r = corrected_ttest(s[f"{metric}_specific"] - s[f"{metric}_pan"],
                                n_train=1, n_test=(s["n_test"] / s["n_train"]).mean())
            rq1b_records.append({"family": f"RQ1b {metric}", "metric": metric, "cancer_type": ctype,
                                 "mean_specific": s[f"{metric}_specific"].mean(),
                                 "sd_specific": s[f"{metric}_specific"].std(),
                                 "mean_pan": s[f"{metric}_pan"].mean(), "sd_pan": s[f"{metric}_pan"].std(),
                                 **r})
    rq1b = pd.DataFrame(rq1b_records)
    rq1b["p_holm"] = rq1b.groupby("family")["p"].transform(holm)
    rq1b["significant"] = rq1b["p_holm"] < ALPHA
    rq1b.to_csv(dirs_rq1b["tables"] / "R_rq1b_tab01_comparison.csv", index=False)
    rq1b.to_csv(dirs_rq1b["figure_data"] / "R_rq1b_fig01_cancer_types.csv", index=False)
    log.info("RQ1b tests:\n%s", rq1b.drop(columns=["family"]).round(4).to_string(index=False))
else:
    log.info("RQ1b: no fold scores yet (run 03_rq1b_cancer_types.py after this script)")

# %% [markdown]
# ## 8. RQ3: gaps between race groups (Holm family = 4 criteria per comparison)
# Per fold: Black - White and Asian - White for ROC-AUC, Brier, FNR and FPR. Main threshold = training-fold
# base rate; the 0.5 threshold is the sensitivity analysis (same families, reported separately).
# The correction term uses the outer-fold ratio n_test/n_train (the groups are subsets of those folds).

# %%
dirs_rq3 = output_dirs(config.OUT_RQ3)
rq3_file = dirs_rq3["raw"] / "gaps_rq3.csv"
if rq3_file.exists() and not args.fold_scores:
    gaps = pd.read_csv(rq3_file)
    rq3_records = []
    for (thr, comp), s in gaps.groupby(["threshold", "comparison"], sort=False):
        s = s.sort_values(["repeat", "fold"])
        assert len(s) == n_folds
        for crit in ("auc", "brier", "fnr", "fpr"):
            rq3_records.append({"threshold": thr, "comparison": comp, "criterion": crit,
                                **corrected_ttest(s[f"gap_{crit}"], n_train=1, n_test=ratio)})
    rq3 = pd.DataFrame(rq3_records)
    rq3["p_holm"] = rq3.groupby(["threshold", "comparison"])["p"].transform(holm)
    rq3["significant"] = rq3["p_holm"] < ALPHA
    rq3.to_csv(dirs_rq3["tables"] / "R_rq3_tab02_gap_tests.csv", index=False)
    log.info("RQ3 gap tests:\n%s", rq3.round(4).to_string(index=False))
else:
    log.info("RQ3: no gaps yet (run 05_rq3_errors.py after this script)")
