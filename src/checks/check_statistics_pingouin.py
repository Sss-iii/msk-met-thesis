"""Verify our statistics with an established package (pingouin).

pingouin has no corrected resampled t-test (Nadeau & Bengio, Lecture 2), so it checks every building
block of our test for all 38 comparisons (RQ1 12, RQ1b 10, RQ3 16):
  1. mean difference and degrees of freedom = pingouin.ttest (paired, or one-sample for RQ3 gaps);
  2. our t = pingouin's ordinary t * sqrt((1/m) / (1/m + n_test/n_train)), the variance correction;
  3. our 95 % CI = mean +- t_crit * (mean / pingouin t), widened by sqrt((1/m + r) / (1/m)) (pingouin's own
     CI column is rounded to 2 decimals, so it is rebuilt from its unrounded t);
  4. our p = two-sided p of the corrected t with m - 1 df (scipy t distribution);
  5. our Holm-adjusted p = pingouin.multicomp(method="holm") within each pre-specified family.
The formula of the correction itself comes from Lecture 2 / Nadeau & Bengio and is not in pingouin.
Run: python src/checks/check_statistics_pingouin.py   -> PASS/FAIL per check; exits 1 on any FAIL.
"""
import itertools

import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import t as t_dist

from common import check, finish
import config

TOL = 1e-9


def verify(diff_or_pair, ratio, ours):
    """Return the absolute deviations between our test result and the pingouin-based reconstruction."""
    if isinstance(diff_or_pair, tuple):
        x, y = diff_or_pair
        r = pg.ttest(x, y, paired=True, confidence=0.95)
        d = x - y
    else:
        d = diff_or_pair
        r = pg.ttest(d, 0, confidence=0.95)
    m = len(d)
    factor = np.sqrt((1 / m) / (1 / m + ratio))
    t_pg, dof = float(r["T"].iloc[0]), float(r["dof"].iloc[0])
    mean = d.mean()
    t_corr = t_pg * factor
    # pingouin rounds its CI column to 2 decimals, so the CI is rebuilt from pingouin's t:
    # ordinary SE = mean / t; corrected half-width = t_crit(dof) * SE / factor
    half = t_dist.ppf(0.975, dof) * abs(mean / t_pg) / factor
    p_corr = 2 * t_dist.sf(abs(t_corr), dof)
    return {"mean": abs(mean - ours["mean_diff"]), "dof": abs(dof - ours["df"]), "t": abs(t_corr - ours["t"]),
            "ci_low": abs(mean - half - ours["ci_low"]), "ci_high": abs(mean + half - ours["ci_high"]),
            "p_dev": abs(p_corr - ours["p"])}


rows = []
# ---- RQ1: 6 model pairs per metric
scores = pd.read_csv(config.OUT_RQ1 / "raw" / "fold_scores_rq1.csv")
ratio1 = (scores["n_test"] / scores["n_train"]).mean()
pairs = pd.read_csv(config.OUT_RQ1 / "tables" / "A_rq1_tab02_pairwise_tests.csv")


def vec(model, metric):
    return scores[scores["model"] == model].sort_values(["repeat", "fold"])[metric].to_numpy()


for _, o in pairs.iterrows():
    dev = verify((vec(o["model_1"], o["metric"]), vec(o["model_2"], o["metric"])), ratio1, o)
    rows.append({"rq": "RQ1", "family": o["family"], "p": o["p"], "p_holm": o["p_holm"], **dev})

# ---- RQ1b: cancer-specific minus pan-cancer, 5 types per metric
s1b = pd.read_csv(config.OUT_RQ1B / "raw" / "fold_scores_rq1b.csv")
t1b = pd.read_csv(config.OUT_RQ1B / "tables" / "R_rq1b_tab01_comparison.csv")
for _, o in t1b.iterrows():
    s = s1b[s1b["cancer_type"] == o["cancer_type"]].sort_values(["repeat", "fold"])
    dev = verify((s[f"{o['metric']}_specific"].to_numpy(), s[f"{o['metric']}_pan"].to_numpy()),
                 (s["n_test"] / s["n_train"]).mean(), o)
    rows.append({"rq": "RQ1b", "family": o["family"], "p": o["p"], "p_holm": o["p_holm"], **dev})

# ---- RQ3: gaps per fold (one-sample against 0), 4 criteria per comparison and threshold
gaps = pd.read_csv(config.OUT_RQ3 / "raw" / "gaps_rq3.csv", dtype={"threshold": str})
t3 = pd.read_csv(config.OUT_RQ3 / "tables" / "R_rq3_tab02_gap_tests.csv", dtype={"threshold": str})
for _, o in t3.iterrows():
    s = gaps[(gaps["threshold"] == o["threshold"]) & (gaps["comparison"] == o["comparison"])].sort_values(["repeat", "fold"])
    dev = verify(s[f"gap_{o['criterion']}"].to_numpy(), ratio1, o)
    rows.append({"rq": "RQ3", "family": f"RQ3 {o['threshold']} {o['comparison']}", "p": o["p"],
                 "p_holm": o["p_holm"], **dev})

res = pd.DataFrame(rows)
check("number of comparisons verified (RQ1 12, RQ1b 10, RQ3 16)",
      (res["rq"].value_counts().to_dict() == {"RQ1": 12, "RQ1b": 10, "RQ3": 16}))
for col, name in (("mean", "mean difference"), ("dof", "degrees of freedom (49)"), ("t", "corrected t"),
                  ("ci_low", "95% CI lower bound"), ("ci_high", "95% CI upper bound"), ("p_dev", "p-value")):
    worst = res[col].max()
    check(f"{name} = pingouin-based value, all 38 tests (max abs diff {worst:.1e})", worst < TOL)

# Holm within each pre-specified family
dev_holm = []
for fam, g in res.groupby("family"):
    _, p_adj = pg.multicomp(g["p"].to_numpy(), alpha=config.ALPHA, method="holm")
    dev_holm.append(np.max(np.abs(p_adj - g["p_holm"].to_numpy())))
check(f"Holm-adjusted p = pingouin.multicomp per family ({len(dev_holm)} families; max abs diff "
      f"{max(dev_holm):.1e})", max(dev_holm) < TOL)
print(f"pingouin {pg.__version__}; n_test/n_train RQ1 = {ratio1:.4f}")
finish()
