"""Check every reported RQ1 number on an independent code path.

Recomputes the RQ1 numbers on an own code path from the saved test-fold predictions,
the outer-fold file and the cleaned data, and compares them with the saved outputs in
outputs/01_rq1/ (fold scores, summary, naive baseline, calibration, pairwise tests,
best model, hyperparameter table, display tables).
Run: python src/checks/check_rq1.py   -> prints PASS/FAIL per check; exits 1 on any FAIL.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}")


def close(name, expected, saved, tol=1e-9):
    check(name, np.allclose(np.asarray(expected, float), np.asarray(saved, float), atol=tol, equal_nan=True),
          f"max abs diff {np.nanmax(np.abs(np.asarray(expected, float) - np.asarray(saved, float))):.2e}")


def main():
    raw, tab, figd = config.OUT_RQ1 / "raw", config.OUT_RQ1 / "tables", config.OUT_RQ1 / "figure_data"
    scores = pd.read_csv(raw / "fold_scores_rq1.csv")
    naive = pd.read_csv(raw / "fold_scores_rq1_naive.csv")
    pred = pd.read_csv(raw / "predictions_rq1.csv")
    df = pd.read_csv(config.CLEAN_FILE)
    folds = pd.read_csv(config.OUTER_FOLDS_FILE)
    keys = ["model", "repeat", "fold"]

    # ---- design: 50 folds per model, every patient once per repeat, test patients = outer_folds.csv
    check("50 folds per model", (scores.groupby("model").size() == 50).all() and scores["model"].nunique() == 4)
    per_rep = pred.groupby(["model", "repeat"])[config.ID_COL].agg(["size", "nunique"])
    check("each repeat predicts every patient once", ((per_rep["size"] == len(df)) & (per_rep["nunique"] == len(df))).all())
    m = pred[pred["model"] == "LR"].merge(folds, on=[config.ID_COL, "repeat"], suffixes=("", "_file"))
    check("test patients match outer_folds.csv", len(m) == 10 * len(df) and (m["fold"] == m["fold_file"]).all())
    y = df.set_index(config.ID_COL)[config.TARGET].astype(int)
    check("y_true equals the cleaned outcome", (pred[config.ID_COL].map(y).values == pred["y_true"].values).all())

    # ---- test ROC-AUC and Brier per fold, recomputed from the probabilities
    rec = pred.groupby(keys).apply(lambda g: pd.Series({
        "auc": roc_auc_score(g["y_true"], g["y_prob"]),
        "brier": np.mean((g["y_prob"] - g["y_true"]) ** 2)}), include_groups=False).reset_index()
    j = scores.merge(rec, on=keys)
    close("test_auc per fold (200)", j["auc"], j["test_auc"])
    close("test_brier per fold (200)", j["brier"], j["test_brier"])
    fs = pd.read_csv(figd / "R_rq1_fig01_fold_scores.csv").merge(scores, on=keys, suffixes=("", "_s"))
    close("figure data fig01 = fold scores", fs[["test_auc", "test_brier"]], fs[["test_auc_s", "test_brier_s"]])

    # ---- summary (mean, SD with ddof = 1, gaps)
    summ = pd.read_csv(raw / "summary_rq1.csv", index_col="model")
    allsc = pd.concat([scores, naive])
    for met in ["train_auc", "val_auc", "test_auc", "train_brier", "test_brier"]:
        g = allsc.groupby("model")[met]
        close(f"summary {met} mean", g.mean().reindex(summ.index), summ[f"{met}_mean"])
        close(f"summary {met} sd", g.std(ddof=1).reindex(summ.index), summ[f"{met}_std"])
    close("summary gap train-test", summ["train_auc_mean"] - summ["test_auc_mean"], summ["auc_gap_train_test"])

    # ---- naive baseline: training-fold base rate
    tr_rate = {}
    for (r, f), g in folds.groupby(["repeat", "fold"]):
        train = y.drop(g[config.ID_COL])
        tr_rate[(r, f)] = train.mean()
    nb = naive.copy()
    nb["brier_re"] = [np.mean((y.loc[folds[(folds.repeat == r) & (folds.fold == f)][config.ID_COL]].values
                              - tr_rate[(r, f)]) ** 2) for r, f in zip(nb["repeat"], nb["fold"])]
    close("naive test_brier per fold", nb["brier_re"], nb["test_brier"])
    check("naive test_auc = 0.5", np.allclose(naive["test_auc"], 0.5))

    # ---- calibration: 10 quantile bins per repeat (own binning), averaged over repeats
    cal = pd.read_csv(raw / "calibration_per_repeat_rq1.csv")
    out = []
    for (mod, r), g in pred.groupby(["model", "repeat"]):
        edges = np.percentile(g["y_prob"], np.linspace(0, 100, 11))
        # bin k holds probabilities in (edge_k, edge_k+1]; the lowest bin also holds the minimum
        b = np.searchsorted(edges[1:-1], g["y_prob"], side="left")
        agg = g.assign(b=b).groupby("b").agg(mp=("y_prob", "mean"), fp=("y_true", "mean"))
        out += [{"model": mod, "repeat": r, "bin": i, "mp": a, "fp": c} for i, (a, c) in enumerate(agg.values)]
    cc = cal.merge(pd.DataFrame(out), on=["model", "repeat", "bin"])
    check("calibration bins per model x repeat = 10", (cal.groupby(["model", "repeat"]).size() == 10).all())
    close("calibration mean_predicted", cc["mp"], cc["mean_predicted"])
    close("calibration fraction_deceased", cc["fp"], cc["fraction_deceased"])
    cf = pd.read_csv(figd / "R_rq1_fig02_calibration.csv")
    avg = cal.groupby(["model", "bin"])[["mean_predicted", "fraction_deceased"]].mean().reset_index()
    close("figure data fig02 = mean over repeats", cf.merge(avg, on=["model", "bin"])[["mean_predicted_x", "fraction_deceased_x"]],
          cf.merge(avg, on=["model", "bin"])[["mean_predicted_y", "fraction_deceased_y"]])

    # ---- pairwise corrected t-tests (Nadeau & Bengio), own implementation with scipy + Holm
    pw = pd.read_csv(tab / "A_rq1_tab02_pairwise_tests.csv")
    ratio = (scores["n_test"] / scores["n_train"]).mean()
    rows = []
    for met in config.RQ1_METRICS:
        for a, b in combinations(config.MODELS, 2):
            d = (scores[scores.model == a].sort_values(["repeat", "fold"])[met].values
                 - scores[scores.model == b].sort_values(["repeat", "fold"])[met].values)
            k = len(d)
            se = np.sqrt(np.var(d, ddof=1) * (1 / k + ratio))
            t = d.mean() / se
            p = 2 * stats.t.sf(abs(t), k - 1)
            q = stats.t.ppf(0.975, k - 1)
            rows.append({"metric": met, "model_1": a, "model_2": b, "d": d.mean(), "lo": d.mean() - q * se,
                         "hi": d.mean() + q * se, "t_re": t, "p_re": p})
    re = pd.DataFrame(rows)
    re["p_holm_re"] = np.nan
    for met, g in re.groupby("metric"):
        order = g["p_re"].sort_values().index
        adj = np.maximum.accumulate([min(1, (len(g) - i) * re.loc[ix, "p_re"]) for i, ix in enumerate(order)])
        re.loc[order, "p_holm_re"] = adj
    jj = pw.merge(re, on=["metric", "model_1", "model_2"])
    check("12 pairwise tests", len(jj) == 12)
    close("pairwise mean difference", jj["d"], jj["mean_diff"])
    close("pairwise CI low/high", jj[["lo", "hi"]], jj[["ci_low", "ci_high"]])
    close("pairwise t", jj["t_re"], jj["t"], tol=1e-8)
    close("pairwise p", jj["p_re"], jj["p"], tol=1e-10)
    close("pairwise p Holm", jj["p_holm_re"], jj["p_holm"], tol=1e-10)
    check("significance = p_holm < 0.05", ((jj["p_holm_re"] < config.ALPHA) == jj["significant"]).all())

    # ---- best model rule
    best = json.loads((tab / "best_model_rq1.json").read_text())
    auc = scores.groupby("model")["test_auc"].mean().sort_values(ascending=False)
    first, second = auc.index[0], auc.index[1]
    sig = jj[(jj.metric == "test_auc") & jj[["model_1", "model_2"]].isin([first, second]).all(axis=1)]["p_holm_re"].iloc[0] < config.ALPHA
    expected = first if sig else scores[scores.model.isin([first, second])].groupby("model")["test_brier"].mean().idxmin()
    check("best model", expected == best["best_model"], f"recomputed {expected}, saved {best['best_model']}")

    # ---- hyperparameter counts
    hp = pd.read_csv(raw / "hyperparameters_rq1.csv")
    ok = True
    for _, r in hp.iterrows():
        picks = scores.loc[scores.model == r["model"], "best_params"].map(lambda s: json.loads(s)[f"model__{r['hyperparameter']}"])
        counts = {str(k): int(v) for k, v in picks.value_counts(dropna=False).items()}
        ok &= counts == json.loads(r["n_folds_per_value"])
    check("hyperparameter counts per value", ok)
    tn = scores.loc[scores.model == "TabNet", "tabnet_epochs"]
    check("TabNet epochs below max_epochs", (tn < config.TABNET_MAX_EPOCHS).all(), f"range {tn.min():.0f}-{tn.max():.0f}")

    # ---- display table R_rq1_tab01 matches the summary (3 decimals)
    disp = pd.read_csv(tab / "R_rq1_tab01_performance_display.csv")
    xgb = disp.loc[disp["Model"] == "XGBoost", "Test ROC-AUC"].iloc[0].strip("*")
    check("display XGBoost test ROC-AUC", xgb == f"{summ.loc['XGBoost', 'test_auc_mean']:.3f} ± {summ.loc['XGBoost', 'test_auc_std']:.3f}", xgb)

    print(f"\n{sum(results)}/{len(results)} PASS")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
