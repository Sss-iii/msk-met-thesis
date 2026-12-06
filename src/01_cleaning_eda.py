"""Step 1: deterministic cleaning before any split, then EDA.

Cleaning: reads the raw TSV (read-only, hash checked before and after), writes
data_processed/msk_met_clean.csv and a cleaning summary (CSV + JSON) that
compares every count with the expected value in config.EXPECTED.

EDA: descriptive, on the whole cohort; no modelling choice uses outcome
relations in test folds (Lecture 1 cell 21). Writes tables and figure data
to outputs/00_data/; the figures are drawn by 07_figures_tables.py.
"""
import json
import re

import numpy as np
import pandas as pd

import config
from utils import check_raw_hash, output_dirs, setup_logging


def snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def clean(raw: pd.DataFrame, log) -> tuple[pd.DataFrame, list]:
    steps = []  # (step, value, expected) rows for the summary

    def record(step, value, expected=None):
        ok = None if expected is None else bool(np.isclose(value, expected))
        steps.append({"step": step, "value": value, "expected": expected, "matches_expected": ok})
        log.info("%s: %s%s", step, value, "" if expected is None else f" (expected {expected}, match={ok})")

    record("rows_raw", len(raw), config.EXPECTED["n_raw"])
    record("columns_raw", raw.shape[1])

    # Cohort: metastatic patients only
    df = raw[raw[config.COHORT_COL] == True].copy()  # noqa: E712 (column is bool)
    record("rows_cohort", len(df), config.EXPECTED["n_cohort"])
    record("rows_excluded_non_metastatic", len(raw) - len(df), config.EXPECTED["n_excluded"])

    # Target
    df[config.TARGET] = (df[config.STATUS_COL] == config.STATUS_DECEASED).astype(int)
    if df[config.STATUS_COL].isna().any():
        raise ValueError("Missing survival status in cohort")
    record("pct_deceased", round(100 * df[config.TARGET].mean(), 1), config.EXPECTED["pct_deceased"])

    # One row per patient
    record("unique_patient_id", df["Patient ID"].nunique(), len(df))

    # Race group (not a model feature)
    df[config.GROUP_COL] = df["Race Category"].map(config.RACE_MAP).fillna(config.RACE_OTHER)
    for g in config.RACE_GROUPS:
        record(f"n_race_{snake(g)}", int((df[config.GROUP_COL] == g).sum()))
    for g in config.RACE_GROUPS:
        record(f"pct_race_{snake(g)}", round(100 * (df[config.GROUP_COL] == g).mean(), 1))

    # Drop columns
    drop = (config.DROP_LEAKAGE + config.DROP_IDENTIFIERS_CONSTANTS + config.DROP_REDUNDANT
            + config.DROP_TECHNICAL + ["Race Category", config.STATUS_COL])
    missing_cols = [c for c in drop if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Columns to drop not found: {missing_cols}")
    df = df.drop(columns=drop)
    record("columns_dropped", len(drop))

    # Recoding
    n_primary = int(df["Metastatic Site"].isna().sum())
    df["Metastatic Site"] = df["Metastatic Site"].fillna(config.METASTATIC_SITE_PRIMARY)
    record("metastatic_site_recoded_primary_sample", n_primary, config.EXPECTED["metastatic_site_primary_recoded"])
    # Check: "Primary sample" occurs exactly when sample_type = Primary
    agree = int(((df["Metastatic Site"] == config.METASTATIC_SITE_PRIMARY)
                 == (df["Sample Type"] == "Primary")).sum())
    record("metastatic_site_primary_agrees_with_sample_type", agree, len(df))

    n_neg_msi = int((df["MSI Score"] < 0).sum())
    df.loc[df["MSI Score"] < 0, "MSI Score"] = np.nan
    record("msi_score_negative_set_missing", n_neg_msi)

    mets_cols = [c for c in df.columns if c.startswith(config.METS_PREFIX)]
    values = set(pd.unique(df[mets_cols].values.ravel()))
    if not values <= {"Yes", "No"}:
        raise ValueError(f"Unexpected mets_* values: {values}")
    df[mets_cols] = (df[mets_cols] == "Yes").astype(int)
    record("mets_flags_yes_no_to_0_1", len(mets_cols), 21)

    rename = dict(config.RENAME)
    rename.update({c: "mets_" + snake(c[len(config.METS_PREFIX):]) for c in mets_cols})
    df = df.rename(columns=rename)

    # Feature check
    mets_flags = [rename[c] for c in mets_cols]
    features = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + mets_flags
    other = [c for c in df.columns if c not in features + [config.ID_COL, config.TARGET, config.GROUP_COL]]
    if other:
        raise KeyError(f"Unexpected columns left: {other}")
    record("n_features", len(features), config.N_FEATURES_EXPECTED)
    record("n_features_binary", len(mets_flags), 21)
    record("n_features_numeric", len(config.NUMERIC_FEATURES), 7)
    record("n_features_categorical", len(config.CATEGORICAL_FEATURES), 6)

    # Remaining missing values (to be imputed inside the CV pipeline)
    miss = df[features].isna().sum()
    for col, n in miss[miss > 0].items():
        record(f"missing_{col}", int(n), config.EXPECTED["missing"].get(col, 0))
    for col, n in config.EXPECTED["missing"].items():
        if miss.get(col, 0) == 0:
            record(f"missing_{col}", 0, n)

    cols = [config.ID_COL, config.TARGET, config.GROUP_COL] + features
    return df[cols].reset_index(drop=True), steps


def feature_lists(df: pd.DataFrame) -> dict:
    mets = [c for c in df.columns if c.startswith("mets_")]
    groups = {g: list(cols) for g, cols in config.FEATURE_GROUPS.items()}
    groups["Metastatic"] = mets + groups["Metastatic"]
    ftype = {c: "binary" for c in mets}
    ftype.update({c: "numeric" for c in config.NUMERIC_FEATURES})
    ftype.update({c: "categorical" for c in config.CATEGORICAL_FEATURES})
    return {"mets": mets, "groups": groups, "type": ftype}


def outlier_share(x: pd.Series) -> float:
    """% of non-missing values outside 1.5 x IQR (boxplot whiskers, Lecture 1 cells 18-20)."""
    x = x.dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    return 100 * ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean()


def eda(df: pd.DataFrame, log) -> None:
    dirs = output_dirs(config.OUT_DATA)
    tab, figd = dirs["tables"], dirs["figure_data"]
    fl = feature_lists(df)
    features = [c for g in fl["groups"].values() for c in g]
    num = config.NUMERIC_FEATURES

    # Inspection (Lecture 1 cells 5-7): logged only
    log.info("EDA shape: %s", df.shape)
    log.info("EDA head:\n%s", df.head().to_string())
    log.info("EDA dtypes:\n%s", df.dtypes.to_string())

    # Per-feature table (appendix): group, type, missing, summary
    rows = []
    for group, cols in fl["groups"].items():
        for c in cols:
            x = df[c]
            row = {"feature": c, "group": group, "type": fl["type"][c],
                   "n_missing": int(x.isna().sum()), "pct_missing": 100 * x.isna().mean()}
            if fl["type"][c] == "numeric":
                row.update(median=x.median(), q1=x.quantile(0.25), q3=x.quantile(0.75))
            elif fl["type"][c] == "binary":
                row.update(n_yes=int(x.sum()), pct_yes=100 * x.mean())
            else:
                row.update(n_levels=int(x.nunique()), most_frequent=x.mode().iloc[0],
                           pct_most_frequent=100 * (x == x.mode().iloc[0]).mean())
            rows.append(row)
    feat = pd.DataFrame(rows)
    feat.to_csv(tab / "A_data_tab01_features.csv", index=False)

    # Dataset table (main text): one row per feature group, plus the cohort
    grp = feat.groupby("group", sort=False).agg(
        n_features=("feature", "size"),
        n_numeric=("type", lambda s: (s == "numeric").sum()),
        n_binary=("type", lambda s: (s == "binary").sum()),
        n_categorical=("type", lambda s: (s == "categorical").sum()),
        features_with_missing=("n_missing", lambda s: (s > 0).sum()),
        features=("feature", lambda s: ", ".join(s)),
    ).reset_index()
    grp.to_csv(tab / "M_data_tab01_dataset.csv", index=False)
    log.info("Features per group:\n%s", grp.drop(columns="features").to_string(index=False))
    if len(features) != config.N_FEATURES_EXPECTED:
        raise ValueError(f"{len(features)} features, expected {config.N_FEATURES_EXPECTED}")

    # Target overall and by race group (Lecture 1 cells 23-24)
    rows = [{"group": "All", "n": len(df), "n_deceased": int(df[config.TARGET].sum())}]
    for g in config.RACE_GROUPS:
        s = df[df[config.GROUP_COL] == g]
        rows.append({"group": g, "n": len(s), "n_deceased": int(s[config.TARGET].sum())})
    tgt = pd.DataFrame(rows)
    tgt["pct_of_cohort"] = 100 * tgt["n"] / len(df)
    tgt["pct_deceased"] = 100 * tgt["n_deceased"] / tgt["n"]
    tgt.to_csv(figd / "M_data_fig02_target_by_race.csv", index=False)
    log.info("Target by race group:\n%s", tgt.to_string(index=False))

    # Missingness per feature, overall and by race group
    miss_cols = [c for c in features if df[c].isna().any()]
    miss = pd.DataFrame({"feature": miss_cols,
                         "n_missing_all": [int(df[c].isna().sum()) for c in miss_cols],
                         "pct_missing_all": [100 * df[c].isna().mean() for c in miss_cols]})
    for g in config.RACE_GROUPS:
        s = df[df[config.GROUP_COL] == g]
        miss[f"n_missing_{g}"] = [int(s[c].isna().sum()) for c in miss_cols]
        miss[f"pct_missing_{g}"] = [100 * s[c].isna().mean() for c in miss_cols]
    miss.to_csv(tab / "A_data_tab02_missingness.csv", index=False)
    log.info("Missingness:\n%s", miss.to_string(index=False))

    # Numeric summary: describe + skewness + outlier share (Lecture 1 cells 7, 15-20)
    desc = df[num].describe().T
    desc["skewness"] = df[num].skew()
    desc["pct_outside_1_5_iqr"] = [outlier_share(df[c]) for c in num]
    desc.index.name = "feature"
    desc.reset_index().to_csv(tab / "A_data_tab03_numeric_summary.csv", index=False)
    log.info("Numeric summary:\n%s", desc.to_string())

    # Histograms (Lecture 1 cells 15-17; no normal-curve overlay): 50 equal-width bins
    hist = []
    for c in num:
        x = df[c].dropna()
        counts, edges = np.histogram(x, bins=50)
        hist.append(pd.DataFrame({"feature": c, "bin_left": edges[:-1], "bin_right": edges[1:],
                                  "count": counts}))
    pd.concat(hist).to_csv(figd / "A_data_fig01_histograms.csv", index=False)

    # Boxplots (Lecture 1 cells 18-20): box statistics + every outlier value
    box, fliers = [], []
    for c in num:
        x = df[c].dropna()
        q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inside = x[(x >= lo) & (x <= hi)]
        box.append({"feature": c, "n": len(x), "q1": q1, "median": med, "q3": q3,
                    "whisker_low": inside.min(), "whisker_high": inside.max(),
                    "n_outliers": int(((x < lo) | (x > hi)).sum())})
        fliers.append(pd.DataFrame({"feature": c, "value": x[(x < lo) | (x > hi)].values}))
    pd.DataFrame(box).to_csv(figd / "A_data_fig02_boxplots.csv", index=False)
    pd.concat(fliers).to_csv(figd / "A_data_fig02_boxplots_outliers.csv", index=False)

    # Correlation: Spearman heatmap over numeric + binary features (Lecture 1 cells 21-22)
    corr_cols = num + fl["mets"]
    spearman = df[corr_cols].corr(method="spearman")
    pearson = df[corr_cols].corr(method="pearson")
    spearman.to_csv(figd / "A_data_fig03_spearman.csv")
    pairs = []
    for i, a in enumerate(corr_cols):
        for b in corr_cols[i + 1:]:
            pairs.append({"feature_1": a, "feature_2": b,
                          "spearman": spearman.loc[a, b], "pearson": pearson.loc[a, b]})
    pairs = pd.DataFrame(pairs)
    pairs["abs_difference"] = (pairs["spearman"] - pairs["pearson"]).abs()
    flagged = pairs[(pairs["spearman"].abs() > 0.7) | (pairs["pearson"].abs() > 0.7)
                    | (pairs["abs_difference"] > 0.3)]
    flagged.sort_values("abs_difference", ascending=False).to_csv(
        tab / "A_data_tab04_correlation_pairs.csv", index=False)
    log.info("Correlation pairs with |r| > 0.7 or |Spearman - Pearson| > 0.3:\n%s",
             flagged.to_string(index=False))

    # Rare categories (< 1 % of rows) per categorical feature
    rare = []
    for c in config.CATEGORICAL_FEATURES:
        share = df[c].value_counts(normalize=True)
        small = share[share < 0.01]
        rare.append({"feature": c, "n_levels": len(share), "n_levels_below_1pct": len(small),
                     "pct_rows_in_rare_levels": 100 * small.sum()})
    rare = pd.DataFrame(rare)
    rare.to_csv(tab / "A_data_tab05_rare_categories.csv", index=False)
    log.info("Rare categories:\n%s", rare.to_string(index=False))


def main():
    log = setup_logging("01_cleaning_eda")
    hash_before = check_raw_hash("before reading", log)
    raw = pd.read_csv(config.RAW_FILE, sep="\t")
    hash_after = check_raw_hash("after reading", log)

    df, steps = clean(raw, log)

    config.PROCESSED_DIR.mkdir(exist_ok=True)
    df.to_csv(config.CLEAN_FILE, index=False)
    log.info("Wrote %s (%d rows, %d columns)", config.CLEAN_FILE.name, *df.shape)

    dirs = output_dirs(config.OUT_DATA)
    summary = pd.DataFrame(steps)
    summary.to_csv(dirs["tables"] / "cleaning_summary.csv", index=False)
    with open(dirs["tables"] / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump({"raw_sha256_before": hash_before, "raw_sha256_after": hash_after,
                   "steps": steps}, f, indent=2, default=str)

    mismatches = summary[summary["matches_expected"] == False]  # noqa: E712
    if len(mismatches):
        log.warning("Counts that differ from config.EXPECTED:\n%s", mismatches.to_string(index=False))
    else:
        log.info("All counts match config.EXPECTED.")

    eda(df, log)


if __name__ == "__main__":
    main()
