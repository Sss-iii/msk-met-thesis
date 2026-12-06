"""Outer folds.

The outer folds are defined once, here, so RQ1, RQ1b, RQ2 and RQ3 all use the
same 50 test folds (paired comparison, Lecture 2 cell 13).
- 5 folds x 10 repeats; repeat r uses seed config.OUTER_SEEDS[r].
- Stratified on deceased x race_group (inner folds: deceased only, see config).

Run: python src/folds.py  (writes data_processed/outer_folds.csv and the fold-composition table)
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config
from utils import output_dirs, setup_logging


def strata(df: pd.DataFrame) -> pd.Series:
    return df[config.TARGET].astype(str) + "_" + df[config.GROUP_COL]


def make_outer_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: patient_id, repeat, seed, fold (the test fold the patient belongs to)."""
    rows = []
    y = strata(df)
    for repeat, seed in enumerate(config.OUTER_SEEDS):
        skf = StratifiedKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=seed)
        for fold, (_, test_idx) in enumerate(skf.split(df, y)):
            rows.append(pd.DataFrame({config.ID_COL: df[config.ID_COL].iloc[test_idx].values,
                                      "repeat": repeat, "seed": seed, "fold": fold}))
    folds = pd.concat(rows, ignore_index=True)
    assert len(folds) == len(df) * config.N_REPEATS
    return folds


def load_outer_folds() -> pd.DataFrame:
    return pd.read_csv(config.OUTER_FOLDS_FILE)


def fold_composition(df: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Per outer test fold: n, % deceased, n per race group."""
    m = folds.merge(df[[config.ID_COL, config.TARGET, config.GROUP_COL]], on=config.ID_COL)
    comp = m.groupby(["repeat", "fold"]).agg(n=(config.ID_COL, "size"),
                                             pct_deceased=(config.TARGET, lambda s: 100 * s.mean()))
    by_race = m.groupby(["repeat", "fold", config.GROUP_COL]).size().unstack(fill_value=0)
    by_race.columns = [f"n_{c}" for c in by_race.columns]
    return comp.join(by_race).reset_index()


def main():
    log = setup_logging("folds")
    df = pd.read_csv(config.CLEAN_FILE)
    folds = make_outer_folds(df)
    folds.to_csv(config.OUTER_FOLDS_FILE, index=False)
    log.info("Wrote %s: %d rows (%d patients x %d repeats), seeds %s",
             config.OUTER_FOLDS_FILE.name, len(folds), len(df), config.N_REPEATS, config.OUTER_SEEDS)

    comp = fold_composition(df, folds)
    methods = output_dirs(config.OUT_METHODS)
    comp.to_csv(methods["tables"] / "A_methods_tab02_outer_fold_composition.csv", index=False)
    log.info("Outer test folds (n=50), min-max: n %d-%d; %% deceased %.1f-%.1f; Black %d-%d; Asian %d-%d; White %d-%d",
             comp["n"].min(), comp["n"].max(), comp["pct_deceased"].min(), comp["pct_deceased"].max(),
             comp["n_Black"].min(), comp["n_Black"].max(), comp["n_Asian"].min(), comp["n_Asian"].max(),
             comp["n_White"].min(), comp["n_White"].max())


if __name__ == "__main__":
    main()
