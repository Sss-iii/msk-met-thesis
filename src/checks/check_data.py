"""Check every reported data/EDA number on an independent code path.

Recomputes the numbers independently from the RAW file (own code path, not the
cleaning function) and compares them with the saved outputs in outputs/00_data/.
Run: python src/checks/check_data.py   -> prints PASS/FAIL per check; exits 1 on any FAIL.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from utils import sha256  # noqa: E402

results = []


def check(name, expected, saved, tol=1e-9):
    ok = bool(np.isclose(float(expected), float(saved), atol=tol))
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: recomputed={expected} saved={saved}")


def main():
    check("raw sha256 unchanged", 1, int(sha256(config.RAW_FILE) == config.RAW_SHA256))
    raw = pd.read_csv(config.RAW_FILE, sep="\t")
    coh = raw[raw["Metastatic patient"].astype(str) == "True"]
    dead = coh["Overall Survival Status"].str.startswith("1")

    tab = config.OUT_DATA / "tables"
    figd = config.OUT_DATA / "figure_data"
    summ = pd.read_csv(tab / "cleaning_summary.csv").set_index("step")["value"].astype(float)
    check("rows_cohort", len(coh), summ["rows_cohort"])
    check("rows_excluded", len(raw) - len(coh), summ["rows_excluded_non_metastatic"])
    check("pct_deceased (1 dp)", round(100 * dead.mean(), 1), summ["pct_deceased"])

    race = coh["Race Category"].map({"White": "White", "Black or african american": "Black",
                                     "Asian-far east/indian subcont": "Asian"}).fillna("Other/Unknown")
    tgt = pd.read_csv(figd / "M_data_fig02_target_by_race.csv").set_index("group")
    check("target All n_deceased", dead.sum(), tgt.loc["All", "n_deceased"])
    for g in ["White", "Black", "Asian", "Other/Unknown"]:
        check(f"target {g} n", (race == g).sum(), tgt.loc[g, "n"])
        check(f"target {g} pct_deceased", 100 * dead[race == g].mean(), tgt.loc[g, "pct_deceased"])

    num = pd.read_csv(tab / "A_data_tab03_numeric_summary.csv").set_index("feature")
    raw_num = {"tmb": "TMB (nonsynonymous)", "met_count": "Met Count",
               "fraction_genome_altered": "Fraction Genome Altered"}
    for f, col in raw_num.items():
        x = coh[col].dropna()
        check(f"skewness {f}", x.skew(), num.loc[f, "skewness"], tol=1e-6)
        q1, q3 = x.quantile([0.25, 0.75])
        i = q3 - q1
        check(f"% outside 1.5 IQR {f}", 100 * ((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).mean(),
              num.loc[f, "pct_outside_1_5_iqr"], tol=1e-6)
    msi = coh["MSI Score"].where(coh["MSI Score"] >= 0)
    check("skewness msi_score", msi.dropna().skew(), num.loc["msi_score", "skewness"], tol=1e-6)

    miss = pd.read_csv(tab / "A_data_tab02_missingness.csv").set_index("feature")
    for f, col in {"age_at_sequencing": "Age at Sequencing", "tumor_purity": "Tumor Purity",
                   "sex": "Sex", "msi_type": "MSI Type"}.items():
        check(f"missing {f}", coh[col].isna().sum(), miss.loc[f, "n_missing_all"])
    check("missing msi_score", msi.isna().sum(), miss.loc["msi_score", "n_missing_all"])

    pairs = pd.read_csv(tab / "A_data_tab04_correlation_pairs.csv")
    p = pairs[(pairs.feature_1 == "met_count") & (pairs.feature_2 == "met_site_count")].iloc[0]
    check("spearman met_count-met_site_count", coh["Met Count"].corr(coh["Met Site Count"], method="spearman"),
          p["spearman"], tol=1e-9)
    p = pairs[(pairs.feature_1 == "fraction_genome_altered") & (pairs.feature_2 == "msi_score")].iloc[0]
    fga = coh["Fraction Genome Altered"]
    check("spearman fga-msi_score", fga.corr(msi, method="spearman"), p["spearman"], tol=1e-9)
    check("pearson fga-msi_score", fga.corr(msi), p["pearson"], tol=1e-9)

    rare = pd.read_csv(tab / "A_data_tab05_rare_categories.csv").set_index("feature")
    for f, col in {"subtype": "Subtype", "cancer_type": "Cancer Type"}.items():
        share = coh[col].value_counts(normalize=True)
        check(f"rare levels {f}", (share < 0.01).sum(), rare.loc[f, "n_levels_below_1pct"])

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
