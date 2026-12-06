"""Central configuration: paths, seeds and every pre-specified choice.

Fixed before the main run (pre-registration); the analysis scripts read every choice from here.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "Data" / "msk_met_2021_clinical_data (1).tsv"
RAW_SHA256 = "c4ece63d499275d65b92102b0ee1eec8b9ccac2f63962bc53e0ee263063cc909"
PROCESSED_DIR = ROOT / "data_processed"
CLEAN_FILE = PROCESSED_DIR / "msk_met_clean.csv"
OUTER_FOLDS_FILE = PROCESSED_DIR / "outer_folds.csv"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
OUT_DATA = OUTPUTS / "00_data"
OUT_RQ1 = OUTPUTS / "01_rq1"
OUT_RQ1B = OUTPUTS / "02_rq1b"
OUT_RQ2 = OUTPUTS / "03_rq2"
OUT_RQ3 = OUTPUTS / "04_rq3"
OUT_METHODS = OUTPUTS / "05_methods"
OUTPUT_SUBFOLDERS = ("figures", "figure_data", "tables", "raw")

# ---------------------------------------------------------------- cleaning
ID_COL = "patient_id"
TARGET = "deceased"
GROUP_COL = "race_group"

COHORT_COL = "Metastatic patient"
STATUS_COL = "Overall Survival Status"
STATUS_DECEASED = "1:DECEASED"

# Dropped columns, by reason
DROP_LEAKAGE = ["Overall Survival (Months)", "Age at Death", "Age at Last Contact"]
DROP_IDENTIFIERS_CONSTANTS = ["Study ID", "Sample ID", "Number of Samples Per Patient", "Metastatic patient"]
DROP_REDUNDANT = [
    "FGA", "Cancer Type Detailed", "Oncotree Code", "Subtype Abbreviation",
    "Organ System", "Primary Tumor Site", "Age at Surgical Procedure", "Age at First Mets Dx",
]
DROP_TECHNICAL = ["Gene Panel", "Sample coverage", "Mutation Count"]

# Race Category -> race_group (not a model feature; stratification and RQ3)
RACE_MAP = {
    "White": "White",
    "Black or african american": "Black",
    "Asian-far east/indian subcont": "Asian",
}
RACE_OTHER = "Other/Unknown"  # every other value, including missing
RACE_GROUPS = ["White", "Black", "Asian", RACE_OTHER]

METASTATIC_SITE_PRIMARY = "Primary sample"  # structural missing value: the sample is the primary tumor

RENAME = {
    "Patient ID": ID_COL,
    "Age at Sequencing": "age_at_sequencing",
    "Sex": "sex",
    "Cancer Type": "cancer_type",
    "Subtype": "subtype",
    "Sample Type": "sample_type",
    "Tumor Purity": "tumor_purity",
    "Metastatic Site": "metastatic_site",
    "Met Count": "met_count",
    "Met Site Count": "met_site_count",
    "Fraction Genome Altered": "fraction_genome_altered",
    "TMB (nonsynonymous)": "tmb",
    "MSI Score": "msi_score",
    "MSI Type": "msi_type",
}
METS_PREFIX = "Distant Mets: "

# ---------------------------------------------------------------- feature groups
FEATURE_GROUPS = {
    "Demographic": ["age_at_sequencing", "sex"],
    "Clinical": ["cancer_type", "subtype", "sample_type", "tumor_purity", "metastatic_site"],
    # Metastatic: 21 mets_* flags (filled in by the cleaning script) + counts
    "Metastatic": ["met_count", "met_site_count"],
    "Genomic": ["fraction_genome_altered", "tmb", "msi_score", "msi_type"],
}
NUMERIC_FEATURES = [
    "age_at_sequencing", "tumor_purity", "met_count", "met_site_count",
    "fraction_genome_altered", "tmb", "msi_score",
]
CATEGORICAL_FEATURES = ["sex", "cancer_type", "subtype", "sample_type", "metastatic_site", "msi_type"]
N_FEATURES_EXPECTED = 34

# Expected counts after cleaning; checked by the cleaning script
EXPECTED = {
    "n_raw": 25775,
    "n_cohort": 21546,
    "n_excluded": 4229,
    "pct_deceased": 45.2,
    "metastatic_site_primary_recoded": 11741,
    "missing": {"age_at_sequencing": 235, "tumor_purity": 377, "msi_score": 3, "msi_type": 1, "sex": 1},
}

# ---------------------------------------------------------------- evaluation design
N_OUTER_FOLDS = 5
N_REPEATS = 10
N_INNER_FOLDS = 5
# One fixed seed per repeat; repeat r uses seed r, as in Lecture 2 cell 6 (`for seed in range(n_repeats)`)
OUTER_SEEDS = list(range(N_REPEATS))
# Outer folds: stratified on deceased x race_group (folds.py).
# Inner folds: stratified on deceased only (as in Lecture 1 cell 30, Lecture 2 cell 10),
# also for the cancer-specific models of RQ1b.

RANDOM_STATE = 42  # models and inner CV (L1 cell 31)

# ---------------------------------------------------------------- RQ1 models and grids
MODELS = ["LR", "RF", "XGBoost", "TabNet"]
MODEL_NAMES = {"LR": "Logistic Regression", "RF": "Random Forest", "XGBoost": "XGBoost", "TabNet": "TabNet"}
# Grids of the main run; RF max_depth leaves out the default None (unlimited depth)
GRIDS = {
    "LR": {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "RF": {"model__n_estimators": [50, 100, 200, 500], "model__max_depth": [5, 10]},   # 15 removed by the depth check (src/pilot/rf_depth_check.py)
    "XGBoost": {"model__n_estimators": [50, 100, 500, 2000],
                "model__learning_rate": [0.001, 0.01, 0.1, 0.3, 0.5],
                "model__max_depth": [1, 2, 3, 6, 9]},
    "TabNet": {"model__n_d": [2, 4, 8, 16], "model__lr": [0.01, 0.02, 0.04, 0.08]},   # n_a = n_d
}
# Grid values that deliberately leave out the library default (checked and logged by 02)
GRID_DEFAULT_EXCLUDED = {("RF", "model__max_depth"): "default None (unlimited depth) left out; "
                                                     "depth limited by the RF depth check"}
# Library defaults each grid must contain (checked against the installed packages with code)
GRID_DEFAULT_KEYS = {
    "LR": {"model__C": "C"},
    "RF": {"model__n_estimators": "n_estimators", "model__max_depth": "max_depth"},
    "XGBoost": {"model__n_estimators": "n_estimators", "model__learning_rate": "learning_rate",
                "model__max_depth": "max_depth"},
    "TabNet": {"model__n_d": "n_d", "model__lr": "lr"},
}
LR_MAX_ITER = 1000             # lbfgs iteration budget (default 100 does not converge)
TABNET_MAX_EPOCHS = 200       # upper bound only; early stopping ends training (package default 100)
TABNET_PATIENCE = 10           # package default
TABNET_ES_SIZE = 0.2           # early-stopping set: 20 % of the data being fitted, stratified on deceased
TUNING_SCORING = "roc_auc"     # one tuning metric (L1 cell 32, L2 cell 10)
PERM_REPEATS = 100             # permutation importance repeats (as in Lecture 3, cell 20)

RQ3_GROUPS = ["White", "Black", "Asian"]   # White = statistical reference, not a norm

# ---------------------------------------------------------------- statistics
ALPHA = 0.05
RQ1_METRICS = {"test_auc": "higher", "test_brier": "lower"}
# Holm families: RQ1 = 6 model pairs per metric; RQ1b = 5 cancer types per metric;
# RQ3 = 4 criteria (ROC-AUC, Brier, FNR, FPR) per comparison (Black - White, Asian - White).
HOLM_FAMILIES = {
    "RQ1": "6 model pairs, per metric (ROC-AUC; Brier)",
    "RQ1b": "5 cancer types, per metric (ROC-AUC; Brier)",
    "RQ3": "4 criteria (ROC-AUC, Brier, FNR, FPR), per comparison (Black - White; Asian - White)",
}

# ---------------------------------------------------------------- RQ1b
RQ1B_CANCER_TYPES = [
    "Non-Small Cell Lung Cancer",
    "Colorectal Cancer",
    "Breast Cancer",
    "Pancreatic Cancer",
    "Prostate Cancer",
]

# ---------------------------------------------------------------- figures
MODEL_COLOURS = {"LR": "#2a78d6", "RF": "#eb6834", "XGBoost": "#1baf7a", "TabNet": "#eda100", "grey": "#52514e"}
# Race groups and cancer types: own colours, never in one figure with the model colours.
# Colour-blind check (Machado simulation protan/deutan/tritan, OKLab): smallest pairwise delta E
# 8.9 within the groups and 11.7 within the cancer types (target >= 8); the two sets share no colour.
GROUP_COLOURS = {"White": "#56b4e9", "Black": "#6250d6", "Asian": "#c2185b", "Other/Unknown": "#8e3b8f"}
TYPE_COLOURS = {"Non-Small Cell Lung Cancer": "#1c3f8f", "Colorectal Cancer": "#9c5b2e",
                "Breast Cancer": "#0f7c86", "Pancreatic Cancer": "#b8860b", "Prostate Cancer": "#00a3b4"}
DATA_COLOUR = "#104281"        # single-series descriptive figures (histograms, boxplots)
DPI = 300
# Figures are drawn at their final size: the text width of the document, 355.5 pt = 4.94 in,
# base font 9 pt (Palatino, the document font). Included at 100 % width, all fonts stay >= 8 pt.
FIG_WIDTH_IN = 355.5 / 72
FONT_PT = 9
# Diverging map for correlations: blue <-> grey midpoint <-> red
DIVERGING = ("#104281", "#f0efec", "#b3261e")
