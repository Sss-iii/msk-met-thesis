"""All figures and display tables, drawn from saved results only.

Never computes results: it reads figure_data/ and tables/ CSVs written by the
analysis scripts. Display tables (`*_display.csv`) are rounded, English number format.

Run: python src/07_figures_tables.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

import config
import flowchart
import tabnet_diagram
import plot_style
from utils import setup_logging

LABELS = {
    "age_at_sequencing": "Age at sequencing (years)",
    "tumor_purity": "Tumor purity (%)",
    "met_count": "Metastasis count",
    "met_site_count": "Metastatic site count",
    "fraction_genome_altered": "Fraction genome altered",
    "tmb": "TMB (mutations/Mb)",
    "msi_score": "MSI score",
}
# mets_* flags: label = original raw column name after "Distant Mets: "
METS_LABELS = {
    "mets_adrenal_gland": "Adrenal gland", "mets_biliary_tract": "Biliary tract",
    "mets_bladder_ut": "Bladder/UT", "mets_bone": "Bone", "mets_bowel": "Bowel",
    "mets_breast": "Breast", "mets_cns_brain": "CNS/Brain", "mets_distant_ln": "Distant LN",
    "mets_female_genital": "Female genital", "mets_head_and_neck": "Head and neck",
    "mets_intra_abdominal": "Intra-abdominal", "mets_kidney": "Kidney", "mets_liver": "Liver",
    "mets_lung": "Lung", "mets_male_genital": "Male genital", "mets_mediastinum": "Mediastinum",
    "mets_ovary": "Ovary", "mets_pleura": "Pleura", "mets_pns": "PNS", "mets_skin": "Skin",
    "mets_unspecified": "Unspecified",
}
LABELS.update({k: f"Mets: {v}" for k, v in METS_LABELS.items()})
LABELS.update({"sex": "Sex", "cancer_type": "Cancer type", "subtype": "Subtype", "sample_type": "Sample type",
               "metastatic_site": "Metastatic site (sample)", "msi_type": "MSI type"})
SHORT_TYPE = {"Non-Small Cell Lung Cancer": "Non-small cell lung", "Colorectal Cancer": "Colorectal",
              "Breast Cancer": "Breast", "Pancreatic Cancer": "Pancreatic", "Prostate Cancer": "Prostate"}
LIGHT_GRID = "#e6ecf4"
GROUP_COLOURS = config.GROUP_COLOURS
TYPE_COLOURS = config.TYPE_COLOURS
DATA = config.DATA_COLOUR
REF = "black"                                           # reference lines (0, diagonal, cohort rate)


def tint(colour, t):
    """Mix a colour with white: t = 0 white, t = 1 the colour (sequential shading in one hue)."""
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - t * (1 - rgb))


def ramp(colour):
    return LinearSegmentedColormap.from_list("ramp", ["#ffffff", colour])


def stars(p):
    """Significance after Holm: * < 0.05, ** < 0.01, *** < 0.001."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < config.ALPHA else ""


def bold(text):
    return f"**{text}**"


# two-colour gradient for confusion matrices that does not start at white
CM_COLOURS = ("#d4e4f1", "#14466e")


def fmt_int(x):
    return f"{int(x):,}"


def fmt(x, d=1):
    return f"{x:,.{d}f}"


# ---------------------------------------------------------------- 00_data
def data_figures(log):
    base = config.OUT_DATA
    figd, figs, tab = base / "figure_data", base / "figures", base / "tables"

    # M_data_fig02: % deceased overall and by race group
    t = pd.read_csv(figd / "M_data_fig02_target_by_race.csv")
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, 2.2))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["pct_deceased"], color=[GROUP_COLOURS.get(g, DATA) for g in t["group"]], height=0.6)
    ax.set_yticks(y, [f"{g} (n = {fmt_int(n)})" for g, n in zip(t["group"], t["n"])])
    for yi, p in zip(y, t["pct_deceased"]):
        ax.text(p + 1, yi, f"{p:.1f}%", va="center", fontsize=config.FONT_PT - 0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Deceased at last follow-up (%)")
    plot_style.save(fig, figs / "M_data_fig02_target_by_race.png")

    # A_data_fig01: histograms, one panel per numeric feature (vertical)
    h = pd.read_csv(figd / "A_data_fig01_histograms.csv")
    feats = list(dict.fromkeys(h["feature"]))
    fig, axes = plt.subplots(len(feats), 1, figsize=(config.FIG_WIDTH_IN, 1.05 * len(feats)))   # fits the text height
    for ax, f in zip(axes, feats):
        d = h[h["feature"] == f]
        ax.bar(d["bin_left"], d["count"], width=d["bin_right"] - d["bin_left"], align="edge",
               color=DATA, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(LABELS[f])
        ax.set_ylabel("Patients")
    fig.tight_layout(h_pad=0.8)
    plot_style.save(fig, figs / "A_data_fig01_histograms.png")

    # A_data_fig02: boxplots from saved statistics, one panel per feature (vertical)
    b = pd.read_csv(figd / "A_data_fig02_boxplots.csv")
    out = pd.read_csv(figd / "A_data_fig02_boxplots_outliers.csv")
    fig, axes = plt.subplots(len(b), 1, figsize=(config.FIG_WIDTH_IN, 0.85 * len(b)))
    for ax, (_, r) in zip(axes, b.iterrows()):
        stats = [{"med": r["median"], "q1": r["q1"], "q3": r["q3"], "whislo": r["whisker_low"],
                  "whishi": r["whisker_high"], "fliers": out.loc[out["feature"] == r["feature"], "value"].values}]
        ax.bxp(stats, vert=False, widths=0.5, patch_artist=True,
               boxprops={"facecolor": tint(DATA, 0.25), "edgecolor": DATA, "linewidth": 0.8},
               medianprops={"color": "black", "linewidth": 1.2},
               whiskerprops={"color": DATA, "linewidth": 0.8}, capprops={"color": DATA, "linewidth": 0.8},
               flierprops={"marker": "o", "markersize": 2, "markerfacecolor": DATA,
                           "markeredgecolor": "none", "alpha": 0.4})
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(f"{LABELS[r['feature']]}  [{fmt_int(r['n_outliers'])} outliers]")
    fig.tight_layout(h_pad=0.6)
    plot_style.save(fig, figs / "A_data_fig02_boxplots.png")

    # A_data_fig03: Spearman heatmap
    c = pd.read_csv(figd / "A_data_fig03_spearman.csv", index_col=0)
    cmap = LinearSegmentedColormap.from_list("div", config.DIVERGING)
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, config.FIG_WIDTH_IN * 0.92))
    im = ax.imshow(c.values, cmap=cmap, vmin=-1, vmax=1)
    names = [LABELS[n] for n in c.columns]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=config.FONT_PT - 1)
    ax.set_yticks(range(len(names)), names, fontsize=config.FONT_PT - 1)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Spearman correlation")
    cb.outline.set_visible(False)
    plot_style.save(fig, figs / "A_data_fig03_spearman.png")

    # Display tables

    d = pd.read_csv(tab / "M_data_tab01_dataset.csv")
    pd.DataFrame({"Feature group": d["group"], "Features": d["n_features"],
                  "Numeric": d["n_numeric"], "Binary": d["n_binary"], "Categorical": d["n_categorical"],
                  "With missing values": d["features_with_missing"]}
                 ).to_csv(tab / "M_data_tab01_dataset_display.csv", index=False)

    n = pd.read_csv(tab / "A_data_tab03_numeric_summary.csv")
    pd.DataFrame({"Feature": n["feature"].map(LABELS), "n": n["count"].map(fmt_int),
                  "Median": n["50%"].map(lambda v: fmt(v, 2)),
                  "IQR": [f"{fmt(a, 2)}-{fmt(b, 2)}" for a, b in zip(n["25%"], n["75%"])],
                  "Min": n["min"].map(lambda v: fmt(v, 2)), "Max": n["max"].map(lambda v: fmt(v, 2)),
                  "Skewness": n["skewness"].map(lambda v: fmt(v, 2)),
                  "% outside 1.5 IQR": n["pct_outside_1_5_iqr"].map(fmt)}
                 ).to_csv(tab / "A_data_tab03_numeric_summary_display.csv", index=False)

    m = pd.read_csv(tab / "A_data_tab02_missingness.csv")
    disp = {"Feature": m["feature"], "All": [f"{fmt_int(a)} ({fmt(b, 2)}%)" for a, b in
                                            zip(m["n_missing_all"], m["pct_missing_all"])]}
    for g in config.RACE_GROUPS:
        disp[g] = [f"{fmt_int(a)} ({fmt(b, 2)}%)" for a, b in zip(m[f"n_missing_{g}"], m[f"pct_missing_{g}"])]
    pd.DataFrame(disp).to_csv(tab / "A_data_tab02_missingness_display.csv", index=False)

    r = pd.read_csv(tab / "A_data_tab05_rare_categories.csv")
    pd.DataFrame({"Feature": r["feature"], "Levels": r["n_levels"],
                  "Levels < 1%": r["n_levels_below_1pct"],
                  "% rows in levels < 1%": r["pct_rows_in_rare_levels"].map(fmt)}
                 ).to_csv(tab / "A_data_tab05_rare_categories_display.csv", index=False)

    p = pd.read_csv(tab / "A_data_tab04_correlation_pairs.csv")
    pd.DataFrame({"Feature 1": p["feature_1"].map(LABELS), "Feature 2": p["feature_2"].map(LABELS),
                  "Spearman": p["spearman"].map(lambda v: fmt(v, 2)),
                  "Pearson": p["pearson"].map(lambda v: fmt(v, 2))}
                 ).to_csv(tab / "A_data_tab04_correlation_pairs_display.csv", index=False)
    log.info("00_data figures and display tables written")


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- 01_rq1
def rq1_figures(log):
    base = config.OUT_RQ1
    figd, figs, tab, raw = base / "figure_data", base / "figures", base / "tables", base / "raw"
    models = config.MODELS
    colours = [config.MODEL_COLOURS[m] for m in models]

    # R_rq1_fig01: one box + one dot per outer fold, per model; vertical panels ROC-AUC, Brier
    s = pd.read_csv(figd / "R_rq1_fig01_fold_scores.csv")
    pw = pd.read_csv(tab / "A_rq1_tab02_pairwise_tests.csv")
    rng = np.random.default_rng(0)                       # horizontal jitter of the dots only
    panels = [("test_auc", "ROC-AUC (higher is better)"), ("test_brier", "Brier score (lower is better)")]
    fig, axes = plt.subplots(2, 1, figsize=(config.FIG_WIDTH_IN, 5.6))
    for ax, (metric, label) in zip(axes, panels):
        data = [s.loc[s["model"] == m, metric].values for m in models]
        ax.boxplot(data, positions=range(len(models)), widths=0.5, showfliers=False,
                   medianprops={"color": "black", "linewidth": 1.2},
                   boxprops={"color": "black", "linewidth": 0.8},
                   whiskerprops={"color": "black", "linewidth": 0.8}, capprops={"color": "black", "linewidth": 0.8})
        for i, (d, c) in enumerate(zip(data, colours)):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=9, color=c, alpha=0.75,
                       edgecolors="white", linewidths=0.3, zorder=3)
        # mean over the 50 folds as a diamond (the box line is the median)
        ax.scatter(range(len(models)), [np.mean(d) for d in data], marker="D", s=26, color="white",
                   edgecolors="black", linewidths=1.0, zorder=4)
        # brackets for the significant pairs (Holm, 6 pairs per metric); exact values in the appendix table
        top, span = max(np.max(d) for d in data), max(np.max(d) for d in data) - min(np.min(d) for d in data)
        sig = pw[(pw["metric"] == metric) & pw["significant"]].copy()
        sig["i"] = sig["model_1"].map(models.index)
        sig["j"] = sig["model_2"].map(models.index)
        sig["w"] = (sig["j"] - sig["i"]).abs()
        for k, (_, r) in enumerate(sig.sort_values(["w", "i"]).iterrows()):
            y = top + span * (0.07 + 0.11 * k)
            h = span * 0.025
            a, b = sorted((r["i"], r["j"]))
            ax.plot([a, a, b, b], [y, y + h, y + h, y], color="black", linewidth=0.7)
            ax.text((a + b) / 2, y + h, stars(r["p_holm"]), ha="center", va="bottom", fontsize=config.FONT_PT)
        ax.set_ylim(top=top + span * (0.07 + 0.11 * len(sig) + 0.06))
        ax.set_xticks(range(len(models)), [config.MODEL_NAMES[m] for m in models])
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color=LIGHT_GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor="black",
                          markersize=5, label="Mean"),
               plt.Line2D([], [], color="black", linewidth=1.2, label="Median (box line)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0),
               fontsize=config.FONT_PT - 0.5)
    fig.tight_layout(h_pad=1.2, rect=(0, 0, 1, 0.96))
    plot_style.save(fig, figs / "R_rq1_fig01_fold_scores.png")

    # R_rq1_fig02: calibration curves (10 quantile bins, averaged over the 10 repeats)
    cal = pd.read_csv(figd / "R_rq1_fig02_calibration.csv")
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, 0.85 * config.FIG_WIDTH_IN))
    ax.plot([0, 1], [0, 1], linestyle="--", color=REF, linewidth=0.8, label="Perfect calibration")
    for m, c in zip(models, colours):
        d = cal[cal["model"] == m]
        ax.plot(d["mean_predicted"], d["fraction_deceased"], marker="o", markersize=3.5,
                linewidth=1.2, color=c, label=config.MODEL_NAMES[m])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability of death")
    ax.set_ylabel("Observed fraction deceased")
    ax.legend(frameon=False, loc="upper left")
    plot_style.save(fig, figs / "R_rq1_fig02_calibration.png")

    # R_rq1_tab01 (test metrics) and A_rq1_tab03 (train / validation / test): mean ± SD; bold = best
    # value per validation or test column among the four models (train columns not marked: higher is not better there)
    summ = pd.read_csv(raw / "summary_rq1.csv", index_col="model")
    best = {"val_auc": summ.loc[models, "val_auc_mean"].idxmax(), "test_auc": summ.loc[models, "test_auc_mean"].idxmax(),
            "test_brier": summ.loc[models, "test_brier_mean"].idxmin()}

    def cell(model, metric):
        mean, sd = summ.loc[model, f"{metric}_mean"], summ.loc[model, f"{metric}_std"]
        if pd.isna(mean):
            return "-"
        text = f"{mean:.3f} ± {sd:.3f}"
        return bold(text) if best.get(metric) == model else text

    # main table: the three test metrics (ROC-AUC, Brier, calibration); the largest calibration
    # deviation over the ten groups is computed from the calibration figure data (R_rq1_fig02)
    dev = (cal["mean_predicted"] - cal["fraction_deceased"]).abs().groupby(cal["model"]).max()
    best_dev = dev.reindex(models).idxmin()
    rows, rows_app = [], []
    for m in models + ["Naive"]:
        name = config.MODEL_NAMES.get(m, "Naive baseline (base rate)")
        d = "-" if m not in models else (bold(f"{dev[m]:.3f}") if m == best_dev else f"{dev[m]:.3f}")
        rows.append({"Model": name, "Test ROC-AUC": cell(m, "test_auc"), "Test Brier score": cell(m, "test_brier"),
                     "Largest calibration deviation": d})
        rows_app.append({"Model": name, "Train ROC-AUC": cell(m, "train_auc"), "Validation ROC-AUC": cell(m, "val_auc"),
                         "Test ROC-AUC": cell(m, "test_auc"), "Train Brier": cell(m, "train_brier"),
                         "Test Brier": cell(m, "test_brier")})
    pd.DataFrame(rows).to_csv(tab / "R_rq1_tab01_performance_display.csv", index=False)
    # appendix (overfitting check): training, validation and test side by side
    pd.DataFrame(rows_app).to_csv(tab / "A_rq1_tab03_train_validation_test_display.csv", index=False)

    # A_rq1_tab02: all pairwise corrected t-tests
    pw = pd.read_csv(tab / "A_rq1_tab02_pairwise_tests.csv")
    metric_name = {"test_auc": "ROC-AUC", "test_brier": "Brier"}
    pd.DataFrame({"Metric": pw["metric"].map(metric_name),
                  "Comparison": [f"{a} - {b}" for a, b in zip(pw["model_1"], pw["model_2"])],   # short names fit the page
                  "Mean difference [95% CI]": [f"{v:.4f} [{lo:.4f}, {hi:.4f}]{stars(ph)}" for v, lo, hi, ph in
                                               zip(pw["mean_diff"], pw["ci_low"], pw["ci_high"], pw["p_holm"])],
                  "t (df = 49)": pw["t"].map(lambda v: f"{v:.2f}"),
                  "p": pw["p"].map(fmt_p), "p (Holm)": pw["p_holm"].map(fmt_p),
                  "Better model": pw["better_model"].map(lambda v: v if v in config.MODELS else "n.s.")}
                 ).to_csv(tab / "A_rq1_tab02_pairwise_tests_display.csv", index=False)

    # R_rq1_fig04: the same pairwise differences as a figure, in the style of the RQ1b and RQ3
    # interval figures; a row holds two models, so one neutral colour (config grey) for all rows
    fd = pw[["metric", "model_1", "model_2", "mean_diff", "ci_low", "ci_high", "p_holm", "significant"]].copy()
    fd.insert(1, "comparison", [f"{a} − {b}" for a, b in zip(fd["model_1"], fd["model_2"])])
    fd.to_csv(figd / "R_rq1_fig04_pairwise_differences.csv", index=False)
    panels = [("test_auc", "Difference in ROC-AUC (positive = first model better)"),
              ("test_brier", "Difference in Brier score (negative = first model better)")]
    fig, axes = plt.subplots(2, 1, figsize=(config.FIG_WIDTH_IN, 4.8))
    for ax, (metric, label) in zip(axes, panels):
        q = fd[fd["metric"] == metric]
        interval_panel(ax, list(q["comparison"]), q["mean_diff"], q["ci_low"], q["ci_high"],
                       q["significant"].astype(bool), [config.MODEL_COLOURS["grey"]] * len(q), label)
    significance_legend(fig)
    fig.tight_layout(h_pad=1.4, rect=(0, 0, 1, 0.95))
    plot_style.save(fig, figs / "R_rq1_fig04_pairwise_differences.png")
    log.info("01_rq1 figures and display tables written")


def significance_legend(fig):
    """Legend above the panels: marker fill = significance after Holm; line = 95 % CI."""
    handles = [plt.Line2D([], [], marker="o", linestyle="none", color="black", markersize=5.5, label="Significant (Holm)"),
               plt.Line2D([], [], marker="o", linestyle="none", color="black", markerfacecolor="white",
                          markeredgewidth=1.2, markersize=5.5, label="Not significant"),
               plt.Line2D([], [], color="black", linewidth=1.6, label="95% CI")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0),
               fontsize=config.FONT_PT - 0.5, handletextpad=0.4, columnspacing=1.4)


def interval_panel(ax, labels, mean, lo, hi, significant, colours, xlabel):
    """Mean difference with 95 % CI per row; filled marker = significant after Holm, open = not.
    colours: one colour per row (cancer type or race group)."""
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=REF, linewidth=0.8, linestyle="--", zorder=1)
    for yi, m, a, b, s, c in zip(y, mean, lo, hi, significant, colours):
        ax.hlines(yi, a, b, color=c, linewidth=1.6, zorder=2)
        ax.plot(m, yi, marker="o", markersize=5.5, zorder=3, color=c,
                markerfacecolor=c if s else "white", markeredgewidth=1.2)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.grid(True, color=LIGHT_GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def mean_sd(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def diff_ci(m, lo, hi, d=4, scale=1):
    return f"{m * scale:+.{d}f} [{lo * scale:+.{d}f}, {hi * scale:+.{d}f}]"


# ---------------------------------------------------------------- 02_rq1b
def rq1b_figures(log):
    base = config.OUT_RQ1B
    figd, figs, tab, raw = base / "figure_data", base / "figures", base / "tables", base / "raw"
    d = pd.read_csv(figd / "R_rq1b_fig01_cancer_types.csv")
    types = config.RQ1B_CANCER_TYPES

    # R_rq1b_fig01: cancer-specific minus pan-cancer, mean difference with 95 % CI per type
    panels = [("auc", "Difference in ROC-AUC (positive = cancer-specific better)"),
              ("brier", "Difference in Brier score (negative = cancer-specific better)")]
    fig, axes = plt.subplots(2, 1, figsize=(config.FIG_WIDTH_IN, 4.4))
    for ax, (metric, label) in zip(axes, panels):
        q = d[d["metric"] == metric].set_index("cancer_type").loc[types]
        sig = q["significant"].astype(bool)
        interval_panel(ax, [SHORT_TYPE[t] for t in types], q["mean_diff"], q["ci_low"], q["ci_high"],
                       sig, [TYPE_COLOURS[t] for t in types], label)        # one colour per cancer type
    significance_legend(fig)
    fig.tight_layout(h_pad=1.4, rect=(0, 0, 1, 0.95))
    plot_style.save(fig, figs / "R_rq1b_fig01_cancer_types.png")

    # R_rq1b_tab01: one row per type, ROC-AUC and Brier side by side; bold = better approach per
    # metric; stars on the Holm p-value (5 types per metric). Differences with 95 % CI are in R_rq1b_fig01.
    summ = pd.read_csv(raw / "summary_rq1b.csv", index_col="cancer_type")
    rows = []
    for t in types:
        row = {"Cancer type": SHORT_TYPE[t], "Patients": fmt_int(summ.loc[t, "n_cohort"]),
               "% deceased": fmt(summ.loc[t, "pct_deceased_cohort"])}
        for metric, name in (("auc", "ROC-AUC"), ("brier", "Brier score")):
            r = d[(d["metric"] == metric) & (d["cancer_type"] == t)].iloc[0]
            pan, spec = f"{r['mean_pan']:.3f}", f"{r['mean_specific']:.3f}"
            spec_better = r["mean_specific"] > r["mean_pan"] if metric == "auc" else r["mean_specific"] < r["mean_pan"]
            tie = pan == spec                                  # equal after rounding: both bold
            row[f"{name} | Pan-cancer"] = bold(pan) if tie or not spec_better else pan
            row[f"{name} | Cancer-specific"] = bold(spec) if tie or spec_better else spec
            row[f"{name} | p (Holm)"] = fmt_p(r["p_holm"]) + stars(r["p_holm"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(tab / "R_rq1b_tab01_comparison_display.csv", index=False)

    # A_rq1b_tab01: overfitting of the cancer-specific models
    pd.DataFrame({"Cancer type": [SHORT_TYPE[t] for t in types],
                  "Training patients per fold": [fmt(summ.loc[t, "n_train_mean"]) for t in types],
                  "Train ROC-AUC": [f"{summ.loc[t, 'train_auc_specific_mean']:.3f}" for t in types],
                  "Validation ROC-AUC": [f"{summ.loc[t, 'val_auc_specific_mean']:.3f}" for t in types],
                  "Gap": [f"{summ.loc[t, 'gap_train_val_specific_mean']:.3f}" for t in types],
                  "Folds with gap > 0.10": [f"{int(summ.loc[t, 'n_folds_gap_above_0_10'])} of 50" for t in types]}
                 ).to_csv(tab / "A_rq1b_tab01_overfitting_display.csv", index=False)
    log.info("02_rq1b figures and display tables written")


# ---------------------------------------------------------------- 03_rq2
def rq2_figures(log):
    base = config.OUT_RQ2
    figd, figs, tab = base / "figure_data", base / "figures", base / "tables"
    imp = pd.read_csv(figd / "R_rq2_fig01_permutation.csv")
    top = 10

    # R_rq2_fig01: top 10 features per model, mean drop in accuracy ± SD over the 50 folds
    fig, axes = plt.subplots(len(config.MODELS), 1, figsize=(config.FIG_WIDTH_IN, 7.0), sharex=True)   # fits the text height with caption
    for ax, m in zip(axes, config.MODELS):
        q = imp[imp["model"] == m].sort_values("rank").head(top)
        y = np.arange(len(q))[::-1]
        ax.barh(y, q["importance_mean"], height=0.62, color=config.MODEL_COLOURS[m])
        ax.errorbar(q["importance_mean"], y, xerr=q["importance_sd_folds"], fmt="none",
                    ecolor="black", elinewidth=0.6, capsize=1.5)
        ax.set_yticks(y, [LABELS[f] for f in q["feature"]])
        ax.set_title(config.MODEL_NAMES[m], loc="left")
        ax.axvline(0, color=REF, linewidth=0.6)
        ax.xaxis.grid(True, color=LIGHT_GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Drop in test accuracy when the feature is permuted")
    fig.tight_layout(h_pad=0.9)
    plot_style.save(fig, figs / "R_rq2_fig01_permutation.png")

    # A_rq2_tab01: all 34 features x 4 models, mean ± SD (rank); rows ordered by mean rank
    wide = {"Feature": []}
    order = imp.groupby("feature")["rank"].mean().sort_values().index
    for f in order:
        wide["Feature"].append(LABELS[f])
    for m in config.MODELS:
        q = imp[imp["model"] == m].set_index("feature")
        cells = [f"{q.loc[f, 'importance_mean']:.4f} ± {q.loc[f, 'importance_sd_folds']:.4f} ({int(q.loc[f, 'rank'])})"
                 for f in order]
        wide[config.MODEL_NAMES[m]] = [bold(c) if int(q.loc[f, "rank"]) == 1 else c for c, f in zip(cells, order)]
    pd.DataFrame(wide).to_csv(tab / "A_rq2_tab01_importance_display.csv", index=False)

    acc = pd.read_csv(tab / "A_rq2_tab02_baseline_accuracy.csv")
    pd.DataFrame({"Model": acc["model"].map(config.MODEL_NAMES),
                  "Test accuracy (threshold 0.5)": [bold(mean_sd(a, b)) if a == acc["mean"].max() else mean_sd(a, b)
                                                    for a, b in zip(acc["mean"], acc["std"])]}
                 ).to_csv(tab / "A_rq2_tab02_baseline_accuracy_display.csv", index=False)
    log.info("03_rq2 figures and display tables written")


# ---------------------------------------------------------------- 04_rq3
CRITERIA = [("auc", "ROC-AUC (negative = worse for the group)", 1, 3),
            ("brier", "Brier score (positive = worse for the group)", 1, 3),
            ("fnr", "False negative rate, percentage points (positive = worse)", 100, 1),
            ("fpr", "False positive rate, percentage points (positive = worse)", 100, 1)]
THRESHOLDS = {"base_rate": "training-fold base rate", "0.5": "0.5"}


def rq3_figures(log):
    base = config.OUT_RQ3
    figd, figs, tab = base / "figure_data", base / "figures", base / "tables"
    comps = ["Black - White", "Asian - White"]

    # confusion matrices normalised by the true label, main threshold (R_rq3_fig02)
    cm = pd.read_csv(figd / "R_rq3_fig02_confusion_matrices.csv", dtype={"threshold": str})
    for thr, name in (("base_rate", "R_rq3_fig02_confusion_matrices"),):
        fig, axes = plt.subplots(len(config.RQ3_GROUPS), 1, figsize=(config.FIG_WIDTH_IN * 0.62, 6.0))
        for ax, g in zip(axes, config.RQ3_GROUPS):
            r = cm[(cm["threshold"] == thr) & (cm["group"] == g)].iloc[0]
            mat = np.array([[r["tnr"], r["fpr"]], [r["fnr"], r["tpr"]]])
            ax.imshow(mat, cmap=LinearSegmentedColormap.from_list("cm", CM_COLOURS), vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(mat):                 # rows sum to 100 % (normalized per true label)
                ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center",
                        color="white" if v > 0.5 else "black", fontsize=config.FONT_PT)
            ax.set_xticks([0, 1], ["Alive", "Deceased"])
            ax.set_yticks([0, 1], ["Alive", "Deceased"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Observed")
            ax.set_title(g, loc="left")
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
        fig.tight_layout(h_pad=1.0)
        plot_style.save(fig, figs / f"{name}.png")

    # A_rq3_fig01: calibration per group (10 quantile bins per repeat; mean ± SD over the 10 repeats)
    cal = pd.read_csv(figd / "A_rq3_fig01_calibration_by_group.csv", header=[0, 1])
    cal.columns = ["group", "bin", "mp", "mp_sd", "fp", "fp_sd"]
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, 0.85 * config.FIG_WIDTH_IN))
    ax.plot([0, 1], [0, 1], linestyle="--", color=REF, linewidth=0.8, label="Perfect calibration")
    for g, marker in zip(config.RQ3_GROUPS, ("o", "s", "^")):         # shape as a second cue next to colour
        q = cal[cal["group"] == g]
        ax.errorbar(q["mp"], q["fp"], yerr=q["fp_sd"], marker=marker, markersize=3.8, linewidth=1.2,
                    color=GROUP_COLOURS[g], elinewidth=0.6, capsize=1.5, label=g)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability of death")
    ax.set_ylabel("Observed fraction deceased")
    ax.legend(frameon=False, loc="upper left")
    plot_style.save(fig, figs / "A_rq3_fig01_calibration_by_group.png")

    # R_rq3_tab01: metrics per group (main threshold); ROC-AUC and Brier do not depend on the threshold
    gm = pd.read_csv(tab / "R_rq3_tab01_group_metrics.csv", dtype={"threshold": str})
    rows = []
    for thr in THRESHOLDS:
        for g in config.RQ3_GROUPS:
            r = gm[(gm["threshold"] == thr) & (gm["group"] == g)].iloc[0]
            rows.append({"Threshold": THRESHOLDS[thr], "Group": g, "Patients per test fold": fmt(r["n_mean"]),
                         "ROC-AUC": mean_sd(r["auc_mean"], r["auc_std"]),
                         "Brier": mean_sd(r["brier_mean"], r["brier_std"]),
                         "FNR (%)": mean_sd(100 * r["fnr_mean"], 100 * r["fnr_std"], 1),
                         "FPR (%)": mean_sd(100 * r["fpr_mean"], 100 * r["fpr_std"], 1)})
    out = pd.DataFrame(rows)
    for thr in THRESHOLDS.values():                       # bold = best group per column
        sel = out["Threshold"] == thr
        for col, better in (("ROC-AUC", max), ("Brier", min), ("FNR (%)", min), ("FPR (%)", min)):
            vals = out.loc[sel, col].map(lambda c: float(c.split(" ±")[0]))
            out.loc[vals.index[vals == better(vals)], col] = out.loc[vals.index[vals == better(vals)], col].map(bold)
    out[out["Threshold"] == THRESHOLDS["base_rate"]].drop(columns="Threshold").to_csv(
        tab / "R_rq3_tab01_group_metrics_display.csv", index=False)

    # gap tests: R_rq3_tab02 (main threshold), A_rq3_tab02 (0.5); stars = significant after Holm
    tests = pd.read_csv(tab / "R_rq3_tab02_gap_tests.csv", dtype={"threshold": str})
    for thr, name in (("base_rate", "R_rq3_tab02_gap_tests_display"), ("0.5", "A_rq3_tab02_gap_tests_threshold_05_display")):
        rows = []
        for comp in comps:
            for crit, label, scale, dec in CRITERIA:
                r = tests[(tests["threshold"] == thr) & (tests["comparison"] == comp) & (tests["criterion"] == crit)].iloc[0]
                gap = diff_ci(r["mean_diff"], r["ci_low"], r["ci_high"], dec + (1 if scale == 1 else 0), scale)
                rows.append({"Comparison": comp, "Criterion": label.split(" (")[0].split(",")[0],
                             "Unit": "percentage points" if scale == 100 else "",
                             "Gap [95% CI]": gap + stars(r["p_holm"]),
                             "t (df = 49)": f"{r['t']:.2f}", "p": fmt_p(r["p"]), "p (Holm)": fmt_p(r["p_holm"])})
        pd.DataFrame(rows).to_csv(tab / f"{name}.csv", index=False)
    log.info("04_rq3 figures and display tables written")


# ---------------------------------------------------------------- RQ3 for all four models (08_rq3_all_models.py)
def rq3_all_models_figures(log):
    base = config.OUT_RQ3
    f = base / "tables" / "A_rq3_tab03_gap_tests_all_models.csv"
    if not f.exists():
        log.info("RQ3 all-models tests not found; run 08_rq3_all_models.py")
        return
    tests = pd.read_csv(f, dtype={"threshold": str})
    tb = tests[tests["threshold"] == "base_rate"]
    tb.to_csv(base / "figure_data" / "R_rq3_fig03_gaps_all_models.csv", index=False)
    comps = ["Black - White", "Asian - White"]
    rows = [(m, c) for m in config.MODELS for c in comps]
    labels = [f"{m}: {c.split(' - ')[0]}" for m, c in rows]
    fig, axes = plt.subplots(len(CRITERIA), 1, figsize=(config.FIG_WIDTH_IN, 7.2))   # fits the text height with caption
    for ax, (crit, label, scale, _) in zip(axes, CRITERIA):
        q = tb[tb["criterion"] == crit].set_index(["model", "comparison"]).loc[rows]
        interval_panel(ax, labels, scale * q["mean_diff"], scale * q["ci_low"], scale * q["ci_high"],
                       q["significant"].astype(bool), [config.MODEL_COLOURS[m] for m, _ in rows], label)
    significance_legend(fig)
    fig.tight_layout(h_pad=1.0, rect=(0, 0, 1, 0.97))
    plot_style.save(fig, base / "figures" / "R_rq3_fig03_gaps_all_models.png")

    out = []
    for m in config.MODELS:
        for comp in comps:
            for crit, label, scale, dec in CRITERIA:
                r = tb[(tb["model"] == m) & (tb["comparison"] == comp) & (tb["criterion"] == crit)].iloc[0]
                out.append({"Model": config.MODEL_NAMES[m], "Comparison": comp,
                            "Criterion": label.split(" (")[0].split(",")[0],
                            "Gap [95% CI]": diff_ci(r["mean_diff"], r["ci_low"], r["ci_high"],
                                                    dec + (1 if scale == 1 else 0), scale) + stars(r["p_holm"]),
                            "p (Holm)": fmt_p(r["p_holm"])})
    pd.DataFrame(out).to_csv(base / "tables" / "A_rq3_tab03_gap_tests_all_models_display.csv", index=False)
    log.info("RQ3 all-models figure and display table written")


# ---------------------------------------------------------------- extra visuals
def extra_figures(log):
    import re

    # M_data_fig03: the five RQ1b cancer types: patients and % deceased (context for RQ1b)
    s1b = pd.read_csv(config.OUT_RQ1B / "raw" / "summary_rq1b.csv", index_col="cancer_type").loc[config.RQ1B_CANCER_TYPES]
    cohort = pd.read_csv(config.OUT_DATA / "figure_data" / "M_data_fig02_target_by_race.csv").set_index("group")
    d = pd.DataFrame({"cancer_type": s1b.index, "n": s1b["n_cohort"].values,
                      "pct_deceased": s1b["pct_deceased_cohort"].values})
    d.to_csv(config.OUT_DATA / "figure_data" / "M_data_fig03_cancer_types.csv", index=False)
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, 2.1))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["pct_deceased"], color=[TYPE_COLOURS[t] for t in d["cancer_type"]], height=0.6)
    ax.axvline(cohort.loc["All", "pct_deceased"], color=REF, linestyle="--", linewidth=0.8)
    ax.text(cohort.loc["All", "pct_deceased"] + 1, len(d) - 0.45, f"All patients (n = {fmt_int(cohort.loc['All', 'n'])}): {cohort.loc['All', 'pct_deceased']:.1f}%",
            fontsize=config.FONT_PT - 0.5, va="bottom")
    for yi, p in zip(y, d["pct_deceased"]):
        ax.text(p + 1, yi, f"{p:.1f}%", va="center", fontsize=config.FONT_PT - 0.5)
    ax.set_yticks(y, [f"{SHORT_TYPE[t]} (n = {fmt_int(n)})" for t, n in zip(d["cancer_type"], d["n"])])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(d) + 0.2)
    ax.set_xlabel("Deceased at last follow-up (%)")
    plot_style.save(fig, config.OUT_DATA / "figures" / "M_data_fig03_cancer_types.png")

    # R_rq2_fig02: rank of each feature per model (features in the top 10 of at least one model)
    imp = pd.read_csv(config.OUT_RQ2 / "figure_data" / "R_rq2_fig01_permutation.csv")
    ranks = imp.pivot(index="feature", columns="model", values="rank")[config.MODELS]
    ranks = ranks[(ranks <= 10).any(axis=1)]
    ranks = ranks.loc[ranks.mean(axis=1).sort_values().index]
    ranks.to_csv(config.OUT_RQ2 / "figure_data" / "R_rq2_fig02_rank_heatmap.csv")
    fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_IN, 0.26 * len(ranks) + 0.8))
    shade = (1 - (ranks.clip(upper=20) - 1) / 19).values                # rank 1 = darkest, rank >= 20 = white
    rgb = np.array([[tint(config.MODEL_COLOURS[m], 0.9 * shade[i, j]) for j, m in enumerate(config.MODELS)]
                    for i in range(len(ranks))])                         # each column in its model colour
    ax.imshow(rgb, aspect="auto")
    for (i, j), v in np.ndenumerate(ranks.values):
        ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=config.FONT_PT - 0.5,
                fontweight="bold" if v <= 3 else "normal")
    ax.set_xticks(range(len(config.MODELS)), [config.MODEL_NAMES[m].replace(" ", "\n") for m in config.MODELS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ranks)), [LABELS[f] for f in ranks.index])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    plot_style.save(fig, config.OUT_RQ2 / "figures" / "R_rq2_fig02_rank_heatmap.png")

    # A_methods_tab04: run time per step and model, read from the run logs
    import os
    import platform
    rec = []
    for step, logname in (("RQ1 nested CV (02)", "run_02_rq1_main.log"), ("RQ2 permutation importance (04)", "run_04_rq2.log")):
        for line in (config.LOGS / logname).read_text(encoding="utf8").splitlines():
            hit = re.search(r"INFO (\w+) done in ([\d.]+) min", line)
            if hit and hit.group(1) in config.MODELS:
                rec.append({"Step": step, "Model": config.MODEL_NAMES[hit.group(1)], "minutes": float(hit.group(2))})
    stamps = re.findall(r"\((\d+\.\d) min elapsed\)", (config.LOGS / "run_03_rq1b.log").read_text(encoding="utf8"))
    rec.append({"Step": "RQ1b cancer-specific models (03)", "Model": "XGBoost (5 types)", "minutes": float(stamps[-1])})
    rt = pd.DataFrame(rec)
    rt["Minutes"] = rt["minutes"].map(lambda v: fmt(v))
    rt["Hours"] = rt["minutes"].map(lambda v: fmt(v / 60, 2))
    rt.drop(columns="minutes").to_csv(config.OUT_METHODS / "tables" / "A_methods_tab04_runtime_display.csv", index=False)
    pd.DataFrame([{"Processor": platform.processor(), "Logical CPUs": os.cpu_count(), "OS": platform.platform()}]
                 ).to_csv(config.OUT_METHODS / "tables" / "A_methods_tab04_runtime_hardware.csv", index=False)
    log.info("extra figures and run-time table written")


# ---------------------------------------------------------------- 05_methods
def methods_tables(log):
    import json
    from importlib.metadata import version
    import platform
    purpose = {"numpy": "Arrays", "pandas": "Data handling", "scipy": "t distribution (corrected t-test)",
               "scikit-learn": "Pipelines, cross-validation, LR, RF, metrics, permutation importance",
               "xgboost": "XGBoost", "torch": "Back end of TabNet", "pytorch-tabnet": "TabNet",
               "matplotlib": "Figures", "joblib": "Saving fitted models"}
    rows = [{"Library": "Python", "Version": platform.python_version(), "Used for": "All code"}]
    rows += [{"Library": p, "Version": version(p), "Used for": u} for p, u in purpose.items()]
    # versions are quoted in the text; no display table
    pd.DataFrame(rows).to_csv(config.OUT_METHODS / "tables" / "A_methods_tab03_libraries.csv", index=False)
    log.info("05_methods library versions written")

    # M_methods_tab01: grid per tuned hyperparameter and the values chosen in the 50 outer folds
    hp = pd.read_csv(config.OUT_RQ1 / "raw" / "hyperparameters_rq1.csv")
    # name plus a plain explanation of what the hyperparameter controls;
    # sources: Breiman (2001), Chen and Guestrin (2016, p. 787), Arik and Pfister (2021, pdf p. 5)
    names = {("LR", "C"): "C: how freely the weights may grow (smaller C, simpler model)",
             ("RF", "n_estimators"): "Number of trees: trees that vote together",
             ("RF", "max_depth"): "Maximum tree depth: splits in a row within one tree",
             ("XGBoost", "n_estimators"): "Number of trees: trees added one after another",
             ("XGBoost", "learning_rate"): "Learning rate: how much each new tree may correct",
             ("XGBoost", "max_depth"): "Maximum tree depth: splits in a row within one tree",
             ("TabNet", "n_d"): "Layer width: size of the output of each decision step",
             ("TabNet", "lr"): "Learning rate: size of each update of the network weights"}
    grid = [", ".join(f"{v:g}" for v in config.GRIDS[m]["model__" + h]) for m, h in zip(hp["model"], hp["hyperparameter"])]
    model = hp["model"].map(config.MODEL_NAMES)
    pd.DataFrame({"Model": model.where(model != model.shift(), ""),          # model name only on its first row
                  "Hyperparameter": [names[(m, h)] for m, h in zip(hp["model"], hp["hyperparameter"])],
                  "Search range": grid,
                  "Chosen values (folds of 50)": [", ".join(f"{float(v):g}: {c}" for v, c in
                                                            sorted(json.loads(s).items(), key=lambda kv: -kv[1]))
                                                  for s in hp["n_folds_per_value"]]}
                 ).to_csv(config.OUT_METHODS / "tables" / "M_methods_tab01_search_ranges_display.csv", index=False)
    log.info("05_methods search-range table written")

    # M_methods_tab02: the four models, their role in this study, a main strength and a main weakness
    pd.DataFrame([
        {"Model": "Logistic Regression", "Role": "Baseline",
         "Main strength": "Simple and interpretable; as accurate as ML in well-designed comparisons",
         "Main weakness": "Combines the features in a weighted sum, so it misses interactions unless they are added"},
        {"Model": "Random Forest", "Role": "Tree ensemble (trees in parallel)",
         "Main strength": "Learns interactions; voting over many trees limits overfitting",
         "Main weakness": "Averaging can pull probabilities toward the middle, which harms calibration"},
        {"Model": "XGBoost", "Role": "Tree ensemble (trees in sequence)",
         "Main strength": "Most accurate model in several cancer survival studies",
         "Main weakness": "More hyperparameters to tune, so more computing time"},
        {"Model": "TabNet", "Role": "Deep-learning model for tables",
         "Main strength": "Selects features per patient and shows which it used",
         "Main weakness": "Results vary between data sets and runs; longest training time"},
    ]).to_csv(config.OUT_METHODS / "tables" / "M_methods_tab02_models_display.csv", index=False)
    log.info("05_methods model overview table written")


# ---------------------------------------------------------------- appendix displays for the Methods
def methods_appendix_tables(log):
    # A_data_tab01: every feature with group, type, missing values and a short summary
    f = pd.read_csv(config.OUT_DATA / "tables" / "A_data_tab01_features.csv")

    def summary(r):
        if r["type"] == "numeric":
            return f"median {fmt(r['median'], 2)} (IQR {fmt(r['q1'], 2)}-{fmt(r['q3'], 2)})"
        if r["type"] == "binary":
            return f"yes {fmt(r['pct_yes'])}%"
        return f"{int(r['n_levels'])} levels; most frequent {r['most_frequent']} ({fmt(r['pct_most_frequent'])}%)"

    pd.DataFrame({"Feature": f["feature"].map(lambda x: LABELS.get(x, x)), "Group": f["group"], "Type": f["type"],
                  "Missing": [f"{fmt_int(a)} ({fmt(b, 2)}%)" for a, b in zip(f["n_missing"], f["pct_missing"])],
                  "Summary": [summary(r) for _, r in f.iterrows()]}
                 ).to_csv(config.OUT_DATA / "tables" / "A_data_tab01_features_display.csv", index=False)

    # A_data_tab06: every feature by outcome (deceased vs alive at last follow-up), descriptive only
    # (how the features relate to the target); computed on the whole cohort
    df = pd.read_csv(config.CLEAN_FILE, low_memory=False)
    dead, alive = df[df[config.TARGET] == 1], df[df[config.TARGET] == 0]
    raw, disp = [], []
    for _, r in f.iterrows():
        x = r["feature"]
        if r["type"] == "numeric":
            q = [(g[x].quantile(0.25), g[x].median(), g[x].quantile(0.75)) for g in (dead, alive)]
            raw.append({"feature": x, "type": "numeric", "level": "", "q1_deceased": q[0][0], "median_deceased": q[0][1],
                        "q3_deceased": q[0][2], "q1_alive": q[1][0], "median_alive": q[1][1], "q3_alive": q[1][2]})
            cells = [f"median {fmt(m, 2)} (IQR {fmt(a, 2)}-{fmt(b, 2)})" for a, m, b in q]
        else:
            level = 1 if r["type"] == "binary" else df[x].mode().iloc[0]      # binary: share "yes"; else most frequent level
            pct = [100 * (g[x] == level).sum() / g[x].notna().sum() for g in (dead, alive)]
            raw.append({"feature": x, "type": r["type"], "level": level, "pct_deceased": pct[0], "pct_alive": pct[1]})
            cells = [f"yes {fmt(p)}%" if r["type"] == "binary" else f"{level} {fmt(p)}%" for p in pct]
        disp.append({"Feature": LABELS.get(x, x), "Group": r["group"],
                     f"Deceased (n = {fmt_int(len(dead))})": cells[0], f"Alive (n = {fmt_int(len(alive))})": cells[1]})
    pd.DataFrame(raw).to_csv(config.OUT_DATA / "tables" / "A_data_tab06_by_outcome.csv", index=False)
    pd.DataFrame(disp).to_csv(config.OUT_DATA / "tables" / "A_data_tab06_by_outcome_display.csv", index=False)

    # A_methods_tab02: composition of the 50 outer test folds, as min / mean / max over the folds
    c = pd.read_csv(config.OUT_METHODS / "tables" / "A_methods_tab02_outer_fold_composition.csv")
    cols = [("n", "Patients per test fold", 0), ("pct_deceased", "% deceased", 2)] + \
           [(f"n_{g}", f"{g} patients", 0) for g in config.RACE_GROUPS]
    pd.DataFrame([{"Quantity": name, "Minimum": fmt(c[k].min(), d), "Mean": fmt(c[k].mean(), 1 if d == 0 else d),
                   "Maximum": fmt(c[k].max(), d)} for k, name, d in cols]
                 ).to_csv(config.OUT_METHODS / "tables" / "A_methods_tab02_outer_fold_composition_display.csv", index=False)
    log.info("Methods appendix display tables written")


# ---------------------------------------------------------------- LaTeX versions of the display tables
def latex_cell(text):
    t = str(text)
    is_bold = len(t) > 4 and t.startswith("**") and t.endswith("**")
    if is_bold:
        t = t[2:-2]
    n_stars = len(t) - len(t.rstrip("*"))               # significance stars (Holm), only at the end of a cell
    t = t.rstrip("*")
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        t = t.replace(a, b)
    t = t.replace("±", r"$\pm$").replace("<", r"$<$").replace(">", r"$>$")
    if n_stars:
        t += r"$^{" + "*" * n_stars + "}$"
    return r"\textbf{" + t + "}" if is_bold else t


# Column types for tables that are wider than the text width: wrapping columns
# instead of shrinking, so the text stays >= 8 pt. Needs \usepackage{tabularx}.
WRAP_LEFT = r">{\raggedright\arraybackslash}X"
WRAP_CENTRE = r">{\centering\arraybackslash}X"
WRAP_NAME = r">{\raggedright\arraybackslash}p{2.6cm}"
WIDE_TABLES = {
    "M_data_tab01_dataset_display": {"cols": ["l", "c", "c", "c", "c", WRAP_CENTRE]},
    "A_data_tab01_features_display": {"cols": [r">{\raggedright\arraybackslash}p{3.6cm}", "l", "l", WRAP_LEFT],
                                      "group": "Group", "colsep": "4pt", "long": True},
    "A_data_tab06_by_outcome_display": {"cols": [r">{\raggedright\arraybackslash}p{3.6cm}", WRAP_LEFT, WRAP_LEFT],
                                        "group": "Group", "colsep": "4pt", "long": True},
    "A_data_tab02_missingness_display": {"cols": [r">{\raggedright\arraybackslash}p{2.9cm}"] + [WRAP_CENTRE] * 5, "colsep": "4pt"},
    "A_data_tab03_numeric_summary_display": {"cols": [WRAP_NAME] + ["c"] * 6 + [WRAP_CENTRE], "colsep": "4pt"},
    # Results tables
    "R_rq1_tab01_performance_display": {"cols": [r">{\raggedright\arraybackslash}p{3.6cm}"] + [WRAP_CENTRE] * 3,
                                        "colsep": "4pt"},
    "A_rq1_tab03_train_validation_test_display": {"cols": [r">{\raggedright\arraybackslash}p{2.2cm}"] + [WRAP_CENTRE] * 5,
                                                  "colsep": "3pt"},
    "A_rq1_tab02_pairwise_tests_display": {"cols": ["l", r">{\centering\arraybackslash}p{2.6cm}", "c", "c", "c",
                                                    WRAP_LEFT], "group": "Metric", "colsep": "2pt"},
    "R_rq1b_tab01_comparison_display": {"cols": [r">{\raggedright\arraybackslash}p{2.0cm}", "c",
                                                 r">{\centering\arraybackslash}p{1.1cm}"] + [WRAP_CENTRE] * 6,
                                        "spanners": [("", 3), ("ROC-AUC", 3), ("Brier score", 3)], "colsep": "2pt"},
    "A_rq1b_tab01_overfitting_display": {"cols": [r">{\raggedright\arraybackslash}p{2.2cm}"] + [WRAP_CENTRE] * 5,
                                         "colsep": "4pt"},
    "R_rq3_tab01_group_metrics_display": {"cols": ["l"] + [WRAP_CENTRE] * 5, "colsep": "4pt"},
    "R_rq3_tab02_gap_tests_display": {"cols": [r">{\raggedright\arraybackslash}p{2.0cm}", WRAP_LEFT,
                                               r">{\centering\arraybackslash}p{2.7cm}", "c", "c", "c"],
                                      "group": "Comparison", "colsep": "3pt"},
    "A_rq3_tab02_gap_tests_threshold_05_display": {"cols": [r">{\raggedright\arraybackslash}p{2.0cm}", WRAP_LEFT,
                                                            r">{\centering\arraybackslash}p{2.7cm}", "c", "c", "c"],
                                                   "group": "Comparison", "colsep": "3pt"},
    "A_rq3_tab03_gap_tests_all_models_display": {"cols": [r">{\raggedright\arraybackslash}p{2.0cm}", WRAP_LEFT,
                                                          r">{\centering\arraybackslash}p{3.0cm}", "c"],
                                                 "group": "Model", "colsep": "3pt", "long": True},
    "A_rq2_tab01_importance_display": {"cols": [r">{\raggedright\arraybackslash}p{2.8cm}"] + [WRAP_CENTRE] * 4,
                                       "colsep": "3pt", "long": True},
    "M_methods_tab01_search_ranges_display": {"cols": [r">{\raggedright\arraybackslash}p{2.0cm}",
                                                       r">{\raggedright\arraybackslash}p{3.1cm}", WRAP_LEFT, WRAP_LEFT],
                                              "colsep": "4pt"},
    "M_methods_tab02_models_display": {"cols": [r">{\raggedright\arraybackslash}p{2.1cm}",
                                                r">{\raggedright\arraybackslash}p{2.0cm}", WRAP_LEFT, WRAP_LEFT],
                                       "colsep": "4pt"},
}


def write_latex_tables(log):
    """One booktabs table per *_display.csv, for \\input{} in LaTeX (needs booktabs; wide tables tabularx)."""
    files = sorted(config.OUTPUTS.glob("0*/tables/*_display.csv"))
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        layout = WIDE_TABLES.get(f.stem)
        group = layout.get("group") if layout else None
        cols = [c for c in d.columns if c != group]
        long = bool(layout and layout.get("long"))
        if long:
            begin, end = r"\begin{xltabular}{\textwidth}{" + "".join(layout["cols"]) + "}", r"\end{xltabular}"
        elif layout:
            begin = r"\begin{tabularx}{\textwidth}{" + "".join(layout["cols"]) + "}"
            end = r"\end{tabularx}"
        else:
            begin, end = r"\begin{tabular}{" + "l" * len(cols) + "}", r"\end{tabular}"
        # in wide tables, header cells may break after a slash (e.g. Other/Unknown)
        header = [latex_cell(c.split(" | ")[-1]).replace("/", r"/\allowbreak{}") if layout else latex_cell(c)
                  for c in cols]
        head = " & ".join(header) + r" \\"
        if layout and "spanners" in layout:
            # column groups above the header (e.g. ROC-AUC, Brier score), with a rule under each named group
            top, rules, start = [], [], 1
            for name, width in layout["spanners"]:
                top.append(r"\multicolumn{" + str(width) + r"}{c}{" + latex_cell(name) + "}" if name
                           else " & ".join([""] * width))
                if name:
                    rules.append(r"\cmidrule(lr){" + f"{start}-{start + width - 1}" + "}")
                start += width
            head = " & ".join(top) + r" \\ " + " ".join(rules) + "\n" + head
        lines = [r"\setlength{\tabcolsep}{" + layout["colsep"] + "}"] if layout and "colsep" in layout else []
        if long:
            # table that continues over pages at 10 pt; caption and label come from
            # \longcaption and \longlabel, defined in the including LaTeX file just before \input
            n = str(len(cols))
            lines += [begin, r"\caption{\longcaption}\label{\longlabel}\\",
                      r"\toprule", head, r"\midrule", r"\endfirsthead",
                      r"\multicolumn{" + n + r"}{l}{\textit{(continued)}}\\", r"\toprule", head, r"\midrule", r"\endhead",
                      r"\midrule", r"\multicolumn{" + n + r"}{r}{\textit{continued on next page}}\\", r"\endfoot",
                      r"\bottomrule", r"\endlastfoot"]
        else:
            lines += [begin, r"\toprule", head, r"\midrule"]
        current = None
        for _, row in d.iterrows():
            if group and row[group] != current:
                # group name as a row heading instead of a column, to save width
                current = row[group]
                lines.append(r"\multicolumn{" + str(len(cols)) + r"}{l}{\textit{" + latex_cell(current) + r"}} \\")
            lines.append(" & ".join(latex_cell(row[c]) for c in cols) + r" \\")
        lines += [end] if long else [r"\bottomrule", end]
        f.with_suffix(".tex").write_text("\n".join(lines) + "\n", encoding="utf8")
    log.info("LaTeX tables written: %d", len(files))


def results_text_numbers(log):
    """Summaries quoted in the Results text that are not in a display table."""
    # RQ1: range of the test ROC-AUC over the 50 folds, folds in which a model had the highest ROC-AUC,
    # and the largest absolute calibration deviation over the ten groups
    f = pd.read_csv(config.OUT_RQ1 / "figure_data" / "R_rq1_fig01_fold_scores.csv")
    best = f.loc[f.groupby(["repeat", "fold"])["test_auc"].idxmax(), "model"].value_counts()
    cal = pd.read_csv(config.OUT_RQ1 / "figure_data" / "R_rq1_fig02_calibration.csv")
    cal["dev"] = (cal["mean_predicted"] - cal["fraction_deceased"]).abs()
    pd.DataFrame({"model": config.MODELS,
                  "test_auc_min": [f.loc[f.model == m, "test_auc"].min() for m in config.MODELS],
                  "test_auc_max": [f.loc[f.model == m, "test_auc"].max() for m in config.MODELS],
                  "n_folds_highest_auc": [int(best.get(m, 0)) for m in config.MODELS],
                  "calibration_max_abs_dev": [cal.loc[cal.model == m, "dev"].max() for m in config.MODELS]}
                 ).to_csv(config.OUT_RQ1 / "tables" / "R_rq1_text_numbers.csv", index=False)
    # RQ2: largest mean importance per model and the number of features with a mean importance below 0.001
    imp = pd.read_csv(config.OUT_RQ2 / "tables" / "A_rq2_tab01_importance.csv")
    pd.DataFrame({"model": config.MODELS,
                  "max_importance": [imp.loc[imp.model == m, "importance_mean"].max() for m in config.MODELS],
                  "n_features_below_0_001": [int((imp.loc[imp.model == m, "importance_mean"] < 0.001).sum())
                                             for m in config.MODELS]}
                 ).to_csv(config.OUT_RQ2 / "tables" / "R_rq2_text_numbers.csv", index=False)
    # RQ3: largest absolute calibration deviation per race group (means over the ten repeats)
    cg = pd.read_csv(config.OUT_RQ3 / "figure_data" / "A_rq3_fig01_calibration_by_group.csv", header=[0, 1])
    cg.columns = ["group", "bin", "pred_mean", "pred_sd", "obs_mean", "obs_sd"]
    cg["dev"] = (cg["pred_mean"] - cg["obs_mean"]).abs()
    g3 = cg.groupby("group")
    pd.DataFrame({"calibration_max_abs_dev": g3["dev"].max(), "observed_sd_max": g3["obs_sd"].max()}
                 ).reindex(config.RQ3_GROUPS).to_csv(config.OUT_RQ3 / "tables" / "R_rq3_text_numbers.csv",
                                                     index_label="group")
    log.info("Results text numbers written")


def main():
    log = setup_logging("07_figures_tables")
    plot_style.apply()
    data_figures(log)
    rq1_figures(log)
    rq1b_figures(log)
    rq2_figures(log)
    rq3_figures(log)
    rq3_all_models_figures(log)
    extra_figures(log)
    flowchart.draw(log)
    tabnet_diagram.draw(log)
    methods_tables(log)
    methods_appendix_tables(log)
    results_text_numbers(log)
    write_latex_tables(log)


if __name__ == "__main__":
    main()
