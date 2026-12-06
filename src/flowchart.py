"""Methods flowchart.

Layout: the nested cross-validation drawn as
boxes inside boxes (outer loop -> training folds -> inner grid search -> the four models), the
test fold beside them, fold strips for the outer split (train x4, test) and the inner split
(tr, val, tr, tr, tr), then the statistics and one card per RQ with its purpose. Content: data
source, cleaning, EDA, features, split, stratification, k-fold tuning, models, evaluation
metrics and RQ links, plus a legend.
All numbers are read from saved outputs and config. After drawing, every text is measured:
it must lie inside its area and be >= FS pt; the result is logged.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch

import config
import plot_style

FS = 9                 # same as the other figures
LAYOUT_PT = 11         # the layout below is measured in units in which 1 unit holds 11 pt text
COL = {"data": "#104281", "preparation": "#b8860b", "evaluation": "#0f7c86", "statistics": "#6250d6",
       "rq": "#c2185b"}
_checks = []


# ---------------------------------------------------------------- drawing helpers
def tint(colour, t):
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - t * (1 - rgb))


def text(ax, x, y, s, area, bold=False, **kw):
    t = ax.text(x, y, s, fontsize=FS, linespacing=1.15, **({"fontweight": "bold"} if bold else {}), **kw)
    _checks.append((t, area))
    return t


def rbox(ax, x, y, w, h, s, colour, fill=0.15, lw=0.9, bold=False, title=None, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=tint(colour, fill) if fill else "white", edgecolor=colour, linewidth=lw))
    area = (x, y, w, h)
    tx = x + w / 2 if ha == "center" else x + 0.1
    if title:
        text(ax, tx, y + h - 0.07, title, area, bold=True, ha=ha, va="top")
        if s:
            text(ax, tx, y + (h - 0.27) / 2, s, area, ha=ha, va="center")
    elif s:
        text(ax, tx, y + h / 2, s, area, bold=bold, ha=ha, va="center")


def chip(ax, x, y, w, h, model):
    label = {"LR": "LR (baseline)", "RF": "random forest"}.get(model, config.MODEL_NAMES[model])  # lower case as in the text
    rbox(ax, x, y, w, h, label, config.MODEL_COLOURS[model], fill=0.3)


def badge(ax, cx, cy, label, r=0.26):
    ax.add_patch(Circle((cx, cy), r, facecolor=COL["rq"], edgecolor="none", zorder=4))
    text(ax, cx, cy, label, (cx - r, cy - r, 2 * r, 2 * r), bold=True, ha="center", va="center", color="white",
         zorder=5)


def line(ax, *points, head=True, dashed=False, colour="black"):
    xs, ys = zip(*points)
    ls = (0, (3, 2)) if dashed else "-"
    if not head:
        ax.plot(xs, ys, color=colour, linewidth=0.9, linestyle=ls)
        return
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=colour, linewidth=0.9, linestyle=ls)
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": 0.9, "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 9, "linestyle": ls})


def canvas(w, h, scale=1.0):
    """Axes of w x h layout units on a figure of (w, h) * scale inches."""
    _checks.clear()
    fig = plt.figure(figsize=(w * scale, h * scale), layout="none")      # axes fill the canvas; no layout engine
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def finish(fig, ax, path, log, name):
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = []
    for t, (x0, y0, w, h) in _checks:
        (a, b), (c, d) = inv.transform(t.get_window_extent())
        if a < x0 - 1e-3 or c > x0 + w + 1e-3 or b < y0 - 1e-3 or d > y0 + h + 1e-3 or t.get_fontsize() < FS:
            bad.append(t.get_text().replace("\n", " / "))
    plot_style.save(fig, path)
    if bad:
        log.warning("diagram %s: text outside its area: %s", name, bad)
    else:
        log.info("diagram %s written; all %d texts fit at >= %d pt", name, len(_checks), FS)
    return bad


def numbers():
    """Every number shown in the flowcharts, read from saved outputs and config."""
    steps = {s["step"]: s["value"] for s in json.loads(
        (config.OUT_DATA / "tables" / "cleaning_summary.json").read_text())["steps"]}
    groups = pd.read_csv(config.OUT_DATA / "tables" / "M_data_tab01_dataset.csv").set_index("group")["n_features"]
    folds = pd.read_csv(config.OUT_RQ1 / "raw" / "fold_scores_rq1.csv")
    return {"n_raw": steps["rows_raw"], "n_excluded": steps["rows_excluded_non_metastatic"],
            "n_cohort": steps["rows_cohort"], "pct_deceased": steps["pct_deceased"], "n_features": steps["n_features"],
            **{f"n_{g.lower()}": int(v) for g, v in groups.items()},
            "n_train_min": int(folds["n_train"].min()), "n_test_max": int(folds["n_test"].max()),
            "repeats": config.N_REPEATS, "outer_folds": config.N_OUTER_FOLDS, "inner_folds": config.N_INNER_FOLDS,
            "n_types": len(config.RQ1B_CANCER_TYPES), "perm_repeats": config.PERM_REPEATS}


X = r"$\times$"
AP = r"$\,\approx\,$"
LEGEND = [("data", "data"), ("preparation", "preparation"), ("evaluation", "evaluation"),
          ("statistics", "statistics"), ("rq", "RQ")]


def legend(ax, x, y, area):
    """One row: coloured swatch + stage name."""
    for key, name in LEGEND:
        ax.add_patch(FancyBboxPatch((x, y - 0.08), 0.2, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                    facecolor=tint(COL[key], 0.3 if key != "rq" else 1.0), edgecolor=COL[key],
                                    linewidth=0.8))
        t = text(ax, x + 0.26, y, name, area, ha="left", va="center")
        ax.figure.canvas.draw()
        x = ax.transData.inverted().transform(t.get_window_extent())[1][0] + 0.17


def feature_line(n):
    return (f"demographic {n['n_demographic']}, clinical {n['n_clinical']}, "
            f"metastatic {n['n_metastatic']}, genomic {n['n_genomic']}")


def fold_strip(ax, x, y, w, h, labels, highlight):
    """Row of fold cells; the held-out cell is filled (test fold or validation fold)."""
    gap = 0.04
    cw = (w - gap * (len(labels) - 1)) / len(labels)
    for i, lab in enumerate(labels):
        hit = i == highlight
        cx = x + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((cx, y), cw, h, boxstyle="square,pad=0", linewidth=0.8,
                                    edgecolor=COL["evaluation"], facecolor=COL["evaluation"] if hit else "white"))
        text(ax, cx + cw / 2, y + h / 2, lab, (cx, y, cw, h), ha="center", va="center",
             color="white" if hit else "black")


OUTER = ["train", "train", "train", "train", "test"]
INNER = ["tr", "val", "tr", "tr", "tr"]
TUNE = "hyperparameter tuning in the training folds:\ninner {k}-fold grid search on ROC-AUC"


# ---------------------------------------------------------------- B: nested boxes and RQ cards
def draw_b(n, path, log):
    s = FS / LAYOUT_PT                   # inches per layout unit, so that FS-pt text keeps the layout's proportions
    W, H = config.FIG_WIDTH_IN / s, 8.45  # text width; height in units (RQ cards name their measures; longer arrows)
    G = 0.18                             # vertical gap between stages (arrow length)
    fig, ax = canvas(W, H, s)
    L, R = 0.05, W - 0.05
    y = H - 0.06
    h = 0.58
    rbox(ax, L, y - h, 1.75, h, f"MSK-MET\n{n['n_raw']:,} patients", COL["data"])
    rbox(ax, R - 1.95, y - h, 1.95, h, f"metastatic cohort\n{n['n_cohort']:,} patients", COL["data"])
    line(ax, (L + 1.75, y - h / 2), (R - 1.95, y - h / 2))
    mid_gap = (L + 1.75 + R - 1.95) / 2
    text(ax, mid_gap, y - h / 2 + 0.04, "not metastatic", (L + 1.75, y - h - 0.1, R - 3.75 - L, h + 0.1),
         ha="center", va="bottom")
    text(ax, mid_gap, y - h / 2 - 0.04, f"{n['n_excluded']:,} excluded", (L + 1.75, y - h - 0.1, R - 3.75 - L, h + 0.1),
         ha="center", va="top")
    y -= h
    line(ax, (R - 0.98, y), (R - 0.98, y - G))
    y -= G
    h = 0.48
    rbox(ax, L, y - h, R - L, h, f"cleaning, EDA; target: deceased at last follow-up ({n['pct_deceased']:.1f}%)\n"
         f"{n['n_features']} features: {feature_line(n)}", COL["preparation"])
    y -= h
    line(ax, ((L + R) / 2, y), ((L + R) / 2, y - G))
    y -= G

    # nested cross-validation with fold strips; the inner box is laid out from its top down
    ih = 0.07 + 0.36 + 0.08 + 0.24 + 0.1 + 0.74 + 0.08     # pad, tuning text, gap, strip, gap, 2 chip rows, pad
    th = ih + 0.38                                          # training box: title + inner box
    oh = 0.9 + th + 0.08                                    # outer box: title, strip, split arrows + training box
    ot = y
    rbox(ax, L, ot - oh, R - L, oh, None, COL["evaluation"], fill=0.06,
         title=f"outer loop: {n['repeats']} {X} {n['outer_folds']} folds, stratified on outcome {X} race group")
    fold_strip(ax, L + 0.6, ot - 0.6, R - L - 1.2, 0.26, OUTER, 4)
    tr_x0, tr_x1 = L + 0.1, R - 1.64
    top_in = ot - 0.9
    rbox(ax, tr_x0, top_in - th, tr_x1 - tr_x0, th, None, COL["evaluation"], fill=0.14,
         title=f"training folds (80%, n{AP}{n['n_train_min']:,})")
    ix0, iw = tr_x0 + 0.1, tr_x1 - tr_x0 - 0.2
    ib = top_in - th + 0.08                                 # bottom of the inner box
    rbox(ax, ix0, ib, iw, ih, None, COL["evaluation"], fill=0.26)
    text(ax, ix0 + iw / 2, ib + ih - 0.07, TUNE.format(k=n["inner_folds"]), (ix0, ib, iw, ih), ha="center", va="top")
    fold_strip(ax, ix0 + 0.1, ib + 0.08 + 0.74 + 0.1, iw - 0.2, 0.24, INNER, 1)
    cw = (iw - 0.24) / 2
    for i, m in enumerate(config.MODELS):
        r, c = divmod(i, 2)
        chip(ax, ix0 + 0.08 + c * (cw + 0.08), ib + 0.08 + (1 - r) * 0.4, cw, 0.34, m)
    te_x0 = R - 1.32
    rbox(ax, te_x0, top_in - th, R - 0.1 - te_x0, th,
         "refitted\nmodels\npredict;\nROC-AUC,\nBrier,\ncalibration", COL["evaluation"], fill=0.14,
         title=f"test fold\n(20%, n{AP}\n{n['n_test_max']:,})")
    line(ax, (tr_x1, top_in - th / 2), (te_x0, top_in - th / 2))
    # the outer split feeds two separate boxes: train cells -> training folds, test cell -> test fold
    sx0, sw, gap = L + 0.6, R - L - 1.2, 0.04
    cell = (sw - gap * 4) / 5
    x_train = sx0 + 2 * (cell + gap) - gap / 2            # middle of the four train cells
    x_test = sx0 + 4 * (cell + gap) + cell / 2            # middle of the test cell
    line(ax, (x_train, ot - 0.6), (x_train, top_in))
    line(ax, (x_test, ot - 0.6), (x_test, top_in))
    y = ot - oh
    line(ax, ((L + R) / 2, y), ((L + R) / 2, y - G))
    y -= G
    h = 0.48
    rbox(ax, L, y - h, R - L, h, f"corrected t-test + Holm on the {n['repeats'] * n['outer_folds']} paired folds;\n"
         "best model: highest ROC-AUC", COL["statistics"])
    y -= h
    line(ax, ((L + R) / 2, y), ((L + R) / 2, y - G))
    y -= G

    # RQ cards: badge, purpose (bold) and details
    short = {"Non-Small Cell Lung Cancer": "lung", "Colorectal Cancer": "colorectal", "Breast Cancer": "breast",
             "Pancreatic Cancer": "pancreatic", "Prostate Cancer": "prostate"}
    t = [short[c] for c in config.RQ1B_CANCER_TYPES]
    # order of the text: RQ1 | RQ1b on top, RQ2 | RQ3 below; each card names the measures used
    cards = [("RQ1", "model comparison", "four models:\nROC-AUC, Brier,\ncalibration"),
             ("RQ1b", "pan-cancer vs\ncancer-specific",
              f"best model, retrained per\ntype: {t[0]}, {t[1]},\n{t[2]}, {t[3]}, {t[4]};\nROC-AUC, Brier"),
             ("RQ2", "feature importance",
              f"four models:\npermutation importance\n({n['perm_repeats']} repeats)"),
             ("RQ3", "errors by race group",
              "four models: ROC-AUC,\nBrier, FNR, FPR;\nthreshold = base rate;\nbest model: confusion\nmatrices, calibration")]
    lh = 0.34
    cw, ch = (R - L - 0.12) / 2, (y - lh - 0.12) / 2
    for i, (lab, purpose, s) in enumerate(cards):
        r, c = divmod(i, 2)
        x0, y0 = L + c * (cw + 0.12), y - (r + 1) * ch - r * 0.12
        ax.add_patch(FancyBboxPatch((x0, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=tint(COL["rq"], 0.07), edgecolor=COL["rq"], linewidth=0.9))
        badge(ax, x0 + 0.33, y0 + ch - 0.33, lab, r=0.25)
        area = (x0 + 0.6, y0, cw - 0.6, ch)
        text(ax, x0 + 0.68, y0 + ch - 0.08, purpose, area, bold=True, ha="left", va="top", color=COL["rq"])
        text(ax, x0 + 0.68, y0 + ch - 0.08 - 0.2 * (purpose.count("\n") + 1) - 0.02, s, area, ha="left", va="top")
    legend(ax, L, 0.15, (0, 0, W, lh))
    return finish(fig, ax, path, log, "B")


def draw(log):
    n = numbers()
    pd.Series(n).rename("value").to_csv(config.OUT_METHODS / "figure_data" / "M_methods_fig01_flowchart.csv",
                                         index_label="quantity")
    return draw_b(n, config.OUT_METHODS / "figures" / "M_methods_fig01_flowchart.png", log)
