"""Own schematic of the TabNet encoder as used in this study.

Content follows the description in Arik and Pfister (2021), pdf p. 3-5 (Fig. 4 text): batch
normalisation of the input, then per decision step an attentive transformer that makes a sparse
mask (sparsemax with prior scales), the mask applied to the features, a feature transformer with
shared and step-specific layers (FC, BN, GLU), and a split into a decision output d (width n_d)
and an attention output a (width n_a) for the next step; the outputs ReLU(d) are summed over the
steps and mapped to the prediction by a fully connected layer. The layout is our own (steps as
rows), not a copy of the paper's figure. The number of steps and layers are read from the
installed pytorch-tabnet defaults; we tuned n_d = n_a and the learning rate.
"""
import inspect

import pandas as pd
from matplotlib.patches import Circle
from pytorch_tabnet.tab_model import TabNetClassifier

import config
import flowchart as fc

TAB = config.MODEL_COLOURS["TabNet"]
DATA = fc.COL["data"]
LINK = "#222222"


def defaults():
    """TabNet settings that our model leaves at the library default (wrapper sets only n_d, n_a, lr)."""
    p = inspect.signature(TabNetClassifier.__init__).parameters
    return {k: p[k].default for k in ("n_steps", "n_shared", "n_independent", "mask_type", "gamma")}


def draw(log):
    d = defaults()
    nf = fc.numbers()["n_features"]
    s = fc.FS / fc.LAYOUT_PT
    W, H = config.FIG_WIDTH_IN / s, 2.66 + 1.35 * (d["n_steps"] - 1)   # input row, steps, output row
    fig, ax = fc.canvas(W, H, s)
    xa, wa = 0.38, 1.32          # attentive transformer
    xm, wm = 1.98, 1.0           # mask
    xf, wf = 3.22, 1.5           # feature transformer
    xs, ws = 4.92, 0.42          # split
    xsum = W - 0.2               # sum line

    # input row: features -> batch normalisation -> first feature transformer -> split
    yt, ht = H - 0.08, 0.5
    fc.rbox(ax, xa, yt - ht, wa, ht, f"{nf} features", DATA)
    fc.rbox(ax, xm, yt - ht, wm, ht, "batch\nnorm. (BN)", DATA)
    fc.rbox(ax, xf, yt - ht, wf, ht, "feature transformer", TAB, fill=0.25)
    fc.rbox(ax, xs, yt - ht, ws, ht, "split", TAB, fill=0.45)
    yc = yt - ht / 2
    fc.line(ax, (xa + wa, yc), (xm, yc))
    fc.line(ax, (xm + wm, yc), (xf, yc))
    fc.line(ax, (xf + wf, yc), (xs, yc))
    bus = xm - 0.13                                   # the same normalised features go to every mask
    prev_split = (xs + ws / 2, yt - ht)

    row_top = yt - ht - 0.3
    for i in range(1, d["n_steps"] + 1):
        y0, h = row_top - 0.95, 0.95
        ym = y0 + h / 2
        fc.text(ax, 0.17, ym, f"step {i}", (0.0, y0, 0.36, h), rotation=90, ha="center", va="center")
        # attention output of the previous step -> attentive transformer (top)
        ygap = row_top + 0.15
        fc.line(ax, prev_split, (prev_split[0], ygap), (xa + wa / 2, ygap), (xa + wa / 2, row_top), colour=LINK)
        if i > 1:
            fc.text(ax, prev_split[0] - 0.08, ygap + 0.02, "a", (xf, ygap, xs + ws - xf, 0.3),
                    ha="right", va="bottom")
        fc.rbox(ax, xa, y0, wa, h, "attentive\ntransformer\nFC, BN, prior\nscales, sparsemax", TAB, fill=0.25)
        fc.rbox(ax, xm, ym - 0.3, wm, 0.6, "mask ×\nfeatures", DATA, fill=0.2)
        fc.rbox(ax, xf, y0, wf, h, "feature transformer\n2 shared + 2 step-\nspecific layers\n(FC, BN, GLU)", TAB,
                fill=0.25)
        fc.rbox(ax, xs, ym - 0.3, ws, 0.6, "split", TAB, fill=0.45)
        fc.line(ax, (xa + wa, ym - 0.1), (xm, ym - 0.1))
        fc.line(ax, (bus, ym + 0.18), (xm, ym + 0.18), colour=DATA)
        fc.line(ax, (xm + wm, ym), (xf, ym))
        fc.line(ax, (xf + wf, ym), (xs, ym))
        fc.line(ax, (xs + ws, ym), (xsum, ym), head=False, colour=TAB)
        fc.text(ax, (xs + ws + xsum) / 2, ym + 0.03, "d", (xs + ws, ym, xsum - xs - ws, 0.3), ha="center", va="bottom")
        prev_split = (xs + ws / 2, ym - 0.3)
        last_ym = ym
        row_top = y0 - 0.4
    # feature bus from BN down to the last mask
    ax.plot([xm + wm / 2, xm + wm / 2, bus, bus], [yt - ht, yt - ht - 0.12, yt - ht - 0.12, last_ym + 0.18],
            color=DATA, linewidth=0.9, zorder=0)

    # output: sum of ReLU(d) over the steps -> FC -> probability
    ysum = row_top - 0.05        # below the last step (row_top = last row bottom - 0.4)
    ax.plot([xsum, xsum], [H - 0.08 - ht - 0.3 - 0.95 / 2, ysum + 0.13], color=TAB, linewidth=0.9)
    ax.add_patch(Circle((xsum, ysum), 0.13, facecolor="white", edgecolor=TAB, linewidth=0.9, zorder=3))
    fc.text(ax, xsum, ysum, "+", (xsum - 0.13, ysum - 0.13, 0.26, 0.26), ha="center", va="center", zorder=4)
    xo, wo = xf - 0.6, 2.25
    fc.rbox(ax, xo, ysum - 0.3, wo, 0.6, "sum of ReLU(d) over steps,\nFC: probability of death", TAB, fill=0.45)
    fc.line(ax, (xsum - 0.13, ysum), (xo + wo, ysum), colour=TAB)

    pd.Series({**d, "n_d_grid": str(config.GRIDS["TabNet"]["model__n_d"]),
               "lr_grid": str(config.GRIDS["TabNet"]["model__lr"]), "n_features": nf}).rename("value").to_csv(
        config.OUT_METHODS / "figure_data" / "M_methods_fig02_tabnet.csv", index_label="quantity")
    return fc.finish(fig, ax, config.OUT_METHODS / "figures" / "M_methods_fig02_tabnet.png", log, "TabNet")
