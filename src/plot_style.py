"""Matplotlib style for all figures."""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402


def apply():
    # figures that call tight_layout() switch from the constrained default to tight; that is intended
    warnings.filterwarnings("ignore", message="The figure layout has changed to tight")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino Linotype"],   # Palatino, the body font of the classicthesis template
        "mathtext.fontset": "custom",           # math text in the same font
        "mathtext.rm": "Palatino Linotype",
        "mathtext.it": "Palatino Linotype:italic",
        "mathtext.bf": "Palatino Linotype:bold",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": config.FONT_PT,
        "axes.titlesize": config.FONT_PT,
        "axes.labelsize": config.FONT_PT,
        "xtick.labelsize": config.FONT_PT - 0.5,
        "ytick.labelsize": config.FONT_PT - 0.5,
        "legend.fontsize": config.FONT_PT - 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.6,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "axes.grid": False,
        "savefig.dpi": config.DPI,
        # keep the canvas size (no "tight" bbox): a figure saved at the text width is then included at
        # 100 % in LaTeX, so its fonts keep their size; constrained layout keeps labels inside
        "savefig.bbox": None,
        "figure.constrained_layout.use": True,
        "figure.dpi": 100,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
