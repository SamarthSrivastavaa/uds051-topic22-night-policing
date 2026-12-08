"""
common/style.py
---------------
Shared plotting style and small helper functions used by both assignments.

Design choices (Tufte-inspired):
  * no chart junk: top/right spines removed, light grid on the value axis only
  * one categorical colour order used everywhere, so "Night" is always the
    same blue and "Day" always the same orange across every figure
  * all figures saved at 300 dpi so they print cleanly in the hardcopy
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed categorical order -- colour follows the entity, never its rank
C = {
    "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
    "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17",
    "violet": "#6a4ce2", "red": "#ec4647",
    "grey": "#8c8c8c", "ink": "#191919", "ink2": "#666666", "rule": "#d9d9d9",
}
CAT = [C["blue"], C["orange"], C["aqua"], C["yellow"],
       C["magenta"], C["green"], C["violet"], C["red"]]
# single-hue sequential ramp (light -> dark blue) for heatmaps
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# diverging ramp blue <-> grey <-> red for correlation matrices
DIV = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0c0", "#ec4647", "#a8201f"]


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": C["ink2"],
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#ececec",
        "grid.linewidth": 0.6,
        "xtick.color": C["ink2"],
        "ytick.color": C["ink2"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.prop_cycle": matplotlib.cycler(color=CAT),
    })


def save(fig, folder, name):
    """Save a figure as high-resolution PNG and close it."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"   [figure saved] {os.path.join(os.path.basename(folder), name)}")
    return path


def header(title):
    """Print a section banner so the console log reads like a report."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def sub(title):
    print(f"\n--- {title} " + "-" * max(0, 72 - len(title)))
