"""Figures of lecture 10 drawn for the course: a Gaussian through two invertible functions (a
normalizing flow), and Box's loop with the lectures placed on it. Plot conventions are those of
scripts/figures_lec9.py; the other figures of lecture 10 come from the Exomints tutorial.

Usage: uv run python scripts/figures_lec10.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from figures_lec9 import W  # noqa: E402


def save(fig, name):
    path = "figures/lec10/%s" % name
    fig.savefig(path, facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", path)


# The style of the Exomints figures that surround it in the deck (tools/toy_walkthrough.py of the talk):
# 1600 px wide at 100 dpi, 20 pt text, open axes, the talk's red for the flow
TALK = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 20,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": "#222",
        "axes.labelcolor": "#333", "axes.edgecolor": "#333", "xtick.color": "#555", "ytick.color": "#555"}
TALK_RED, TALK_GREY = "#d1495b", "#555555"


def normalizing_flow():
    """A flow in one dimension, from theta to a Gaussian u_2, in two invertible steps T_1 and T_2,
    each drawn as the change of variables of lecture 9: T_k in the middle, the density of its input
    below and the density of its output on the left, divided by the derivative of T_k. The steps are
    the inverses of the two functions f_1, f_2 below, which push a Gaussian to a two-mode density.
    In the style of the talk's figures."""
    f1 = lambda u: u + .8 * np.tanh(2 * u)
    df1 = lambda u: 1 + 1.6 / np.cosh(2 * u) ** 2
    f2 = lambda u: u + .9 * np.tanh(3 * (u - 1.5))
    df2 = lambda u: 1 + 2.7 / np.cosh(3 * (u - 1.5)) ** 2
    g = np.linspace(-3.2, 3.2, 2000)               # the Gaussian end u_2 = T_2(T_1(theta))
    u2, d2 = g, norm.pdf(g)
    u1, d1 = f1(u2), d2 / df1(u2)                  # u_1 = f_1(u_2), so T_2 = f_1^{-1}
    th, dth = f2(u1), d1 / df2(u1)                 # theta = f_2(u_1), so T_1 = f_2^{-1}
    with plt.rc_context(TALK):
        fig = plt.figure(figsize=(16, 7.2), dpi=100, facecolor="white")
        outer = fig.add_gridspec(1, 2, wspace=.3, left=.04, right=.98, top=.86, bottom=.1)
        steps = [(th, dth, u1, d1, TALK_RED, TALK_RED, r"\theta", r"u_1", r"q(\theta)", r"q(u_1)",
                  r"u_1 = T_1(\theta)"),
                 (u1, d1, u2, d2, TALK_RED, TALK_GREY, r"u_1", r"u_2", r"q(u_1)", r"p(u_2)", r"u_2 = T_2(u_1)")]
        top = max(dth.max(), d1.max(), d2.max()) * 1.08
        for k, (a_, da, b_, db, col_in, col_out, xa, xb, pa, pb, lab) in enumerate(steps):
            grid = outer[k].subgridspec(2, 2, width_ratios=[1, 2.2], height_ratios=[2.2, 1],
                                        wspace=.05, hspace=.08)
            curve = fig.add_subplot(grid[0, 1])
            below = fig.add_subplot(grid[1, 1], sharex=curve)
            left = fig.add_subplot(grid[0, 0], sharey=curve)
            curve.plot(a_, b_, color="#222", lw=3)
            curve.set_title("$%s$" % lab, fontsize=27, loc="left", pad=14)
            below.fill_between(a_, da, color=col_in, alpha=.2, lw=0)
            below.plot(a_, da, color=col_in, lw=3)
            left.fill_betweenx(b_, db, color=col_out, alpha=.2, lw=0)
            left.plot(db, b_, color=col_out, lw=3)
            curve.set_xlim(a_[0], a_[-1])
            curve.set_ylim(b_[0], b_[-1])
            left.set_xlim(top, 0)
            below.set_ylim(0, top)
            below.set_xlabel("$%s$" % xa)
            left.set_ylabel("$%s$" % xb)
            below.text(a_[0] + .03 * (a_[-1] - a_[0]), .72 * top, "$%s$" % pa, color=col_in)
            left.text(.95 * top, b_[0] + .88 * (b_[-1] - b_[0]), "$%s$" % pb, color=col_out)
            curve.axis("off")
            for ax in (below, left):
                ax.set_xticks([])
                ax.set_yticks([])
            left.spines["left"].set_visible(False)
            left.spines["right"].set_visible(True)
        fig.text(.5, .55, "→", fontsize=48, color="#222", ha="center", va="center")
        fig.savefig("figures/lec10/normalizing-flow.png", dpi=100, facecolor="white")
        plt.close(fig)
    print("wrote figures/lec10/normalizing-flow.png")


def box_loop():
    """Box's loop of lecture 1 (build, compute, critique, repeat), with the lectures of the course placed on it: the data (2, 3), building
    models (4, 5, and the simulators of 10), computing posteriors (6, 8, 9, 10), criticizing them (7, and
    the checks of 6 and 10), and the revision of the model."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(W * 100 / 70, W * 100 / 70 * .425), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(2.5, 45)
    ax.set_axis_off()
    FILL, EDGE = "#e3ecee", "#b8c6ca"
    boxes = {
        "data": (37, 34, 26, 10, "Data", ["L2 Data and exploration", "L3 Visualization"]),
        "build": (1, 13, 30, 15, "Build", ["L4 Latent variable models", "L5 State-space models",
                                           "L10 Simulators"]),
        "compute": (35, 13, 30, 15, "Compute", ["L6 Markov chain Monte Carlo", "L8 Expectation-Maximization",
                                                "L9 Variational inference", "L10 Simulation-based inference"]),
        "critique": (69, 13, 30, 15, "Critique", ["L6 Calibration", "L7 Model criticism and comparison",
                                                  "L10 Calibration and checks"]),
    }
    for x, y, w, h, title, lines in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=FILL, ec=EDGE))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=12, fontweight="bold")
        for k, line in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.2 - 2.3 * k, line, ha="center", va="center", fontsize=9)
    arrow = dict(arrowstyle="-|>", color="#777", lw=1.4, mutation_scale=12, shrinkA=0, shrinkB=0)
    ax.annotate("", (35, 20.5), (31, 20.5), arrowprops=arrow)
    ax.annotate("", (69, 20.5), (65, 20.5), arrowprops=arrow)
    ax.annotate("", (50, 28), (50, 34), arrowprops=arrow)
    ax.annotate("", (84, 28), (84, 39), arrowprops=dict(arrow, connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    ax.plot([63, 84], [39, 39], color="#777", lw=1.4)
    ax.plot([84, 84, 16], [13, 6, 6], color="#777", lw=1.4)
    ax.annotate("", (16, 13), (16, 6), arrowprops=arrow)
    ax.text(50, 4.8, "Revise the model", ha="center", va="top", fontsize=10, color="#777")
    fig.tight_layout(pad=.2)
    save(fig, "box-loop.png")


if __name__ == "__main__":
    normalizing_flow()
    box_loop()
