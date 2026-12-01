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

from figures_lec9 import BLUE, W, tidy  # noqa: E402


def save(fig, name):
    path = "figures/lec10/%s" % name
    fig.savefig(path, facecolor="white", dpi=200)
    plt.close(fig)
    print("wrote", path)


def normalizing_flow():
    """u_0 ~ N(0, 1) through two invertible functions: the density after each one, by the change
    of variables, divided by the derivative of each function along the way."""
    f1 = lambda u: u + .8 * np.tanh(2 * u)
    df1 = lambda u: 1 + 1.6 / np.cosh(2 * u) ** 2
    f2 = lambda u: u + .9 * np.tanh(3 * (u - 1.5))
    df2 = lambda u: 1 + 2.7 / np.cosh(3 * (u - 1.5)) ** 2
    z0 = np.linspace(-3.5, 3.5, 2000)
    d0 = norm.pdf(z0)
    z1, d1 = f1(z0), d0 / df1(z0)
    z2, d2 = f2(z1), d1 / df2(z1)
    fig, axes = plt.subplots(1, 3, figsize=(W, W / 3 + .3), dpi=200, sharey=True)
    for ax, (z, d), title in zip(axes, [(z0, d0), (z1, d1), (z2, d2)],
                                 [r"$p(u_0)$", r"$q(u_1)$, $u_1 = g_1(u_0)$", r"$q(u_2)$, $u_2 = g_2(u_1)$"]):
        ax.fill_between(z, d, color=BLUE, alpha=.25, lw=0)
        ax.plot(z, d, color=BLUE, lw=1.6)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        tidy(ax)
    fig.tight_layout()
    save(fig, "normalizing-flow.png")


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
