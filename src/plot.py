"""1D figures: FEM solution with a marker on every node, exact solution, nodal error."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NODES = dict(marker="o", markersize=4.2, markerfacecolor="white", markeredgewidth=1.4)


def _style(ax, title, ylabel):
    ax.set_title(title, fontsize=20)
    ax.set_xlabel("$x$", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.tick_params(labelsize=15)
    ax.grid(True, linestyle="--", alpha=0.6)


def plot_solution(ax, x, u, exact, title):
    """x, u: nodal coordinates and values; exact: function of x, drawn on a fine grid."""
    i = np.argsort(x)
    x_fine = np.linspace(x.min(), x.max(), 1001)
    ax.plot(x[i], u[i], "b-", linewidth=3, label=r"FEM $u_h$ (nodes)", **NODES)
    ax.plot(x_fine, exact(x_fine), "r--", linewidth=2, label="Exact $u$")
    ax.legend(fontsize=15)
    _style(ax, title, "$u(x)$")


def plot_error(ax, x, u, exact, title=r"Absolute Error $|u_h-u|$"):
    i = np.argsort(x)
    ax.plot(x[i], np.abs(u - exact(x))[i], "k--", linewidth=2, **NODES)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    _style(ax, title, r"$|u_h(x)-u(x)|$")


def plot_forcing(ax, x, f, title="Forcing Term $f(x)$"):
    x_fine = np.linspace(x.min(), x.max(), 1001)
    ax.plot(x_fine, f(x_fine), "c-", linewidth=4)
    _style(ax, title, "$f(x)$")


def save(fig, pde_type, name):
    """Save to figure/{pde_type}/{name}.png."""
    folder = os.path.join(os.path.dirname(__file__), "..", "figure", pde_type)
    os.makedirs(folder, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
