"""Small helpers shared by the experiment scripts."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.makedirs("results", exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.figsize": (6.5, 4.5), "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 8, "savefig.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join("results", name))
    plt.close(fig)
