"""Shared helpers for the AI-101 ML assignment (seeding, figure saving, table display)."""
import os, random
import numpy as np
import matplotlib.pyplot as plt

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def savefig(name, fig_dir="figures"):
    os.makedirs(fig_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, name), dpi=200, bbox_inches="tight")
    plt.show()


def show(obj):
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)
