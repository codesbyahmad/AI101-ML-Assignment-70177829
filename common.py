"""Shared helpers for the AI-101 ML assignment (seeding, figure saving, table display, data lookup)."""
import os, random, glob
import numpy as np
import matplotlib.pyplot as plt

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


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


def find_file(filename, search=("data", "/kaggle/input", "/content", "/content/drive", ".")):
    """Find a dataset file in ./data (local), Kaggle input, or Colab folders."""
    for base in search:
        hits = glob.glob(os.path.join(base, "**", filename), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{filename} not found. See data/README.md for download instructions.")
