"""Shared helpers: the alphabet, dataset loading and device selection."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def load_dataset(size=64, split=None):
    """Load the rendered glyphs.

    Returns (images, meta): images is float32 in [0, 1] with shape
    (n_fonts, 52, size, size), ink = 1. meta is a dict of per-font arrays
    (family, style, category, weight, italic, split, font_file).
    If split is "train", "val" or "test", only those fonts are returned.
    """
    path = DATA_DIR / f"glyphs{size}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python prepare_data.py  first")
    z = np.load(path)
    meta = {k: z[k] for k in z.files if k not in ("images", "commit")}
    images = z["images"]
    if split is not None:
        keep = meta["split"] == split
        images = images[keep]
        meta = {k: v[keep] for k, v in meta.items()}
    return images.astype(np.float32) / 255.0, meta


def label_table(meta):
    """Binary per-font labels, used only to evaluate latent spaces (never to fit)."""
    return {
        "bold": (meta["weight"] >= 700).astype(float),
        "italic": meta["italic"].astype(float),
        "serif": (meta["category"] == "SERIF").astype(float),
        "handwriting": (meta["category"] == "HANDWRITING").astype(float),
    }


def corr_matrix(Z, labels):
    """Pearson correlation of every column of Z with every label: {label: (d,)}."""
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    out = {}
    for name, y in labels.items():
        ys = (y - y.mean()) / (y.std() + 1e-12)
        out[name] = Zs.T @ ys / len(y)
    return out


def get_device(name="auto"):
    """Pick a PyTorch device: "cpu", "cuda", "dml" or "auto" (the fastest available).

    CUDA covers NVIDIA GPUs (Kaggle, Colab) and AMD GPUs under Linux ROCm.
    DirectML covers any DirectX 12 GPU on Windows, such as an RX 6600 XT
    (pip install torch-directml). Otherwise the CPU is used.
    """
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    if name == "dml":
        import torch_directml

        return torch_directml.device()
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml

        return torch_directml.device()
    except ImportError:
        pass
    return torch.device("cpu")
