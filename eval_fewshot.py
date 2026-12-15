"""Q3: generate a whole alphabet from a few letters of an unseen font.

    python eval_fewshot.py                           # VAE groups vae_z32_b1 (+ ablations if trained)
    python eval_fewshot.py --groups vae_z32_b4 vae_z32_b1 --sets 5

For every test font, k letters are given (k in KS, N_SETS random letter sets
per k, the same sets for every method) and the other 52 - k letters are
predicted. Methods:

  mean      the average training font (per-letter mean image), ignores the input
  nearest   the training font closest (MSE) to the given letters, copied
  PCA-d     font-level PCA with d components, scores fitted to the given letters
            only: posterior mean of probabilistic PCA, i.e. ridge regression with
            prior variance = explained variance and noise = PCA's noise variance
  VAE       encoder given only the k letters (mask), decoder draws all 52

Scores on the unseen letters only: MSE per pixel and IoU of the ink
(pixels > 0.5). Writes results/q3_fewshot.csv, figures/q3_fewshot.png (score
vs k) and figures/q3_examples.png (three test fonts, 4 given letters).
"""
import argparse
import csv
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from common import FIG_DIR, LETTERS, ROOT, get_device, load_dataset

KS = [1, 2, 4, 8, 16, 32]
N_SETS = 5
PCA_DIMS = [32, 128]
EXAMPLE_GIVEN = "Hang"
EXAMPLE_SHOW = "BEQRSbdeqrsy"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEED = 0


def scores(pred, X, unseen):
    """MSE and ink IoU on the unseen letters, averaged over fonts."""
    p, t = pred[:, unseen], X[:, unseen]
    mse = np.mean((p - t) ** 2)
    pb, tb = p > 0.5, t > 0.5
    inter = (pb & tb).sum(axis=(1, 2, 3))
    union = (pb | tb).sum(axis=(1, 2, 3))
    return mse, float(np.mean(inter / np.maximum(union, 1)))


class PCAFewShot:
    def __init__(self, F_train, d, shape):
        self.pca = PCA(n_components=d, svd_solver="randomized", random_state=SEED).fit(F_train)
        self.shape = shape  # (52, h, w)

    def predict(self, X, given):
        """X: (n, 52, h, w); given: letter indices. Posterior mean of PPCA from those letters."""
        L, h, w = self.shape
        W = self.pca.components_.reshape(-1, L, h * w)[:, given].reshape(len(self.pca.components_), -1)
        mu = self.pca.mean_.reshape(L, h * w)[given].ravel()
        s2 = max(self.pca.noise_variance_, 1e-6)
        A = W @ W.T / s2 + np.diag(1.0 / self.pca.explained_variance_)
        Xs = X[:, given].reshape(len(X), -1) - mu
        S = np.linalg.solve(A, W @ Xs.T / s2).T
        return np.clip(self.pca.inverse_transform(S), 0, 1).reshape(X.shape)


def nearest_predict(X, X_train, given):
    G, Gt = X[:, given].reshape(len(X), -1), X_train[:, given].reshape(len(X_train), -1)
    d = (G ** 2).sum(1)[:, None] - 2 * G @ Gt.T + (Gt ** 2).sum(1)[None]
    return X_train[np.argmin(d, axis=1)]


def vae_predict(model, X, given, device, batch=32):
    from vae_figures import decode, encode_all

    mask = torch.zeros(len(X), len(LETTERS), dtype=torch.bool)
    mask[:, given] = True
    return decode(model, encode_all(model, X, device, mask), device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", nargs="*", default=["vae_z32_b1", "vae_z32_b1_nopartial", "vae_z32_b1_fewshot"],
                    help="checkpoint groups (name without _s<seed>) to evaluate")
    ap.add_argument("--sets", type=int, default=N_SETS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "dml"])
    args = ap.parse_args()
    device = get_device(args.device)

    from analyze_latents import finished_checkpoints, group_of
    from vae_figures import load_model

    X_tr, _ = load_dataset(split="train")
    X_te, m_te = load_dataset(split="test")
    n, L, h, w = X_tr.shape
    rng = np.random.default_rng(SEED)
    letter_sets = {k: [np.sort(rng.choice(L, k, replace=False)) for _ in range(args.sets)] for k in KS}

    methods = {"mean": lambda X, g: np.broadcast_to(X_tr.mean(0), X.shape),
               "nearest": lambda X, g: nearest_predict(X, X_tr, g)}
    for d in PCA_DIMS:
        methods[f"PCA-{d}"] = PCAFewShot(X_tr.reshape(n, -1), d, (L, h, w)).predict
    models = {}
    for p in finished_checkpoints():
        if group_of(p.stem) in args.groups:
            models[p.stem] = load_model(p, device)[0]
            methods[p.stem] = (lambda m: (lambda X, g: vae_predict(m, X, g, device)))(models[p.stem])
    print(f"methods: {', '.join(methods)}", flush=True)

    rows = []
    for k in KS:
        for si, given in enumerate(letter_sets[k]):
            unseen = np.ones(L, bool)
            unseen[given] = False
            for name, fn in methods.items():
                mse, iou = scores(fn(X_te, given), X_te, unseen)
                rows.append(dict(method=name, group=group_of(name), k=k, set=si,
                                 letters="".join(LETTERS[i] for i in given), mse=mse, iou=iou))
        print(f"k = {k} done", flush=True)

    RES_DIR.mkdir(exist_ok=True)
    with open(RES_DIR / "q3_fewshot.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # mean over letter sets per method, then mean +- std over seeds per group
    groups = list(dict.fromkeys(r["group"] for r in rows))
    table = {}
    for metric in ["mse", "iou"]:
        print(f"\n{metric} on unseen test letters (mean over {args.sets} letter sets; +- = std over seeds)")
        print(f"{'method':>22} " + " ".join(f"{'k=' + str(k):>14}" for k in KS))
        for g in groups:
            names = sorted({r["method"] for r in rows if r["group"] == g})
            per_seed = np.array([[np.mean([r[metric] for r in rows if r["method"] == nm and r["k"] == k])
                                  for k in KS] for nm in names])
            table[(g, metric)] = (per_seed.mean(0), per_seed.std(0), len(names))
            m, s = per_seed.mean(0), per_seed.std(0)
            cells = [f"{a:.4f}+-{b:.4f}" if metric == "mse" else f"{a:.3f}+-{b:.3f}" for a, b in zip(m, s)]
            label = g if len(names) == 1 else f"{g} ({len(names)} seeds)"
            print(f"{label:>22} " + " ".join(f"{c:>14}" for c in cells))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, title in [(axes[0], "mse", "MSE per pixel on the unseen letters (lower is better)"),
                              (axes[1], "iou", "ink IoU on the unseen letters (higher is better)")]:
        for g in groups:
            m, s, nseeds = table[(g, metric)]
            style = "o-" if g.startswith("vae") else "s--"
            ax.errorbar(KS, m, s, fmt=style, capsize=3, label=g + (f" ({nseeds} seeds)" if nseeds > 1 else ""))
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels(KS)
        ax.set_xlabel("number of given letters k")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Few-shot alphabet generation on the {len(X_te)} test fonts, {args.sets} random letter sets per k")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q3_fewshot.png", dpi=140)
    plt.close(fig)

    # qualitative: three test fonts of different categories, EXAMPLE_GIVEN given
    given = np.array([LETTERS.index(c) for c in EXAMPLE_GIVEN])
    picks = []
    for cat in ["SANS_SERIF", "SERIF", "HANDWRITING", "DISPLAY"]:
        idx = np.flatnonzero(m_te["category"] == cat)
        if len(idx) and len(picks) < 3:
            picks.append(int(idx[np.random.default_rng(SEED).integers(len(idx))]))
    sub = X_te[picks]
    vae_name = next((nm for nm in models if group_of(nm) == "vae_z32_b1"), next(iter(models), None))
    show = {"original": sub, "PCA-128": methods["PCA-128"](sub, given), "nearest": methods["nearest"](sub, given)}
    if vae_name:
        show = {"original": sub, "VAE": methods[vae_name](sub, given), **{k: v for k, v in show.items() if k != "original"}}
    strip = lambda g: 1 - np.concatenate([g[LETTERS.index(c)] for c in EXAMPLE_GIVEN + EXAMPLE_SHOW], 1)
    img_rows, labels = [], []
    for i, fi in enumerate(picks):
        for name, P in show.items():
            img_rows.append(strip(P[i]))
            labels.append(f"{m_te['family'][fi]} ({m_te['style'][fi]})" if name == "original" else name)
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(img_rows) + 1))
    ax.imshow(np.concatenate(img_rows), cmap="gray", vmin=0, vmax=1)
    ax.axvline(len(EXAMPLE_GIVEN) * h - 0.5, color="#e4572e", lw=1.5)
    for i in range(1, len(picks)):
        ax.axhline(i * len(show) * h - 0.5, color="#888", lw=1)
    ax.set_yticks((np.arange(len(img_rows)) + 0.5) * h)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xticks((np.arange(len(EXAMPLE_GIVEN + EXAMPLE_SHOW)) + 0.5) * h)
    ax.set_xticklabels(list(EXAMPLE_GIVEN + EXAMPLE_SHOW))
    ax.set_title(f"test fonts: only '{EXAMPLE_GIVEN}' (left of the red line) is given, the rest is generated"
                 + (f"\nVAE = {vae_name}" if vae_name else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q3_examples.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved {RES_DIR / 'q3_fewshot.csv'}, {FIG_DIR / 'q3_fewshot.png'}, {FIG_DIR / 'q3_examples.png'}")


if __name__ == "__main__":
    main()
