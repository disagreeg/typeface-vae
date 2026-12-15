"""PCA baseline and first look at the data.

    python baseline_pca.py

Writes figures/data_overview.png and figures/pca_baseline.png, and prints the
test-set reconstruction error of glyph-level PCA for several d, the number the
VAE will later be compared with.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from common import FIG_DIR, LETTERS, load_dataset

SEED = 0
SHOW = "RagHn"  # letters used in the traversal figure
CAT_COLORS = {"SANS_SERIF": "#1f77b4", "SERIF": "#d62728", "DISPLAY": "#2ca02c",
              "HANDWRITING": "#9467bd", "MONOSPACE": "#ff7f0e"}


def strip(images, letters):
    """Concatenate the chosen letters of one font side by side (ink dark on white)."""
    return 1 - np.concatenate([images[LETTERS.index(c)] for c in letters], axis=1)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    X_train, m_train = load_dataset(split="train")
    X_test, _ = load_dataset(split="test")
    n_fonts, n_letters, h, w = X_train.shape
    print(f"train {X_train.shape}, test {X_test.shape}")

    # ---- Figure 1: what the data look like --------------------------------------
    rng = np.random.default_rng(SEED)
    pick = rng.choice(n_fonts, 10, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0, 0].imshow(np.concatenate([strip(X_train[i], "AaBbGgQqRrSs") for i in pick]), cmap="gray")
    axes[0, 0].set_title("(a) ten random training fonts")
    axes[0, 0].set_yticks((np.arange(10) + 0.5) * h)
    axes[0, 0].set_yticklabels([f"{m_train['family'][i]} ({m_train['style'][i]})" for i in pick], fontsize=8)
    axes[0, 0].set_xticks([])
    axes[1, 0].imshow(np.concatenate([1 - X_train.mean(0)[:26].reshape(26, h, w).transpose(1, 0, 2).reshape(h, -1),
                                      1 - X_train.mean(0)[26:].reshape(26, h, w).transpose(1, 0, 2).reshape(h, -1)]),
                      cmap="gray")
    axes[1, 0].set_title("(b) mean image of every letter over the training fonts")
    axes[1, 0].axis("off")
    cats, counts = np.unique(m_train["category"], return_counts=True)
    axes[0, 1].barh(cats, counts, color=[CAT_COLORS.get(c, "gray") for c in cats])
    axes[0, 1].set_xlabel("number of training fonts")
    axes[0, 1].set_title("(c) Google Fonts category")
    ink = X_train.mean(axis=(2, 3)) * 100
    axes[1, 1].hist(ink.mean(1), bins=40, color="#444")
    axes[1, 1].set_xlabel("mean ink coverage per font (% of pixels)")
    axes[1, 1].set_ylabel("number of fonts")
    axes[1, 1].set_title("(d) ink coverage, a proxy for weight")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "data_overview.png", dpi=150)
    plt.close(fig)

    # ---- Glyph-level PCA: one vector per letter image --------------------------
    G_train = X_train.reshape(-1, h * w)
    G_test = X_test.reshape(-1, h * w)
    pca_g = PCA(n_components=256, svd_solver="randomized", random_state=SEED).fit(G_train)
    print("\nGlyph-level PCA, test reconstruction (mean squared error per pixel):")
    for d in [2, 8, 16, 32, 64, 128, 256]:
        Z = (G_test - pca_g.mean_) @ pca_g.components_[:d].T
        R = Z @ pca_g.components_[:d] + pca_g.mean_
        print(f"  d = {d:3d}: MSE = {np.mean((G_test - R) ** 2):.4f}, "
              f"explained variance (train) = {pca_g.explained_variance_ratio_[:d].sum():.3f}")

    # ---- Font-level PCA: one vector per font (all 52 letters) -----------------
    F_train = X_train.reshape(n_fonts, -1)
    pca_f = PCA(n_components=50, svd_solver="randomized", random_state=SEED).fit(F_train)
    Z = pca_f.transform(F_train)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.2, 1.3]})
    ax = axes[0]
    ax.bar(np.arange(1, 51), pca_f.explained_variance_ratio_, color="#1f4e79")
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, 51), np.cumsum(pca_f.explained_variance_ratio_), color="#e4572e")
    ax2.set_ylabel("cumulative explained variance", color="#e4572e")
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio")
    ax.set_title("(a) font-level PCA, scree plot")

    ax = axes[1]
    for c in CAT_COLORS:
        sel = m_train["category"] == c
        if sel.any():
            ax.scatter(Z[sel, 0], Z[sel, 1], s=14, alpha=0.7, color=CAT_COLORS[c], label=c.lower().replace("_", " "))
    ax.set_xlabel(f"PC 1 ({100 * pca_f.explained_variance_ratio_[0]:.1f}% var.)")
    ax.set_ylabel(f"PC 2 ({100 * pca_f.explained_variance_ratio_[1]:.1f}% var.)")
    ax.set_title("(b) training fonts on the first two components")
    ax.legend(title="category (not used by PCA)", fontsize=8)

    ax = axes[2]
    rows = []
    for k in range(3):
        sd = np.sqrt(pca_f.explained_variance_[k])
        cells = []
        for t in np.linspace(-2, 2, 5):
            z = np.zeros(50)
            z[k] = t * sd
            font = np.clip(pca_f.inverse_transform(z[None])[0], 0, 1).reshape(n_letters, h, w)
            cells.append(strip(font, SHOW[:3]))
        rows.append(np.concatenate(cells, axis=1))
    ax.imshow(np.concatenate(rows), cmap="gray")
    ax.set_yticks((np.arange(3) + 0.5) * h)
    ax.set_yticklabels(["PC 1", "PC 2", "PC 3"])
    ax.set_xticks((np.arange(5) + 0.5) * w * 3)
    ax.set_xticklabels(["-2 sd", "-1 sd", "mean", "+1 sd", "+2 sd"])
    ax.set_title("(c) walking along each component")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_baseline.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {FIG_DIR / 'data_overview.png'} and {FIG_DIR / 'pca_baseline.png'}")


if __name__ == "__main__":
    main()
