"""Factor analysis baseline, next to PCA.

    python baseline_fa.py               # d = 2 ... 128, about 5 min on a laptop CPU
    python baseline_fa.py --max-d 256   # also d = 256 (several more minutes)

Glyph level: FactorAnalysis is fitted on the training glyphs (one 64 x 64 image
= one sample) for each latent size d, and the test glyphs are reconstructed.
Two reconstructions are reported for FA:

  posterior  x_hat = mean + E[z | x] W     (what the generative model gives)
  subspace   least-squares projection onto the span of W (rows of components_),
             i.e. how good the FA subspace is, without the shrinkage of E[z | x]

PCA at the same d is recomputed here so that the table compares directly; its
numbers match baseline_pca.py.

Font level: one sample = one whole font (52 letters, 212,992 pixels). With
only 456 training fonts, FA directly on pixels is ill-posed (near-constant
border pixels get almost zero noise variance and dominate the fit), so FA is
fitted on the first 64 font-level PCA scores (77 % of the variance). Its
loadings are mapped back to pixels and varimax-rotated there, which pushes
factors towards "one factor = one thing". Each factor and each PCA component
is correlated with labels the models never see (bold, italic, serif,
handwriting), the same check the VAE latents get for Q1.

Writes figures/fa_baseline.png.
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, FactorAnalysis

from common import FIG_DIR, LETTERS, corr_matrix, label_table, load_dataset

SEED = 0
SHOW = "RagHn"
N_FONT_FACTORS = 8


def varimax(L, iters=500, tol=1e-8):
    """Orthogonal varimax rotation of a loading matrix L (p, k); returns R (k, k)."""
    p, k = L.shape
    R, crit = np.eye(k), 0.0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr * (Lr ** 2).sum(0) / p))
        R = u @ vt
        if s.sum() < crit * (1 + tol):
            break
        crit = s.sum()
    return R


def strip(images, letters):
    return 1 - np.concatenate([images[LETTERS.index(c)] for c in letters], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-d", type=int, default=128)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--font-only", action="store_true", help="skip the slow glyph-level part")
    args = ap.parse_args()

    FIG_DIR.mkdir(exist_ok=True)
    X_train, m_train = load_dataset(split="train")
    X_test, _ = load_dataset(split="test")
    n_fonts, n_letters, h, w = X_train.shape
    G_train = X_train.reshape(-1, h * w)
    G_test = X_test.reshape(-1, h * w)
    ds = [] if args.font_only else [d for d in [2, 8, 16, 32, 64, 128, 256] if d <= args.max_d]

    # ---- Glyph level: PCA vs FA at the same d ------------------------------------
    rows = []
    if ds:
        pca_g = PCA(n_components=max(ds), svd_solver="randomized", random_state=SEED).fit(G_train)
        print("Glyph-level test reconstruction, mean squared error per pixel")
        print(f"{'d':>5} {'PCA':>8} {'FA post.':>9} {'FA subsp.':>10} {'FA iters':>9} {'fit s':>6}")
    for d in ds:
        Z = (G_test - pca_g.mean_) @ pca_g.components_[:d].T
        mse_pca = np.mean((G_test - (Z @ pca_g.components_[:d] + pca_g.mean_)) ** 2)

        t0 = time.time()
        fa = FactorAnalysis(n_components=d, max_iter=args.max_iter, random_state=SEED).fit(G_train)
        fit_s = time.time() - t0
        W = fa.components_                                   # (d, 4096)
        R_post = fa.transform(G_test) @ W + fa.mean_
        Q, _ = np.linalg.qr(W.T)                             # orthonormal basis of span(W)
        R_sub = ((G_test - fa.mean_) @ Q) @ Q.T + fa.mean_
        mse_post = np.mean((G_test - R_post) ** 2)
        mse_sub = np.mean((G_test - R_sub) ** 2)
        rows.append((d, mse_pca, mse_post, mse_sub))
        print(f"{d:5d} {mse_pca:8.4f} {mse_post:9.4f} {mse_sub:10.4f} {fa.n_iter_:9d} {fit_s:6.0f}",
              flush=True)

    # ---- Font level: varimax FA vs PCA, correlated with held-out labels ----------
    F_train = X_train.reshape(n_fonts, -1)
    labels = label_table(m_train)
    pca_s = PCA(n_components=64, svd_solver="randomized", random_state=SEED).fit(F_train)
    S = pca_s.transform(F_train)
    fa_f = FactorAnalysis(n_components=N_FONT_FACTORS, max_iter=1000, tol=1e-4, random_state=SEED).fit(S)
    W_pix = fa_f.components_ @ pca_s.components_           # (k, pixels): x = mean + z W_pix
    R = varimax(W_pix.T)
    W_rot = R.T @ W_pix                                    # rotated loadings, z_rot = z R ~ N(0, I)
    Z_fa = fa_f.transform(S) @ R
    Z_pca = S[:, :N_FONT_FACTORS]
    c_pca, c_fa = corr_matrix(Z_pca, labels), corr_matrix(Z_fa, labels)

    print(f"\nFont level, {N_FONT_FACTORS} components, best |correlation| with each label")
    print("(label not used for fitting; train fonts)")
    print(f"{'label':>12} {'PCA':>12} {'FA varimax':>12}")
    for name in labels:
        kp, kf = np.argmax(np.abs(c_pca[name])), np.argmax(np.abs(c_fa[name]))
        print(f"{name:>12} {abs(c_pca[name][kp]):6.2f} (PC{kp + 1}) {abs(c_fa[name][kf]):6.2f} (F{kf + 1})")

    # ---- Figure --------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    r = np.array(rows).reshape(-1, 4)
    ax.plot(r[:, 0], r[:, 1], "o-", label="PCA")
    ax.plot(r[:, 0], r[:, 2], "s-", label="FA, posterior mean")
    ax.plot(r[:, 0], r[:, 3], "^--", label="FA, projection on its subspace")
    if rows:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    ax.set_xlabel("latent size d")
    ax.set_ylabel("test MSE per pixel")
    ax.set_title("(a) glyph-level reconstruction of test fonts")
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    cells_rows, ylabels = [], []
    for name in labels:                      # the factor most tied to each label,
        k = int(np.argmax(np.abs(c_fa[name])))  # signed so that + means "more of it"
        sign = np.sign(c_fa[name][k])
        cells = []
        for t in np.linspace(-2, 2, 5):
            font = np.clip(pca_s.mean_ + fa_f.mean_ @ pca_s.components_ + sign * t * W_rot[k], 0, 1)
            cells.append(strip(font.reshape(n_letters, h, w), SHOW[:3]))
        cells_rows.append(np.concatenate(cells, axis=1))
        ylabels.append(f"{'-' if sign < 0 else ''}F{k + 1}\n{name} |r|={abs(c_fa[name][k]):.2f}")
    ax.imshow(np.concatenate(cells_rows), cmap="gray")
    ax.set_yticks((np.arange(len(labels)) + 0.5) * h)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xticks((np.arange(5) + 0.5) * w * 3)
    ax.set_xticklabels(["-2", "-1", "0", "+1", "+2"])
    ax.set_xlabel("factor value (factors are N(0, 1))")
    ax.set_title("(b) font-level FA (8 factors, varimax): the factor most tied to each label")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fa_baseline.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {FIG_DIR / 'fa_baseline.png'}")


if __name__ == "__main__":
    main()
