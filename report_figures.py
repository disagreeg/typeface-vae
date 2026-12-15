"""Figures for the written report (report/figures/*.pdf), from the result tables and checkpoints.

    python report_figures.py               # all figures, about 2 min on CPU
    python report_figures.py --tables-only # only the charts drawn from results/*.csv

Run after the sweep, the ablation, analyze_latents.py and eval_fewshot.py (see
README). Every number is a mean over seeds 0, 1, 2 with the population
standard deviation over seeds (as in the README tables); PCA and factor
analysis are fitted once with seed 0.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import LETTERS, ROOT, label_table, load_dataset

OUT = ROOT / "report" / "figures"
RES = ROOT / "results"
CKPT = ROOT / "checkpoints"
BETAS = [0.5, 1, 2, 4, 8, 16, 64]
HANG = [LETTERS.index(c) for c in "Hang"]
C = dict(vae="#C23E1A", vae2="#F08A63", vae3="#7A1F0B", pca="#2D5BA8", pca2="#9DB3DA",
         fa="#1B7F5B", near="#8A8494", mean="#BBBBBB")
LAB = ["bold", "italic", "serif", "handwriting"]
LAB_C = {"bold": "#17161C", "italic": "#C23E1A", "serif": "#2D5BA8", "handwriting": "#1B7F5B"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})


def read_csv(name):
    import csv
    with open(RES / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def ms(values):
    v = np.asarray(values, float)
    return v.mean(), v.std()  # population std over seeds, as in the README


def beta_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BETAS)
    ax.set_xticklabels([f"{b:g}" for b in BETAS])
    ax.minorticks_off()
    ax.set_xlabel("KL weight β (log scale)")
    ax.grid(alpha=0.25)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


def pca_baselines():
    """Font-level PCA with d = 32: test MSE from all 52 letters and from 'Hang' (PPCA posterior)."""
    from sklearn.decomposition import PCA

    from eval_fewshot import PCAFewShot

    X_tr, _ = load_dataset(split="train")
    X_te, _ = load_dataset(split="test")
    F = X_tr.reshape(len(X_tr), -1)
    pca = PCA(n_components=32, svd_solver="randomized", random_state=0).fit(F)
    # not clipped to [0, 1], as in vae_figures.py (clipping lowers it from 0.0096 to 0.0093)
    R = pca.inverse_transform(pca.transform(X_te.reshape(len(X_te), -1)))
    full = float(np.mean((R - X_te.reshape(len(X_te), -1)) ** 2))
    pred = PCAFewShot(F, 32, X_tr.shape[1:]).predict(X_te, HANG)
    unseen = [i for i in range(52) if i not in HANG]
    few = float(np.mean((pred[:, unseen] - X_te[:, unseen]) ** 2))
    return full, few


# ---------------------------------------------------------------- charts from the result tables

def fig_sweep(pca_full, pca_few):
    rows = read_csv("sweep.csv")
    by = {b: [r for r in rows if r["beta"] == b] for b in BETAS}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))

    ax = axes[0]
    for key, col, lab, base in [("test_mse", C["vae"], "VAE, all 52 letters given", pca_full),
                                ("test_mse_few", C["vae2"], "VAE, only “Hang” given", pca_few)]:
        m, s = zip(*[ms([r[key] for r in by[b]]) for b in BETAS])
        ax.errorbar(BETAS, m, yerr=s, color=col, marker="o", ms=3.5, capsize=2.5, lw=1.4, label=lab)
        ax.axhline(base, color=col, ls="--", lw=1)
    ax.plot([], [], color="grey", ls="--", lw=1, label="PCA, d = 32, same input")
    ax.set_ylabel("test MSE per pixel")
    ax.set_title("(a) test error")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_ylim(0.0085, 0.0158)
    beta_axis(ax)

    ax = axes[1]
    for key, col, lab in [("active", "#8A8494", "KL > 0.01 nats"), ("dims_kl01", C["vae2"], "KL > 0.1 nats"),
                          ("dims_kl05", C["vae"], "KL > 0.5 nats")]:
        m, s = zip(*[ms([r[key] for r in by[b]]) for b in BETAS])
        ax.errorbar(BETAS, m, yerr=s, color=col, marker="o", ms=3.5, capsize=2.5, lw=1.4, label=lab)
    ax.set_ylabel("dimensions in use (of 32)")
    ax.set_ylim(0, 34)
    ax.set_title("(b) dimensions in use")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    beta_axis(ax)

    ax = axes[2]
    m, s = zip(*[ms([r["val_kl"] for r in by[b]]) for b in BETAS])
    ax.errorbar(BETAS, m, yerr=s, color=C["vae"], marker="o", ms=3.5, capsize=2.5, lw=1.4)
    ax.set_yscale("log")
    ax.set_ylabel("KL per font (nats, log scale)")
    ax.set_title("(c) KL per font")
    beta_axis(ax)
    fig.tight_layout(w_pad=2.0)
    save(fig, "sweep")


def fig_latent():
    rows = read_csv("q1_latents.csv")
    groups = [("vae_z32_b1", "VAE β=1"), ("vae_z32_b4", "VAE β=4"), ("vae_z32_b16", "VAE β=16"),
              ("vae_z32_b64", "VAE β=64"), ("PCA_d32", "PCA"), ("FA-varimax_d32", "FA + varimax")]
    cols = [C["vae2"], C["vae"], C["vae3"], "#4A0F03", C["pca"], C["fa"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.7, 1]))

    ax = axes[0]
    w = 0.13
    x = np.arange(len(LAB))
    for j, ((g, name), col) in enumerate(zip(groups, cols)):
        sel = [r for r in rows if r["group"] == g]
        m, s = zip(*[ms([r[f"auc_{l}"] for r in sel]) for l in LAB])
        ax.bar(x + (j - 2.5) * w, m, w, yerr=s if len(sel) > 1 else None, color=col, capsize=1.5,
               error_kw=dict(lw=0.8), label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(LAB)
    ax.set_ylim(0.85, 1.005)
    ax.set_ylabel("probe ROC AUC (val + test fonts)")
    ax.set_xlabel("font property")
    ax.set_title("(a) linear probe: property readable from the code?")
    ax.legend(ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    names, m_, s_ = [], [], []
    for g, name in groups:
        sel = [r for r in rows if r["group"] == g]
        m, s = ms([r["mig"] for r in sel])
        names.append(name)
        m_.append(m)
        s_.append(s if len(sel) > 1 else 0)
    y = np.arange(len(names))[::-1]
    ax.barh(y, m_, xerr=s_, color=cols, capsize=2, error_kw=dict(lw=0.8))
    for yi, mi, si in zip(y, m_, s_):
        ax.text(mi + si + 0.006, yi, f"{mi:.2f}" + (f" ± {si:.2f}" if si else ""), va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 0.3)
    ax.set_xlabel("MIG, mean over the 4 properties (0 to 1)")
    ax.set_title("(b) is each property on one axis?")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(w_pad=1.5)
    save(fig, "latent")


def fig_fewshot():
    rows = read_csv("q3_fewshot.csv")
    ks = sorted({int(r["k"]) for r in rows})
    methods = [("mean", "mean training font", C["mean"], "--", "s"),
               ("nearest", "nearest training font", C["near"], "--", "s"),
               ("PCA-32", "Bayesian PCA, d = 32", C["pca2"], "-", "s"),
               ("PCA-128", "Bayesian PCA, d = 128", C["pca"], "-", "s"),
               ("vae_z32_b1", "VAE β=1", C["vae"], "-", "o"),
               ("vae_z32_b1_fewshot", "VAE β=1, few-shot training", C["vae2"], "-", "o"),
               ("vae_z32_b1_nopartial", "VAE β=1, no hidden letters", C["vae3"], ":", "o")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, key, ylab, title in [(axes[0], "mse", "MSE per pixel on unseen letters", "(a) pixel error (lower is better)"),
                                 (axes[1], "iou", "ink IoU on unseen letters (0 to 1)", "(b) ink overlap (higher is better)")]:
        for g, name, col, ls, mk in methods:
            m_, s_ = [], []
            for k in ks:
                sel = [r for r in rows if r["group"] == g and int(r["k"]) == k]
                per_method = {}
                for r in sel:  # mean over the 5 letter sets for each seed, then over seeds
                    per_method.setdefault(r["method"], []).append(r[key])
                m, s = ms([np.mean(v) for v in per_method.values()])
                m_.append(m)
                s_.append(s)
            ax.errorbar(ks, m_, yerr=s_ if g.startswith("vae") else None, color=col, ls=ls, marker=mk,
                        ms=3.2, capsize=2, lw=1.3, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("number of given letters k (log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylim(0.007, 0.03)
    axes[0].annotate("no hidden letters:\n0.054 at k = 1", xy=(1.05, 0.0295), fontsize=7, color=C["vae3"], va="top")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout(w_pad=1.5)
    save(fig, "fewshot")


def fig_ablation():
    rows = read_csv("ablation.csv")
    variants = [("baseline (z32, partial 0.5)", "full model (z = 32, half the batch\nshows 1–52 random letters)"),
                ("no partial-glyph training", "no hidden letters in training"),
                ("few-shot training", "mostly hidden letters\n(90 %, log-uniform k)"),
                ("z = 8", "smaller code, z = 8"),
                ("z = 64", "larger code, z = 64")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    y = np.arange(len(variants))[::-1]
    for ax, key, title, xlim in [(axes[0], "test_mse", "(a) all 52 letters given", (0.0092, 0.0118)),
                                 (axes[1], "test_mse_few", "(b) only “Hang” given, 48 unseen letters", (0.0, 0.055))]:
        m_, s_ = zip(*[ms([r[key] for r in rows if r["variant"] == v]) for v, _ in variants])
        cols = [C["vae"]] + ["#55505E"] * (len(variants) - 1)
        for yi, mi, si, ci in zip(y, m_, s_, cols):
            ax.errorbar(mi, yi, xerr=si, fmt="o", color=ci, ms=5, capsize=3, lw=1.2)
            ax.text(mi + si + (xlim[1] - xlim[0]) * 0.03, yi, f"{mi:.4f} ± {si:.4f}", va="center", fontsize=7)
        ax.axvline(m_[0], color=C["vae"], lw=0.8, ls=":")
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_ylim(-0.6, len(variants) - 0.4)
        ax.set_xlabel("test MSE per pixel, mean ± std (3 seeds)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n for _, n in variants], fontsize=7.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "ablation")


# ---------------------------------------------------------------- glyph pictures (need checkpoints)

def glyph_rows(ax, rows, row_labels, col_ticks=None, col_labels=None, given=0, xlabel=None, sep=None):
    """Show stacked glyph strips (each (64, W) ink in [0, 1]) with labelled rows and columns."""
    img = 1 - np.concatenate(rows, axis=0)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    h = rows[0].shape[0]
    ax.set_yticks([h * i + h / 2 for i in range(len(rows))])
    ax.set_yticklabels(row_labels)
    if col_ticks is not None:
        ax.set_xticks(col_ticks)
        ax.set_xticklabels(col_labels)
    else:
        ax.set_xticks([])
    if given:
        ax.axvline(given - 0.5, color=C["vae"], lw=1.2)
    for s in sep or []:
        ax.axhline(s * h - 0.5, color="#999999", lw=0.6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    if xlabel:
        ax.set_xlabel(xlabel)


def strip(G, letters):
    return np.concatenate([G[LETTERS.index(c)] for c in letters], axis=1)


def fig_pictures():
    import torch
    from sklearn.decomposition import PCA

    from eval_fewshot import PCAFewShot, nearest_predict
    from slide_figures import index_of
    from vae_figures import decode, encode_all, load_model

    dev = torch.device("cpu")
    torch.manual_seed(0)
    X_tr, m_tr = load_dataset(split="train")
    X_te, m_te = load_dataset(split="test")
    vae, _ = load_model(CKPT / "vae_z32_b1_s0.pt", dev)
    vae_fs, _ = load_model(CKPT / "vae_z32_b1_s0_fewshot.pt", dev)
    show = "HangBEQRSbdeqy"
    ticks = [64 * i + 32 for i in range(len(show))]

    # reconstruction of two test fonts
    rows, labels = [], []
    for fam in ["Bitter", "Titan One"]:
        x = X_te[[index_of(m_te, fam)]]
        mask = torch.zeros(1, 52, dtype=torch.bool)
        mask[0, HANG] = True
        full = decode(vae, encode_all(vae, x, dev), dev)[0]
        few = decode(vae, encode_all(vae, x, dev, mask), dev)[0]
        rows += [strip(x[0], show), strip(full, show), strip(few, show)]
        labels += [f"{fam}: real", "VAE, all 52 given", "VAE, “Hang” given"]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    glyph_rows(ax, rows, labels, ticks, list(show), given=4 * 64, sep=[3],
               xlabel="letter (left of the red line: the four letters given in the bottom row of each block)")
    save(fig, "recon")

    # attribute directions, VAE vs PCA-32
    n = len(X_tr)
    F = X_tr.reshape(n, -1)
    pca = PCA(n_components=32, svd_solver="randomized", random_state=0).fit(F)
    y = label_table(m_tr)
    Zv, Zp = encode_all(vae, X_tr, dev), pca.transform(F)
    steps = np.linspace(-1.5, 1.5, 7)
    rows, labels = [], []
    for lab in ["bold", "italic", "serif", "handwriting"]:
        for kind, Zs in [("VAE", Zv), ("PCA", Zp)]:
            delta = Zs[y[lab] == 1].mean(0) - Zs[y[lab] == 0].mean(0)
            path = np.stack([Zs.mean(0) + t * delta for t in steps]).astype(np.float32)
            G = decode(vae, path, dev) if kind == "VAE" else np.clip(pca.inverse_transform(path), 0, 1).reshape(7, 52, 64, 64)
            rows.append(np.concatenate([strip(g, "Rag") for g in G], axis=1))
            labels.append(f"{lab}, {kind}")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    glyph_rows(ax, rows, labels, [192 * i + 96 for i in range(7)], [f"{t:+.1f}".replace("+0.0", "0") for t in steps],
               sep=[2, 4, 6], xlabel="step t along the property direction: code = mean code + t × (mean with property − mean without)")
    save(fig, "directions")

    # few-shot examples
    pcafs = PCAFewShot(F, 128, X_tr.shape[1:])
    rows, labels = [], []
    mask = torch.zeros(1, 52, dtype=torch.bool)
    mask[0, HANG] = True
    for fam in ["Nanum Myeongjo", "Licorice"]:
        x = X_te[[index_of(m_te, fam)]]
        v = decode(vae_fs, encode_all(vae_fs, x, dev, mask), dev)[0]
        p = pcafs.predict(x, HANG)[0]
        nn = nearest_predict(x, X_tr, HANG)[0]
        rows += [strip(g, show) for g in (x[0], v, p, nn)]
        labels += [f"{fam}: real", "VAE, few-shot training", "Bayesian PCA, d = 128", "nearest training font"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    glyph_rows(ax, rows, labels, ticks, list(show), given=4 * 64, sep=[4],
               xlabel="letter (only the four letters left of the red line are given; the rest is generated)")
    save(fig, "fewshot_examples")


# ---------------------------------------------------------------- data and linear baselines (redrawn at report size)

CATS = [("SANS_SERIF", "sans serif", "#2D5BA8"), ("SERIF", "serif", "#C23E1A"), ("DISPLAY", "display", "#1B7F5B"),
        ("HANDWRITING", "handwriting", "#A35BB5"), ("MONOSPACE", "monospace", "#E0A100")]


def fig_baselines():
    """The data overview and the font-level PCA / FA figures, as in baseline_pca.py and baseline_fa.py
    (same fits, same seed), with report-sized fonts."""
    from sklearn.decomposition import PCA, FactorAnalysis

    from baseline_fa import varimax
    from common import corr_matrix

    X_tr, m_tr = load_dataset(split="train")
    n, L, h, w = X_tr.shape

    # data overview
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[2.2, 1], hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    pick = np.random.default_rng(0).choice(n, 10, replace=False)
    glyph_rows(ax, [strip(X_tr[i], "AaBbGgQqRrSs") for i in pick],
               [f"{m_tr['family'][i]} ({m_tr['style'][i]})" for i in pick])
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title("(a) ten random training fonts")
    ax = fig.add_subplot(gs[1, 0])
    mean = X_tr.mean(0)
    glyph_rows(ax, [np.concatenate(list(mean[:26]), axis=1), np.concatenate(list(mean[26:]), axis=1)],
               ["A–Z", "a–z"])
    ax.set_title("(b) mean image of every letter (456 training fonts)")
    ax = fig.add_subplot(gs[0, 1])
    counts = [int((m_tr["category"] == c).sum()) for c, _, _ in CATS]
    ax.barh([lab for _, lab, _ in CATS][::-1], counts[::-1], color=[col for _, _, col in CATS][::-1])
    for i, v in enumerate(counts[::-1]):
        ax.text(v + 3, i, str(v), va="center", fontsize=7.5)
    ax.set_xlim(0, max(counts) * 1.2)
    ax.set_xlabel("number of training fonts")
    ax.set_title("(c) Google Fonts category")
    ax = fig.add_subplot(gs[1, 1])
    ink = X_tr.mean(axis=(1, 2, 3)) * 100
    ax.hist(ink, bins=30, color="#55505E")
    ax.set_xlabel("mean ink per font (% of pixels)")
    ax.set_ylabel("number of fonts")
    ax.set_title("(d) ink coverage (weight proxy)")
    save(fig, "data_overview")

    # font-level PCA
    F = X_tr.reshape(n, -1)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=0).fit(F)
    Z = pca.transform(F)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.55, wspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    k = np.arange(1, 51)
    ax.bar(k, pca.explained_variance_ratio_ * 100, color=C["pca"], width=0.8)
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance (%)", color=C["pca"])
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(k, np.cumsum(pca.explained_variance_ratio_) * 100, color=C["vae"], lw=1.5)
    ax2.set_ylabel("cumulative (%)", color=C["vae"])
    ax2.set_ylim(0, 100)
    ax.set_title("(a) variance per component")
    ax = fig.add_subplot(gs[0, 1])
    for c, lab, col in CATS:
        sel = m_tr["category"] == c
        ax.scatter(Z[sel, 0], Z[sel, 1], s=7, alpha=0.75, color=col, label=lab, lw=0)
    ax.set_xlabel(f"PC 1 score ({100 * pca.explained_variance_ratio_[0]:.1f} % of variance)")
    ax.set_ylabel(f"PC 2 score ({100 * pca.explained_variance_ratio_[1]:.1f} %)")
    ax.set_title("(b) training fonts on PC 1 and PC 2")
    ax.legend(title="category (not used by PCA)", fontsize=6.5, title_fontsize=7, frameon=False,
              loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.5)
    ax = fig.add_subplot(gs[1, :])
    steps = np.linspace(-2, 2, 5)
    rows = []
    for j in range(3):
        cells = []
        for t in steps:
            z = np.zeros(50)
            z[j] = t * np.sqrt(pca.explained_variance_[j])
            cells.append(strip(np.clip(pca.inverse_transform(z[None])[0], 0, 1).reshape(L, h, w), "RagHn"))
        rows.append(np.concatenate(cells, axis=1))
    glyph_rows(ax, rows, ["PC 1", "PC 2", "PC 3"], [(i + 0.5) * 5 * w for i in range(5)],
               ["−2 sd", "−1 sd", "mean font", "+1 sd", "+2 sd"],
               xlabel="score on the component, in standard deviations of that score")
    for i in range(1, 5):
        ax.axvline(i * 5 * w - 0.5, color="#999999", lw=0.6)
    ax.set_title("(c) the mean font moved along each of the first three components")
    save(fig, "pca_baseline")

    # font-level FA + varimax on the first 64 PCA scores (as baseline_fa.py)
    labels = label_table(m_tr)
    pca64 = PCA(n_components=64, svd_solver="randomized", random_state=0).fit(F)
    S = pca64.transform(F)
    fa = FactorAnalysis(n_components=8, max_iter=1000, tol=1e-4, random_state=0).fit(S)
    W_pix = fa.components_ @ pca64.components_
    R = varimax(W_pix.T)
    W_rot = R.T @ W_pix
    c_fa = corr_matrix(fa.transform(S) @ R, labels)
    rows, names = [], []
    for lab in LAB:
        j = int(np.argmax(np.abs(c_fa[lab])))
        sign = np.sign(c_fa[lab][j])
        cells = [strip(np.clip(pca64.mean_ + fa.mean_ @ pca64.components_ + sign * t * W_rot[j], 0, 1).reshape(L, h, w),
                       "RagHn") for t in steps]
        rows.append(np.concatenate(cells, axis=1))
        names.append(f"{lab}: {'−' if sign < 0 else ''}F{j + 1}, |r| = {abs(c_fa[lab][j]):.2f}")
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    glyph_rows(ax, rows, names, [(i + 0.5) * 5 * w for i in range(5)], ["−2", "−1", "0 (mean font)", "+1", "+2"],
               xlabel="value of the factor (factors are N(0, 1); sign chosen so that right = more of the label)")
    for i in range(1, 5):
        ax.axvline(i * 5 * w - 0.5, color="#999999", lw=0.6)
    save(fig, "fa_baseline")


# ---------------------------------------------------------------- LaTeX tables (report/tables/*.tex)

def pm(m, s, d=4, bold=False):
    t = f"{m:.{d}f} \\pm {s:.{d}f}" if s is not None else f"{m:.{d}f}"
    return f"$\\mathbf{{{t}}}$" if bold else f"${t}$"


def write_table(name, lines):
    out = ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("table", name)


def tables(pca_full, pca_few):
    # beta sweep
    rows = read_csv("sweep.csv")
    L = []
    stats = {b: {k: ms([r[k] for r in rows if r["beta"] == b])
                 for k in ["test_mse", "test_mse_few", "val_kl", "dims_kl01", "dims_kl05"]} for b in BETAS}
    best = {k: min(BETAS, key=lambda b: stats[b][k][0]) for k in ["test_mse", "test_mse_few"]}
    for b in BETAS:
        s = stats[b]
        L.append(f"{b:g} & {pm(*s['test_mse'], bold=best['test_mse'] == b)} & {pm(*s['test_mse_few'], bold=best['test_mse_few'] == b)}"
                 f" & {pm(*s['val_kl'], d=1)} & {pm(*s['dims_kl01'], d=1)} & {pm(*s['dims_kl05'], d=1)} \\\\")
    L.append("\\midrule")
    L.append(f"PCA, $d=32$ & {pm(pca_full, None)} & {pm(pca_few, None)} & -- & -- & -- \\\\")
    write_table("sweep", L)

    # latent space
    rows = read_csv("q1_latents.csv")
    L = []
    for g, name in [("PCA_d32", "PCA, $d=32$"), ("FA-varimax_d32", "FA + varimax, $d=32$"),
                    ("vae_z32_b1", "VAE $\\beta=1$"), ("vae_z32_b4", "VAE $\\beta=4$"),
                    ("vae_z32_b16", "VAE $\\beta=16$"), ("vae_z32_b64", "VAE $\\beta=64$")]:
        sel = [r for r in rows if r["group"] == g]
        cells = []
        for k in [f"auc_{l}" for l in LAB] + ["mig"]:
            m, s = ms([r[k] for r in sel])
            cells.append(pm(m, s if len(sel) > 1 else None, d=2, bold=(k == "mig" and g.startswith("FA"))))
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if g.startswith("FA"):
            L.append("\\midrule")
    write_table("latent", L)

    # few-shot: VAE std over seeds (after averaging the 5 letter sets), the others std over the 5 letter sets
    rows = read_csv("q3_fewshot.csv")
    ks = [1, 4, 16, 32]  # all six k are in the figure
    L = []
    res = {}
    for g, name in [("mean", "mean training font"), ("nearest", "nearest training font"),
                    ("PCA-32", "Bayesian PCA, $d=32$"), ("PCA-128", "Bayesian PCA, $d=128$"),
                    ("vae_z32_b1", "VAE $\\beta=1$"), ("vae_z32_b16", "VAE $\\beta=16$"),
                    ("vae_z8_b1", "VAE $\\beta=1$, $z=8$"), ("vae_z32_b1_fewshot", "VAE $\\beta=1$, few-shot training"),
                    ("vae_z32_b1_nopartial", "VAE $\\beta=1$, no hidden letters")]:
        res[name] = []
        for k in ks:
            sel = [r for r in rows if r["group"] == g and int(r["k"]) == k]
            if g.startswith("vae"):
                per = {}
                for r in sel:
                    per.setdefault(r["method"], []).append(r["mse"])
                res[name].append(ms([np.mean(v) for v in per.values()]))
            else:
                res[name].append(ms([r["mse"] for r in sel]))
    for j in range(len(ks)):
        bestname = min(res, key=lambda n: res[n][j][0])
        for n in res:
            res[n][j] = (*res[n][j], n == bestname)
    for n, vals in res.items():
        L.append(f"{n} & " + " & ".join(pm(m, s, bold=b) for m, s, b in vals) + " \\\\")
        if n == "Bayesian PCA, $d=128$":
            L.append("\\midrule")
    write_table("fewshot", L)

    # ablation
    rows = read_csv("ablation.csv")
    L = []
    base = {k: ms([r[k] for r in rows if r["variant"].startswith("baseline")])[0] for k in ["test_mse", "test_mse_few"]}
    for v, name in [("baseline (z32, partial 0.5)", "full model"), ("no partial-glyph training", "no hidden letters ($p=0$)"),
                    ("few-shot training", "mostly hidden ($p=0.9$, log-unif.\\ $k$)"),
                    ("z = 8", "latent size $z=8$"), ("z = 64", "latent size $z=64$")]:
        sel = [r for r in rows if r["variant"] == v]
        a, b, kl = ms([r["test_mse"] for r in sel]), ms([r["test_mse_few"] for r in sel]), ms([r["val_kl"] for r in sel])
        delta = lambda x: "$0.0000$" if abs(x) < 5e-5 else f"${x:+.4f}$"
        da = "--" if v.startswith("baseline") else delta(a[0] - base["test_mse"])
        db = "--" if v.startswith("baseline") else delta(b[0] - base["test_mse_few"])
        L.append(f"{name} & {pm(*a)} & {da} & {pm(*b)} & {db} & {pm(*kl, d=0)} \\\\")
    write_table("ablation", L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    pca_full, pca_few = pca_baselines()
    print(f"font-level PCA d=32: test MSE {pca_full:.4f} (all 52), {pca_few:.4f} (from 'Hang')")
    tables(pca_full, pca_few)
    fig_sweep(pca_full, pca_few)
    fig_latent()
    fig_fewshot()
    fig_ablation()
    fig_baselines()
    if not args.tables_only:
        fig_pictures()


if __name__ == "__main__":
    main()
