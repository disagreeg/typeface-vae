"""Q1 / Q2: which latent directions mean weight, slant, serifs?

    python analyze_latents.py                       # every finished checkpoint + PCA / FA
    python analyze_latents.py --figure checkpoints/vae_z32_b4_s0.pt

For every representation of a font (the VAE posterior mean z of each finished
run in checkpoints/, and font-level PCA and FA-varimax with the same number of
dimensions) it measures, with labels the models never saw:

  auc_<label>   linear probe: logistic regression on the standardised latents,
                fitted on the train fonts, ROC AUC on the held-out fonts
                (val + test, 210 fonts; nothing is tuned on them). "Is the
                information there, linearly?"
  ink_r2        ridge regression of the mean ink coverage (a continuous
                weight proxy) from the latents, R^2 on the held-out fonts
  r_<label>     best |correlation| of ONE latent dim with the label (train).
                "Does one axis carry it?"
  mig           mutual information gap (Chen et al. 2018), averaged over the 4
                binary labels: (MI of the best dim - MI of the second best) /
                H(label), dims discretised into 10 quantile bins (train fonts).
                1 = one dim carries the label alone, 0 = spread out.

Writes results/q1_latents.csv, prints mean +- std over seeds for every run
group, draws figures/q1_summary.png and, with --figure, a traversal along the
attribute vector of each label (mean latent of fonts with the label minus mean
of fonts without it, added to the average font) for a VAE next to the same for
PCA (figures/q1_directions_<name>.png).
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from baseline_fa import varimax
from common import FIG_DIR, LETTERS, ROOT, get_device, label_table, load_dataset

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
LABELS = ["bold", "italic", "serif", "handwriting"]
SEED = 0
TRAV = "Rag"


def finished_checkpoints():
    """Best-validation checkpoints of runs that completed (history file written)."""
    return sorted(p for p in CKPT_DIR.glob("vae_*.pt")
                  if not p.stem.endswith("_last") and (CKPT_DIR / f"{p.stem}_history.json").exists())


def group_of(name):
    return re.sub(r"_s\d+", "", name)


def mig(Z, y, bins=10):
    """Mutual information gap of binary label y over the columns of Z."""
    h = mutual_info_score(y, y)
    mis = []
    for j in range(Z.shape[1]):
        edges = np.unique(np.quantile(Z[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        mis.append(mutual_info_score(y, np.digitize(Z[:, j], edges)))
    top = np.sort(mis)[::-1]
    return (top[0] - top[1]) / h


def metrics(Z_tr, Z_ho, m_tr, m_ho, ink_tr, ink_ho):
    """All Q1 numbers for one representation. Z_tr / Z_ho: train / held-out latents."""
    keep = Z_tr.std(0) > 1e-6
    Z_tr, Z_ho = Z_tr[:, keep], Z_ho[:, keep]
    sc = StandardScaler().fit(Z_tr)
    S_tr, S_ho = sc.transform(Z_tr), sc.transform(Z_ho)
    y_tr, y_ho = label_table(m_tr), label_table(m_ho)
    out = {}
    for lab in LABELS:
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(S_tr, y_tr[lab])
        out[f"auc_{lab}"] = roc_auc_score(y_ho[lab], clf.decision_function(S_ho))
    out["ink_r2"] = Ridge(alpha=1.0).fit(S_tr, ink_tr).score(S_ho, ink_ho)
    for lab in LABELS:
        y = y_tr[lab]
        r = (S_tr * ((y - y.mean()) / y.std())[:, None]).mean(0)
        out[f"r_{lab}"] = float(np.abs(r).max())
    out["mig"] = float(np.mean([mig(Z_tr, y_tr[lab].astype(int)) for lab in LABELS]))
    return out


class LinearBaselines:
    """Font-level PCA and FA-varimax with d dims, fitted on the train fonts."""

    def __init__(self, F_tr, d):
        self.pca = PCA(n_components=d, svd_solver="randomized", random_state=SEED).fit(F_tr)
        self.pca64 = PCA(n_components=64, svd_solver="randomized", random_state=SEED).fit(F_tr)
        S = self.pca64.transform(F_tr)
        self.fa = FactorAnalysis(n_components=d, max_iter=1000, tol=1e-4, random_state=SEED).fit(S)
        self.R = varimax((self.fa.components_ @ self.pca64.components_).T)

    def pca_z(self, F):
        return self.pca.transform(F)

    def fa_z(self, F):
        return self.fa.transform(self.pca64.transform(F)) @ self.R


def direction_figure(path, device, X_tr, m_tr, base):
    """z = mean + t * (mean of fonts with the label - mean of fonts without it),
    VAE (left) vs PCA (right). t = 1 adds one full "label vector"."""
    from vae_figures import decode, encode_all, load_model

    model, _ = load_model(path, device)
    n, L, h, w = X_tr.shape
    reps = {"VAE": encode_all(model, X_tr, device), f"PCA d={base.pca.n_components_}": base.pca_z(X_tr.reshape(n, -1))}
    y = label_table(m_tr)
    steps = np.linspace(-1.5, 1.5, 7)
    panels = {}
    for rep, Z in reps.items():
        mean = Z.mean(0)
        rows = []
        for lab in LABELS:
            delta = Z[y[lab] == 1].mean(0) - Z[y[lab] == 0].mean(0)
            Zs = np.stack([mean + t * delta for t in steps]).astype(np.float32)
            if rep == "VAE":
                G = decode(model, Zs, device)
            else:
                G = np.clip(base.pca.inverse_transform(Zs), 0, 1).reshape(len(steps), L, h, w)
            rows.append(np.concatenate([1 - np.concatenate([g[LETTERS.index(c)] for c in TRAV], 1) for g in G], 1))
        panels[rep] = np.concatenate(rows)
    fig, axes = plt.subplots(1, 2, figsize=(18, 3.3))
    for ax, (rep, img) in zip(axes, panels.items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_yticks((np.arange(len(LABELS)) + 0.5) * h)
        ax.set_yticklabels(LABELS)
        ax.set_xticks((np.arange(len(steps)) + 0.5) * h * len(TRAV))
        ax.set_xticklabels([f"{t:+g}" for t in steps])
        ax.set_xlabel("t in  mean + t * (mean with label - mean without)")
        ax.set_title(f"{rep}: {path.stem if rep == 'VAE' else 'same, linear'}")
    fig.tight_layout()
    out = FIG_DIR / f"q1_directions_{path.stem}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--figure", nargs="*", default=[], help="checkpoints to draw direction figures for")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "dml"])
    args = ap.parse_args()
    device = get_device(args.device)

    from vae_figures import encode_all, load_model

    X_tr, m_tr = load_dataset(split="train")
    X_all, m_all = load_dataset()
    ho = m_all["split"] != "train"
    X_ho, m_ho = X_all[ho], {k: v[ho] for k, v in m_all.items()}
    ink_tr, ink_ho = X_tr.mean(axis=(1, 2, 3)), X_ho.mean(axis=(1, 2, 3))
    F_tr, F_ho = X_tr.reshape(len(X_tr), -1), X_ho.reshape(len(X_ho), -1)

    rows, bases = [], {}
    for path in finished_checkpoints():
        model, ck = load_model(path, device)
        d = model.z_dim
        Z_tr, Z_ho = encode_all(model, X_tr, device), encode_all(model, X_ho, device)
        row = dict(name=path.stem, group=group_of(path.stem), d=d, beta=ck["args"]["beta"],
                   active=int((np.array(ck["val"]["kl_dim"]) > 0.01).sum()),
                   **metrics(Z_tr, Z_ho, m_tr, m_ho, ink_tr, ink_ho))
        rows.append(row)
        bases.setdefault(d, None)
        print(f"{path.stem}: " + ", ".join(f"{k} {v:.2f}" for k, v in row.items() if isinstance(v, float)), flush=True)
    for d in sorted(bases or {32: None}):
        base = LinearBaselines(F_tr, d)
        bases[d] = base
        for rep, fn in [("PCA", base.pca_z), ("FA-varimax", base.fa_z)]:
            row = dict(name=f"{rep}_d{d}", group=f"{rep}_d{d}", d=d, beta=float("nan"), active=d,
                       **metrics(fn(F_tr), fn(F_ho), m_tr, m_ho, ink_tr, ink_ho))
            rows.append(row)
            print(f"{rep} d={d}: " + ", ".join(f"{k} {v:.2f}" for k, v in row.items()
                                               if isinstance(v, float) and k != "beta"), flush=True)

    RES_DIR.mkdir(exist_ok=True)
    with open(RES_DIR / "q1_latents.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    cols = [f"auc_{l}" for l in LABELS] + ["ink_r2"] + [f"r_{l}" for l in LABELS] + ["mig", "active"]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    print("\nmean +- std over seeds; auc / ink_r2 on held-out fonts, r / mig on train fonts")
    print(f"{'group':>24} {'n':>2} " + " ".join(f"{c:>13}" for c in cols))
    summary = {}
    for g in groups:
        sel = [r for r in rows if r["group"] == g]
        summary[g] = {c: (np.mean([r[c] for r in sel]), np.std([r[c] for r in sel])) for c in cols}
        print(f"{g:>24} {len(sel):2d} " + " ".join(
            f"{summary[g][c][0]:6.2f}+-{summary[g][c][1]:4.2f}" for c in cols))

    # summary figure: the beta sweep groups (z = 32, default settings) against PCA / FA
    beta_groups = sorted([g for g in groups if re.fullmatch(r"vae_z32_b[\d.]+", g)],
                         key=lambda g: float(g.split("_b")[1]))
    if beta_groups:
        betas = [float(g.split("_b")[1]) for g in beta_groups]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
        for ax, (kind, title) in zip(axes, [("auc", "linear probe AUC (held-out fonts)"),
                                            ("r", "best single-dim |r| (train fonts)"),
                                            ("mig", "MIG, mean over the 4 labels")]):
            keys = ["mig"] if kind == "mig" else [f"{kind}_{l}" for l in LABELS]
            for k, c in zip(keys, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
                ax.errorbar(betas, [summary[g][k][0] for g in beta_groups],
                            [summary[g][k][1] for g in beta_groups], marker="o", capsize=3, color=c,
                            label=k.split("_", 1)[-1] if kind != "mig" else "VAE")
                for rep, ls in [("PCA_d32", "--"), ("FA-varimax_d32", ":")]:
                    if rep in summary:
                        ax.axhline(summary[rep][k][0], color=c, ls=ls, lw=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(betas)
            ax.set_xticklabels([f"{b:g}" for b in betas])
            ax.set_xlabel("beta  (dashed: PCA d=32, dotted: FA-varimax d=32)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "q1_summary.png", dpi=140)
        plt.close(fig)
        print(f"Saved {FIG_DIR / 'q1_summary.png'}")

    for p in args.figure:
        p = Path(p)
        model, _ = load_model(p, device)
        base = bases.get(model.z_dim) or LinearBaselines(F_tr, model.z_dim)
        direction_figure(p, device, X_tr, m_tr, base)


if __name__ == "__main__":
    main()
