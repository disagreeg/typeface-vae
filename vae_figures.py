"""Figures and numbers for a trained font VAE checkpoint.

    python vae_figures.py checkpoints/vae_z32_b1_s0.pt

Writes figures/<name>_recon.png      val fonts: original, from all 52 glyphs,
                                      from the 4 few-shot letters only
       figures/<name>_traversal.png  walk along the most used latent dims, and
                                      interpolation between two val fonts
and prints test/val MSE next to font-level PCA with the same number of
dimensions, plus how strongly the latent means correlate with the labels.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from common import FIG_DIR, LETTERS, corr_matrix, get_device, label_table, load_dataset
from model import FontVAE
from train_vae import FEW_SHOT, few_shot_mask

SHOW = "ABGQRSabgqrsy"   # letters in the reconstruction figure
TRAV = "RagHn"           # letters in the traversal figure
SEED = 0


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = FontVAE(**ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def encode_all(model, X, device, mask=None, batch=32):
    mus = []
    for i in range(0, len(X), batch):
        m = None if mask is None else mask[i:i + batch].to(device)
        mus.append(model.encode(torch.from_numpy(X[i:i + batch]).to(device), m)[0].cpu())
    return torch.cat(mus).numpy()


@torch.no_grad()
def decode(model, Z, device, letters=None, batch=32):
    out = []
    for i in range(0, len(Z), batch):
        z = torch.as_tensor(Z[i:i + batch], dtype=torch.float32, device=device)
        out.append(torch.sigmoid(model.decode(z, letters)).cpu())
    return torch.cat(out).numpy()


def strip(glyphs, letters, all_letters=LETTERS):
    return 1 - np.concatenate([glyphs[all_letters.index(c)] for c in letters], axis=1)


def make_figures(path, device=None):
    path = Path(path)
    device = device or get_device()
    model, ck = load_model(path, device)
    name = path.stem
    z_dim = model.z_dim
    FIG_DIR.mkdir(exist_ok=True)

    X_tr, m_tr = load_dataset(split="train")
    X_val, m_val = load_dataset(split="val")
    X_te, _ = load_dataset(split="test")
    unseen = ~few_shot_mask(1)[0].numpy()

    # ---- numbers ---------------------------------------------------------------------
    pca = PCA(n_components=z_dim, svd_solver="randomized", random_state=SEED).fit(X_tr.reshape(len(X_tr), -1))
    print(f"\n{name}: z_dim {z_dim}, beta {ck['args']['beta']}, epoch {ck['epoch']}")
    print(f"{'':>6} {'VAE mse':>8} {'VAE mse@' + str(len(FEW_SHOT)):>10} {'font PCA d=' + str(z_dim):>14}")
    recon = {}
    for split, X in [("val", X_val), ("test", X_te)]:
        mu = encode_all(model, X, device)
        R = decode(model, mu, device)
        mu_f = encode_all(model, X, device, few_shot_mask(len(X)))
        R_f = decode(model, mu_f, device)
        P = pca.inverse_transform(pca.transform(X.reshape(len(X), -1))).reshape(X.shape)
        mse = np.mean((R - X) ** 2)
        mse_f = np.mean((R_f - X)[:, unseen] ** 2)
        print(f"{split:>6} {mse:8.4f} {mse_f:10.4f} {np.mean((P - X) ** 2):14.4f}")
        recon[split] = (mu, R, R_f)

    mu_tr = encode_all(model, X_tr, device)
    kl_dim = np.array(ck["val"]["kl_dim"])
    order = np.argsort(-kl_dim)
    active = order[kl_dim[order] > 0.01]
    print(f"active dims (KL > 0.01 on val): {len(active)} of {z_dim}")
    if len(active):
        c = corr_matrix(mu_tr[:, active], label_table(m_tr))
        print("best |correlation| of one active dim with each label (train fonts):")
        for lab, r in c.items():
            k = np.argmax(np.abs(r))
            print(f"  {lab:>12}: {abs(r[k]):.2f} (dim {active[k]})")

    # ---- reconstruction figure (val fonts) ---------------------------------------------
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(X_val), 6, replace=False)
    _, R, R_f = recon["val"]
    h = X_val.shape[-1]
    rows, labels = [], []
    for i in pick:
        rows += [strip(X_val[i], SHOW), strip(R[i], SHOW), strip(R_f[i], SHOW)]
        labels += [f"{m_val['family'][i]} ({m_val['style'][i]})", "VAE, all 52 letters",
                   f"VAE, only '{FEW_SHOT}'"]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 1))
    ax.imshow(np.concatenate(rows), cmap="gray", vmin=0, vmax=1)
    ax.set_yticks((np.arange(len(rows)) + 0.5) * h)
    ax.set_yticklabels(labels, fontsize=7)
    for k in range(1, len(pick)):
        ax.axhline(3 * k * h - 0.5, color="#e4572e", lw=1)
    ax.set_xticks((np.arange(len(SHOW)) + 0.5) * h)
    ax.set_xticklabels(list(SHOW))
    ax.set_title(f"{name}: validation fonts (never seen in training), original / reconstruction / few-shot")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}_recon.png", dpi=130)
    plt.close(fig)

    # ---- traversal + interpolation -----------------------------------------------------
    dims = order[:6]
    steps = np.linspace(-2.5, 2.5, 7)
    Z = np.zeros((len(dims) * len(steps), z_dim), dtype=np.float32)
    for r, d in enumerate(dims):
        Z[r * len(steps):(r + 1) * len(steps), d] = steps
    G = decode(model, Z, device)
    trav = np.concatenate([np.concatenate([strip(G[r * len(steps) + j], TRAV[:3]) for j in range(len(steps))], 1)
                           for r in range(len(dims))])

    mu_val = recon["val"][0]
    ink = X_val.mean(axis=(1, 2, 3))
    a, b = int(np.argmin(ink)), int(np.argmax(ink))  # lightest and heaviest val font
    t = np.linspace(0, 1, 7)[:, None]
    G2 = decode(model, ((1 - t) * mu_val[a] + t * mu_val[b]).astype(np.float32), device)
    interp = np.concatenate([strip(g, TRAV[:3]) for g in G2], 1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 0.62 * (len(dims) + 1) + 1.6),
                             gridspec_kw={"height_ratios": [len(dims), 1]})
    ax = axes[0]
    ax.imshow(trav, cmap="gray", vmin=0, vmax=1)
    ax.set_yticks((np.arange(len(dims)) + 0.5) * h)
    ax.set_yticklabels([f"z[{d}]  KL {kl_dim[d]:.2f}" for d in dims], fontsize=8)
    ax.set_xticks((np.arange(len(steps)) + 0.5) * h * 3)
    ax.set_xticklabels([f"{s:+.1f}" for s in steps])
    ax.set_title("(a) one latent dimension at a time, others 0 (dims sorted by KL)")
    ax = axes[1]
    ax.imshow(interp, cmap="gray", vmin=0, vmax=1)
    ax.set_yticks([])
    ax.set_xticks((np.arange(len(t)) + 0.5) * h * 3)
    ax.set_xticklabels([f"{v:.2f}" for v in t[:, 0]])
    ax.set_title(f"(b) straight line in z from {m_val['family'][a]} ({m_val['style'][a]}) "
                 f"to {m_val['family'][b]} ({m_val['style'][b]})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}_traversal.png", dpi=130)
    plt.close(fig)
    print(f"Saved {FIG_DIR / (name + '_recon.png')} and {FIG_DIR / (name + '_traversal.png')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "dml"])
    args = ap.parse_args()
    make_figures(args.checkpoint, get_device(args.device))
