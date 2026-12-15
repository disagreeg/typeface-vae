"""Pictures for the presentation decks (docs/slide_assets/*.png).

Glyphs are drawn as ink on a transparent background (alpha = ink), so they sit
on any slide colour. Labels are left to the slides. Run after the sweep:

    python slide_figures.py            # CPU is fine, about 2 min
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import LETTERS, ROOT, label_table, load_dataset

OUT = ROOT / "docs" / "slide_assets"
CKPT = ROOT / "checkpoints"
INK = (23, 22, 28)          # deck ink colour
RED = (194, 62, 26)         # deck accent, for the given letters


def to_rgba(glyphs, color=INK, scale=2, contrast=False):
    """glyphs: (h, w) ink in [0, 1] -> RGBA image, upscaled."""
    a = np.clip(glyphs, 0, 1)
    if contrast:
        a = np.clip((a - 0.12) / 0.72, 0, 1)
    h, w = a.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = (a * 255).round().astype(np.uint8)
    img = Image.fromarray(rgba, "RGBA")
    return img.resize((w * scale, h * scale), Image.LANCZOS) if scale != 1 else img


def row(glyph_set, letters, gap=0):
    """One line of letters from a (52, h, w) glyph set; ' ' leaves a gap of `gap` px."""
    h = glyph_set.shape[1]
    parts = []
    for c in letters:
        parts.append(np.zeros((h, gap)) if c == " " else glyph_set[LETTERS.index(c)])
    return np.concatenate(parts, axis=1)


def paste_rows(rows, colors, scale=2, vgap=0):
    imgs = [to_rgba(r, c, scale) for r, c in zip(rows, colors)]
    W = max(i.width for i in imgs)
    H = sum(i.height for i in imgs) + vgap * (len(imgs) - 1)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    y = 0
    for i in imgs:
        out.alpha_composite(i, (0, y))
        y += i.height + vgap
    return out


def index_of(meta, family, style="regular"):
    hit = np.flatnonzero((meta["family"] == family) & (meta["style"] == style))
    if not len(hit):
        raise KeyError(f"{family} {style} not in this split")
    return int(hit[0])


def main():
    import torch

    from eval_fewshot import PCAFewShot, nearest_predict
    from vae_figures import decode, encode_all, load_model

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    X_tr, m_tr = load_dataset(split="train")
    X_va, m_va = load_dataset(split="val")
    X_te, m_te = load_dataset(split="test")
    vae, _ = load_model(CKPT / "vae_z32_b1_s0.pt", dev)
    vae_fs, _ = load_model(CKPT / "vae_z32_b1_s0_fewshot.pt", dev)

    # 1. cover: a 2-D slice of the latent space, bilinear between four held-out fonts
    corners = [("Gruppo", X_te, m_te), ("Titan One", X_te, m_te),
               ("Spectral", X_te, m_te), ("Sacramento", X_va, m_va)]
    Zc = np.stack([encode_all(vae, X[[index_of(m, f)]], dev)[0] for f, X, m in corners])
    rows_n, cols_n = 5, 11
    cells = []
    for i in range(rows_n):
        v = i / (rows_n - 1)
        line = []
        for j in range(cols_n):
            u = j / (cols_n - 1)
            line.append((1 - v) * ((1 - u) * Zc[0] + u * Zc[1]) + v * ((1 - u) * Zc[2] + u * Zc[3]))
        cells.append(line)
    Z = np.array(cells, np.float32).reshape(-1, Zc.shape[1])
    for letter in "ag":
        G = decode(vae, Z, dev, letters=[LETTERS.index(letter)])[:, 0]  # (n, h, w)
        G = G.reshape(rows_n, cols_n, 64, 64)
        grid = np.concatenate([np.concatenate(list(G[i]), axis=1) for i in range(rows_n)], axis=0)
        to_rgba(grid, scale=2, contrast=True).save(OUT / f"cover_morph_{letter}.png")

    # 2. data: a wall of real glyphs, one font per line
    wall_fonts = ["Fustat", "Lora", "Pacifico", "Oswald", "Abril Fatface", "Space Mono", "Cormorant Garamond", "Caveat"]
    have = [f for f in wall_fonts if ((m_tr["family"] == f) & (m_tr["style"] == "regular")).any()]
    extra = [f for f in dict.fromkeys(m_tr["family"][::23]) if f not in have]
    fams = (have + extra)[:8]
    lines = [row(X_tr[index_of(m_tr, f)], "AaBbGgQqRrSs") for f in fams]
    paste_rows(lines, [INK] * len(lines), scale=1).save(OUT / "data_wall.png")
    print("data wall fonts:", fams)

    # 3. reconstruction: truth / VAE from all 52 / VAE from "Hang", for held-out fonts
    show = "Hang BEQRSbdeqy"
    hang = [LETTERS.index(c) for c in "Hang"]
    for fam, X, m in [("Bitter", X_te, m_te), ("Titan One", X_te, m_te), ("Sacramento", X_va, m_va)]:
        x = X[[index_of(m, fam)]]
        full = decode(vae, encode_all(vae, x, dev), dev)[0]
        mask = torch.zeros(1, 52, dtype=torch.bool)
        mask[0, hang] = True
        few = decode(vae, encode_all(vae, x, dev, mask), dev)[0]
        img = paste_rows([row(x[0], show, 24), row(full, show, 24), row(few, show, 24)], [INK] * 3, scale=2)
        img.save(OUT / f"recon_{fam.replace(' ', '_').lower()}.png")

    # 4. directions: mean + t * attribute vector, VAE vs PCA-32 (train fonts)
    from sklearn.decomposition import PCA

    n = len(X_tr)
    F = X_tr.reshape(n, -1)
    pca = PCA(n_components=32, svd_solver="randomized", random_state=0).fit(F)
    y = label_table(m_tr)
    Zv, Zp = encode_all(vae, X_tr, dev), pca.transform(F)
    steps = np.linspace(-1.5, 1.5, 7)
    for lab in ["italic", "handwriting", "bold", "serif"]:
        rows_ = []
        for kind, Zs in [("vae", Zv), ("pca", Zp)]:
            delta = Zs[y[lab] == 1].mean(0) - Zs[y[lab] == 0].mean(0)
            path = np.stack([Zs.mean(0) + t * delta for t in steps]).astype(np.float32)
            G = decode(vae, path, dev) if kind == "vae" else np.clip(pca.inverse_transform(path), 0, 1).reshape(7, 52, 64, 64)
            rows_.append(np.concatenate([row(g, "Rag") for g in G], axis=1))
        paste_rows(rows_, [INK, INK], scale=2, vgap=40).save(OUT / f"direction_{lab}.png")

    # 5. few-shot: "Hang" given; truth / VAE (few-shot training) / PCA-128 / nearest training font
    pcafs = PCAFewShot(F, 128, X_tr.shape[1:])
    for fam, X, m in [("Nanum Myeongjo", X_te, m_te), ("Licorice", X_te, m_te), ("PT Sans", X_te, m_te)]:
        x = X[[index_of(m, fam)]]
        mask = torch.zeros(1, 52, dtype=torch.bool)
        mask[0, hang] = True
        v = decode(vae_fs, encode_all(vae_fs, x, dev, mask), dev)[0]
        p = pcafs.predict(x, hang)[0]
        nn = nearest_predict(x, X_tr, hang)[0]
        rows_ = [row(g, show, 24) for g in (x[0], v, p, nn)]
        img = paste_rows(rows_, [INK] * 4, scale=2)
        # tint the given letters red in every row
        arr = np.array(img)
        given_w = 4 * 64 * 2
        mask_px = arr[:, :given_w, 3] > 0
        arr[:, :given_w, :3][mask_px] = RED
        Image.fromarray(arr, "RGBA").save(OUT / f"fewshot_{fam.replace(' ', '_').lower()}.png")

    print("saved to", OUT)


if __name__ == "__main__":
    main()
