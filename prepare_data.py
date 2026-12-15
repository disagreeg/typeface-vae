"""Download a reproducible subset of Google Fonts and render every letter to an image.

    python prepare_data.py                  # 400 families, 64 x 64 (default)
    python prepare_data.py --families 100   # smaller, for quick tests

Steps
1. Read the file list of github.com/google/fonts at a pinned commit (about 1 MB,
   no font files are downloaded for this).
2. Shuffle the families in ofl/ with a fixed seed and keep the first N that
   support Latin and contain all 52 letters A-Z, a-z.
3. Download only the font files that are needed (regular, bold, italic).
4. Render each letter with the same scale per font (cap height of "H" fixed,
   common baseline, centred horizontally), with 4x supersampling.
5. Split by family into train / val / test (70 / 15 / 15), so that test fonts
   are never seen during training.

Output: data/glyphs{size}.npz and data/fonts.csv.
"""
import argparse
import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from common import DATA_DIR, LETTERS

REPO_URL = "https://github.com/google/fonts.git"
RAW_URL = "https://raw.githubusercontent.com/google/fonts/{commit}/{path}"
# Pinned so that everyone who runs this script gets exactly the same fonts.
DEFAULT_COMMIT = "97b86ff6f36da243cc5de16185f9e82eebec2970"

SUPERSAMPLE = 4
CAP_FRAC = 0.50       # height of "H" as a fraction of the image height
BASELINE_FRAC = 0.72  # baseline position, from the top
MARGIN_FRAC = 0.03    # glyphs that would cross this margin are scaled down
STYLES = [("regular", "Regular", 400, 0), ("bold", "Bold", 700, 0), ("italic", "Italic", 400, 1)]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def list_families(commit, index_dir):
    """Return {family_dir: [file names]} for ofl/ at the given commit."""
    if not (index_dir / ".git").exists():
        print("Fetching the Google Fonts file index (about 1 MB) ...")
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO_URL, str(index_dir))
    try:
        git("-C", str(index_dir), "cat-file", "-e", commit)
    except subprocess.CalledProcessError:
        git("-C", str(index_dir), "fetch", "--depth", "1", "--filter=blob:none", "origin", commit)
    families = {}
    for path in git("-C", str(index_dir), "ls-tree", "-r", "--name-only", commit, "ofl").splitlines():
        parts = path.split("/")
        if len(parts) == 3:
            families.setdefault(parts[1], []).append(parts[2])
    return families


def plan_styles(files):
    """Choose which font file renders each style: list of (style, file, weight, italic)."""
    ttfs = sorted(f for f in files if f.lower().endswith(".ttf"))
    variable = [f for f in ttfs if "[" in f]
    if variable:
        upright = [f for f in variable if "italic" not in f.lower()]
        italic = [f for f in variable if "italic" in f.lower()]
        plan = []
        if upright:
            plan += [("regular", upright[0], 400, 0), ("bold", upright[0], 700, 0)]
        if italic:
            plan.append(("italic", italic[0], 400, 1))
        return plan
    plan = []
    for style, suffix, weight, is_italic in STYLES:
        match = [f for f in ttfs if f.endswith(f"-{suffix}.ttf")]
        if match:
            plan.append((style, match[0], weight, is_italic))
    return plan


def download(session, commit, path, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    r = session.get(RAW_URL.format(commit=commit, path=path), timeout=60)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return r.content


def make_font(path, size, weight):
    font = ImageFont.truetype(str(path), size=max(1, int(round(size))))
    try:
        axes = font.get_variation_axes()
    except OSError:
        return font  # static font
    values = []
    for axis in axes:
        name = axis["name"].decode() if isinstance(axis["name"], bytes) else axis["name"]
        value = axis["default"]
        if name.lower() == "weight":
            if not axis["minimum"] <= weight <= axis["maximum"]:
                raise ValueError(f"weight {weight} outside axis range")
            value = weight
        values.append(value)
    font.set_variation_by_axes(values)
    return font


def render_font(path, weight, size):
    """Render the 52 letters of one font. Returns (uint8 array (52, size, size), n_rescaled)."""
    s = size * SUPERSAMPLE
    baseline = BASELINE_FRAC * s
    margin = MARGIN_FRAC * s
    ref = make_font(path, 200, weight)
    cap = -ref.getbbox("H", anchor="ls")[1]
    if cap <= 0:
        raise ValueError("empty H")
    pt = 200 * CAP_FRAC * s / cap

    out = np.zeros((len(LETTERS), size, size), dtype=np.uint8)
    n_rescaled = 0
    font = make_font(path, pt, weight)
    for i, ch in enumerate(LETTERS):
        f = font
        x0, y0, x1, y1 = f.getbbox(ch, anchor="ls")
        # Shrink only the glyphs that would not fit (long swashes, very wide letters).
        scale = min(1.0,
                    (s - 2 * margin) / max(1, x1 - x0),
                    (baseline - margin) / max(1, -y0),
                    (s - baseline - margin) / max(1, y1))
        if scale < 1.0:
            n_rescaled += 1
            f = make_font(path, pt * scale, weight)
            x0, y0, x1, y1 = f.getbbox(ch, anchor="ls")
        img = Image.new("L", (s, s), 0)
        ImageDraw.Draw(img).text((s / 2 - (x0 + x1) / 2, baseline), ch, font=f, fill=255, anchor="ls")
        small = np.asarray(img.resize((size, size), Image.BOX))
        if small.max() < 128 or (small > 64).sum() < 4:
            raise ValueError(f"letter {ch!r} rendered empty")
        out[i] = small
    return out, n_rescaled


def has_alphabet(path):
    cmap = TTFont(str(path), lazy=True).getBestCmap() or {}
    return all(ord(c) in cmap for c in LETTERS)


def process_family(session, commit, family, files, raw_dir, size):
    """Download and render one family. Returns a list of font records, or [] if unusable."""
    if "METADATA.pb" not in files:
        return []
    try:
        text = download(session, commit, f"ofl/{family}/METADATA.pb",
                        raw_dir / family / "METADATA.pb").decode("utf-8", "replace")
    except requests.RequestException:
        return []
    if 'subsets: "latin"' not in text:
        return []
    name = re.search(r'^name:\s*"([^"]+)"', text, re.M)
    category = re.search(r'^category:\s*"([^"]+)"', text, re.M)
    plan = plan_styles(files)
    if not plan or plan[0][0] != "regular":
        return []

    records = []
    for style, fname, weight, italic in plan:
        try:
            dest = raw_dir / family / fname
            download(session, commit, f"ofl/{family}/{fname}", dest)
            if not has_alphabet(dest):
                if style == "regular":
                    return []
                continue
            images, n_rescaled = render_font(dest, weight, size)
        except Exception:
            if style == "regular":
                return []
            continue
        records.append({
            "family": name.group(1) if name else family,
            "family_dir": family,
            "style": style,
            "category": category.group(1) if category else "UNKNOWN",
            "weight": weight,
            "italic": italic,
            "font_file": fname,
            "n_rescaled": n_rescaled,
            "images": images,
        })
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", type=int, default=400, help="number of font families to keep")
    p.add_argument("--size", type=int, default=64, help="image size in pixels")
    p.add_argument("--seed", type=int, default=0, help="seed for family sampling and the split")
    p.add_argument("--commit", default=DEFAULT_COMMIT, help="google/fonts commit to use")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads")
    args = p.parse_args()

    raw_dir = DATA_DIR / "raw" / "fonts"
    families = list_families(args.commit, DATA_DIR / "raw" / "google-fonts-index")
    names = sorted(families)
    order = np.random.default_rng(args.seed).permutation(len(names))
    candidates = [names[i] for i in order]
    print(f"{len(candidates)} families in ofl/ at commit {args.commit[:10]}; keeping {args.families}")

    kept = []
    session = requests.Session()
    with ThreadPoolExecutor(args.workers) as pool:
        start = 0
        while len(kept) < args.families and start < len(candidates):
            batch = candidates[start:start + 2 * args.workers]
            start += len(batch)
            results = pool.map(lambda f: process_family(session, args.commit, f, families[f], raw_dir, args.size), batch)
            for records in results:  # pool.map keeps the shuffled order, so the result is deterministic
                if records and len(kept) < args.families:
                    kept.append(records)
            print(f"  checked {start} families, kept {len(kept)}", flush=True)

    # Split by family, so that no style of a test family is seen in training.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(kept))
    n_train, n_val = int(0.70 * len(kept)), int(0.15 * len(kept))
    split_of = {}
    for rank, idx in enumerate(perm):
        split_of[idx] = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"

    fonts = [dict(r, split=split_of[i]) for i, records in enumerate(kept) for r in records]
    images = np.stack([f["images"] for f in fonts])
    cols = ["family", "family_dir", "style", "category", "weight", "italic", "split", "font_file", "n_rescaled"]
    meta = {c: np.array([f[c] for f in fonts]) for c in cols}

    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"glyphs{args.size}.npz"
    np.savez_compressed(out, images=images, commit=np.array(args.commit), **meta)
    with open(DATA_DIR / "fonts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index"] + cols)
        for i, f in enumerate(fonts):
            w.writerow([i] + [f[c] for c in cols])

    print(f"\nSaved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  {len(kept)} families, {len(fonts)} fonts, images {images.shape}")
    for s in ["train", "val", "test"]:
        print(f"  {s:5s}: {(meta['split'] == s).sum()} fonts")
    styles, counts = np.unique(meta["style"], return_counts=True)
    print("  styles:", dict(zip(styles.tolist(), counts.tolist())))
    cats, counts = np.unique(meta["category"], return_counts=True)
    print("  categories:", dict(zip(cats.tolist(), counts.tolist())))
    print(f"  glyphs scaled down to fit: {meta['n_rescaled'].sum()} of {images.shape[0] * images.shape[1]}")


if __name__ == "__main__":
    main()
