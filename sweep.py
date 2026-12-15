"""beta x seeds sweep of the font VAE (Q1), the ablation runs, and the summary.

    python sweep.py --device dml                    # train every beta run not finished yet
    python sweep.py --group ablation --device dml   # the ablation runs
    python sweep.py --summary                       # table, results/sweep.csv, figures
    python sweep.py --summary --group ablation      # results/ablation.csv

Group "beta": beta in BETAS x seed in SEEDS, all with z = 32, width 32, 100
epochs (train_vae.py settings in COMMON).
Group "ablation", all at beta = 1, seeds SEEDS:
  _nopartial  --partial 0: the encoder always sees all 52 glyphs in training
  _fewshot    --partial 0.9 --k-dist loguniform: mostly small glyph subsets
  z8, z64     latent size 8 and 64 instead of 32 A run counts as finished when
checkpoints/<name>_history.json exists, so an interrupted sweep can simply be
started again. Each run's output goes to runs/<name>.log.

The summary evaluates the best-validation checkpoint of every run on the test
fonts: MSE from all 52 letters, the validation negative ELBO at beta = 1
(reconstruction + KL, the only loss that compares across beta), MSE on the 48 unseen letters when only "Hang"
is given, KL, active dims, and for Q1 the best |correlation| of a single latent
dim with each label (train fonts). It prints mean +- std over seeds per beta,
writes results/sweep.csv and figures/sweep_beta.png, and draws the usual
reconstruction / traversal figures for seed 0 of every beta.
"""
import argparse
import csv
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from common import FIG_DIR, ROOT, corr_matrix, get_device, label_table, load_dataset

BETAS = [0.5, 1, 2, 4, 8, 16, 64]
SEEDS = [0, 1, 2]
Z_DIM = 32
COMMON = ["--epochs", "100", "--width", "32", "--batch", "16",
          "--kl-warmup", "10", "--eval-every", "5", "--no-figures"]
CKPT_DIR = ROOT / "checkpoints"
RUN_DIR = ROOT / "runs"
RES_DIR = ROOT / "results"
LABELS = ["bold", "italic", "serif", "handwriting"]


def run_name(beta, seed):
    return f"vae_z{Z_DIM}_b{beta:g}_s{seed}"


def runs(group):
    """[(name, extra train_vae.py args)] of a group."""
    if group == "beta":
        return [(run_name(b, s), ["--beta", f"{b:g}", "--seed", str(s), "--z-dim", str(Z_DIM)])
                for s in SEEDS for b in BETAS]
    out = []
    for suffix, extra in [("nopartial", ["--partial", "0"]),
                          ("fewshot", ["--partial", "0.9", "--k-dist", "loguniform"])]:
        out += [(f"{run_name(1, s)}_{suffix}", ["--beta", "1", "--seed", str(s), "--z-dim", str(Z_DIM), *extra])
                for s in SEEDS]
    for z in [8, 64]:
        out += [(f"vae_z{z}_b1_s{s}", ["--beta", "1", "--seed", str(s), "--z-dim", str(z)]) for s in SEEDS]
    return out


def run_all(device, group):
    RUN_DIR.mkdir(exist_ok=True)
    all_runs = runs(group)
    todo = [(n, a) for n, a in all_runs if not (CKPT_DIR / f"{n}_history.json").exists()]
    print(f"group {group}: {len(all_runs) - len(todo)} runs already finished, {len(todo)} to go", flush=True)
    t_all = time.time()
    for i, (name, extra) in enumerate(todo, 1):
        t0 = time.time()
        cmd = [sys.executable, "train_vae.py", *extra, "--name", name, "--device", device, *COMMON]
        with open(RUN_DIR / f"{name}.log", "w") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        status = "ok" if code == 0 else f"FAILED (exit {code}, see runs/{name}.log)"
        print(f"[{i}/{len(todo)}] {name}: {status}, {time.time() - t0:.0f} s, "
              f"total {(time.time() - t_all) / 60:.0f} min", flush=True)
    print("sweep done", flush=True)


def run_metrics(name, device, data):
    """Test-set metrics of one finished run (best-validation checkpoint), or None if missing."""
    import torch

    from train_vae import few_shot_mask
    from vae_figures import decode, encode_all, load_model

    X_tr, X_te, labels, unseen = data
    path = CKPT_DIR / f"{name}.pt"
    if not (CKPT_DIR / f"{name}_history.json").exists():
        print(f"missing: {name}")
        return None
    model, ck = load_model(path, device)
    with torch.no_grad():
        mu = encode_all(model, X_te, device)
        mse = np.mean((decode(model, mu, device) - X_te) ** 2)
        mu_f = encode_all(model, X_te, device, few_shot_mask(len(X_te)))
        mse_f = np.mean((decode(model, mu_f, device) - X_te)[:, unseen] ** 2)
        mu_tr = encode_all(model, X_tr, device)
    kl_dim = np.array(ck["val"]["kl_dim"])
    active = np.flatnonzero(kl_dim > 0.01)
    corr = corr_matrix(mu_tr[:, active], labels) if len(active) else {}
    row = dict(epoch=ck["epoch"],
               val_nelbo=ck["val"]["recon"] + ck["val"]["kl"],  # beta = 1 bound, comparable across beta
               val_recon=ck["val"]["recon"], val_kl=ck["val"]["kl"], test_mse=mse, test_mse_few=mse_f, active=len(active),
               dims_kl01=int((kl_dim > 0.1).sum()), dims_kl05=int((kl_dim > 0.5).sum()))
    for lab in LABELS:
        row[f"r_{lab}"] = float(np.abs(corr[lab]).max()) if corr else 0.0
    print(f"{name}: epoch {row['epoch']}, test mse {mse:.4f}, few {mse_f:.4f}, "
          f"active {len(active)}", flush=True)
    return row


def summary_data():
    from train_vae import few_shot_mask

    X_tr, m_tr = load_dataset(split="train")
    X_te, _ = load_dataset(split="test")
    return X_tr, X_te, label_table(m_tr), ~few_shot_mask(1)[0].numpy()


def summarize_ablation(device):
    """Ablation runs next to the beta = 1 baseline: results/ablation.csv and a mean +- std table."""
    data = summary_data()
    variants = [("baseline (z32, partial 0.5)", [run_name(1, s) for s in SEEDS])]
    for suffix, label in [("nopartial", "no partial-glyph training"), ("fewshot", "few-shot training")]:
        variants.append((label, [f"{run_name(1, s)}_{suffix}" for s in SEEDS]))
    for z in [8, 64]:
        variants.append((f"z = {z}", [f"vae_z{z}_b1_s{s}" for s in SEEDS]))
    rows = []
    for label, names in variants:
        for seed, name in zip(SEEDS, names):
            row = run_metrics(name, device, data)
            if row is not None:
                rows.append(dict(variant=label, name=name, seed=seed, **row))
    RES_DIR.mkdir(exist_ok=True)
    with open(RES_DIR / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = ["test_mse", "test_mse_few", "val_kl", "dims_kl05"]
    print("\nmean +- std over seeds")
    print(f"{'variant':>28} {'n':>2} " + " ".join(f"{c:>18}" for c in cols))
    for label, _ in variants:
        sel = [r for r in rows if r["variant"] == label]
        if sel:
            print(f"{label:>28} {len(sel):2d} " + " ".join(
                f"{np.mean([r[c] for r in sel]):9.4f} +- {np.std([r[c] for r in sel]):.4f}" for c in cols))
    print(f"\nSaved {RES_DIR / 'ablation.csv'}")


def summarize(device):
    from vae_figures import make_figures

    data = summary_data()
    rows = []
    for beta in BETAS:
        for seed in SEEDS:
            row = run_metrics(run_name(beta, seed), device, data)
            if row is not None:
                rows.append(dict(beta=beta, seed=seed, **row))

    RES_DIR.mkdir(exist_ok=True)
    with open(RES_DIR / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["val_nelbo", "val_recon", "val_kl", "test_mse", "test_mse_few", "active", "dims_kl01", "dims_kl05"] + [f"r_{l}" for l in LABELS]
    stats = {}
    print(f"\nmean +- std over seeds (n = runs found)")
    print(f"{'beta':>5} {'n':>2} " + " ".join(f"{c:>16}" for c in cols))
    for beta in BETAS:
        sel = [r for r in rows if r["beta"] == beta]
        if not sel:
            continue
        stats[beta] = {c: (np.mean([r[c] for r in sel]), np.std([r[c] for r in sel])) for c in cols}
        fmt = lambda c: (f"{stats[beta][c][0]:8.1f} +- {stats[beta][c][1]:5.1f}" if c in ("val_nelbo", "val_recon", "val_kl") or c.startswith(("active", "dims"))
                         else f"{stats[beta][c][0]:7.4f} +- {stats[beta][c][1]:.4f}" if c.startswith("test")
                         else f"{stats[beta][c][0]:8.2f} +- {stats[beta][c][1]:5.2f}")
        print(f"{beta:5g} {len(sel):2d} " + " ".join(f"{fmt(c):>16}" for c in cols))

    bs = list(stats)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (c, title) in zip(axes[:2], [("test_mse", "test MSE, all 52 letters given"),
                                         ("test_mse_few", "test MSE on unseen letters, 'Hang' given")]):
        ax.errorbar(bs, [stats[b][c][0] for b in bs], [stats[b][c][1] for b in bs], marker="o", capsize=3)
        ax.set_title(title)
    ax = axes[2]
    for c, lab in [("active", "KL > 0.01 nats"), ("dims_kl01", "KL > 0.1"), ("dims_kl05", "KL > 0.5")]:
        ax.errorbar(bs, [stats[b][c][0] for b in bs], [stats[b][c][1] for b in bs], marker="o", capsize=3, label=lab)
    ax.set_title(f"latent dims in use (of {Z_DIM}), by their validation KL")
    ax.legend(fontsize=8)
    ax = axes[3]
    for lab in LABELS:
        c = f"r_{lab}"
        ax.errorbar(bs, [stats[b][c][0] for b in bs], [stats[b][c][1] for b in bs], marker="o", capsize=3, label=lab)
    ax.set_title("best |correlation| of one latent dim with a label")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs)
        ax.set_xticklabels([f"{b:g}" for b in bs])
        ax.set_xlabel("beta")
        ax.grid(alpha=0.3)
    fig.suptitle(f"beta sweep, z = {Z_DIM}, mean +- std over seeds {SEEDS}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sweep_beta.png", dpi=140)
    plt.close(fig)
    print(f"\nSaved {RES_DIR / 'sweep.csv'} and {FIG_DIR / 'sweep_beta.png'}")

    for beta in BETAS:
        path = CKPT_DIR / f"{run_name(beta, 0)}.pt"
        if path.exists():
            make_figures(path, device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--group", default="beta", choices=["beta", "ablation"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "dml"])
    args = ap.parse_args()
    if args.summary:
        (summarize_ablation if args.group == "ablation" else summarize)(get_device(args.device))
    else:
        run_all(args.device, args.group)


if __name__ == "__main__":
    main()
