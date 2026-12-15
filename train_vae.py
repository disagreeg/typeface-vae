"""Train the font-level VAE (model.py).

    python train_vae.py --epochs 30 --width 16 --batch 16      # quick CPU check
    python train_vae.py --beta 4 --z-dim 32 --seed 1 --epochs 300   # GPU run

Each training example is one font (52 glyphs). With probability --partial the
encoder sees only a random subset of k glyphs, k ~ Uniform{1..52} (or
log-uniform with --k-dist loguniform, so that small k is common), but the
loss always asks for all 52 back: this trains the few-shot model (Q3) at the
same time as the VAE.

Every --eval-every epochs it prints, on the validation fonts:
  mse     reconstruction MSE per pixel from all 52 glyphs (z = mu)
  mse@k   MSE per pixel on the 52 - k letters NOT shown, when only the
          letters in FEW_SHOT are given to the encoder
  active  latent dims with average KL > 0.01 nats (the rest are switched off)

Saves checkpoints/<name>.pt (best validation loss) and <name>_last.pt, then
draws the figures with vae_figures.py.
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from common import LETTERS, ROOT, get_device, load_dataset
from model import FontVAE, vae_loss

CKPT_DIR = ROOT / "checkpoints"
FEW_SHOT = "Hang"  # letters given to the encoder in the few-shot evaluation


def few_shot_mask(n_fonts, letters=FEW_SHOT):
    mask = torch.zeros(n_fonts, len(LETTERS), dtype=torch.bool)
    mask[:, [LETTERS.index(c) for c in letters]] = True
    return mask


def random_mask(B, partial, gen, k_dist="uniform"):
    """(B, 52) bool. With prob `partial` a font keeps k random glyphs,
    k ~ U{1..52} or, for k_dist="loguniform", floor(exp(U(0, log 53)))."""
    if k_dist == "uniform":
        k = torch.randint(1, len(LETTERS) + 1, (B,), generator=gen)
    else:
        u = torch.rand(B, generator=gen) * torch.log(torch.tensor(len(LETTERS) + 1.0))
        k = torch.exp(u).floor().long().clamp(1, len(LETTERS))
    k = torch.where(torch.rand(B, generator=gen) < partial, k, torch.full_like(k, len(LETTERS)))
    rank = torch.rand(B, len(LETTERS), generator=gen).argsort(1).argsort(1)
    return rank < k[:, None]


@torch.no_grad()
def evaluate(model, X, device, beta, batch=32):
    """Validation numbers for a float tensor X (n, 52, 64, 64) on the CPU."""
    model.eval()
    sums = dict(loss=0.0, recon=0.0, kl=0.0, se=0.0, se_few=0.0)
    kl_dim = torch.zeros(model.z_dim)
    unseen = ~few_shot_mask(1)[0]
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(device)
        mu, logvar = model.encode(x)
        logits = model.decode(mu)
        _, recon, kl, kd = vae_loss(logits, x, mu, logvar, beta)
        n = len(x)
        sums["recon"] += recon.item() * n
        sums["kl"] += kl.item() * n
        kl_dim += kd.cpu() * n
        sums["se"] += ((torch.sigmoid(logits) - x) ** 2).sum().item()
        mu_f, _ = model.encode(x, few_shot_mask(n).to(device))
        p_f = torch.sigmoid(model.decode(mu_f)).cpu()
        sums["se_few"] += ((p_f - x.cpu())[:, unseen] ** 2).sum().item()
    n, px = len(X), X.shape[-1] * X.shape[-2]
    out = dict(recon=sums["recon"] / n, kl=sums["kl"] / n,
               mse=sums["se"] / (n * len(LETTERS) * px),
               mse_few=sums["se_few"] / (n * int(unseen.sum()) * px))
    out["loss"] = out["recon"] + beta * out["kl"]
    kl_dim /= n
    out["active"] = int((kl_dim > 0.01).sum())
    out["kl_dim"] = kl_dim.tolist()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--z-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16, help="fonts per batch (x 52 glyphs)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32, help="base number of conv channels")
    ap.add_argument("--partial", type=float, default=0.5,
                    help="probability that the encoder sees only a random subset of glyphs")
    ap.add_argument("--k-dist", default="uniform", choices=["uniform", "loguniform"],
                    help="distribution of the subset size k when --partial applies")
    ap.add_argument("--kl-warmup", type=int, default=10, help="epochs of linear beta warm-up")
    ap.add_argument("--clip", type=float, default=5.0,
                    help="clip the gradient norm to this many times its running mean (0 = off)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "dml"])
    ap.add_argument("--name", default=None, help="checkpoint name (default from the settings)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    name = args.name or f"vae_z{args.z_dim}_b{args.beta:g}_s{args.seed}"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = get_device(args.device)

    X_train = torch.from_numpy(load_dataset(split="train")[0])
    X_val = torch.from_numpy(load_dataset(split="val")[0])
    model = FontVAE(z_dim=args.z_dim, width=args.width).to(device)
    # foreach=False: the multi-tensor Adam kernels are not implemented on DirectML
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{name}: device {device}, {n_par / 1e6:.2f} M parameters, "
          f"train {tuple(X_train.shape)}, val {tuple(X_val.shape)}")
    print(f"{'epoch':>5} {'beta':>5} {'train loss':>10} {'recon':>9} {'kl':>7} | "
          f"{'val recon':>9} {'val kl':>7} {'mse':>7} {'mse@' + str(len(FEW_SHOT)):>7} {'active':>6} {'s':>5}")

    CKPT_DIR.mkdir(exist_ok=True)
    steps_per_epoch = (len(X_train) + args.batch - 1) // args.batch
    history, best, t0 = [], float("inf"), time.time()
    gnorm_avg = None  # running mean of the gradient norm, for --clip
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_train), generator=gen)
        tot = dict(loss=0.0, recon=0.0, kl=0.0)
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            x = X_train[idx].to(device)
            mask = random_mask(len(idx), args.partial, gen, args.k_dist).to(device)
            warm = min(1.0, ((epoch - 1) * steps_per_epoch + s + 1) / max(1, args.kl_warmup * steps_per_epoch))
            beta = args.beta * warm
            logits, mu, logvar = model(x, mask)
            loss, recon, kl, _ = vae_loss(logits, x, mu, logvar, beta)
            opt.zero_grad()
            loss.backward()
            if args.clip > 0:
                limit = float("inf") if gnorm_avg is None else args.clip * gnorm_avg
                g = torch.nn.utils.clip_grad_norm_(model.parameters(), limit).item()
                g = min(g, limit)
                gnorm_avg = g if gnorm_avg is None else 0.98 * gnorm_avg + 0.02 * g
            opt.step()
            for k, v in zip(tot, (loss, recon, kl)):
                tot[k] += v.item() / steps_per_epoch

        row = dict(epoch=epoch, beta=beta, **{f"train_{k}": v for k, v in tot.items()})
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = evaluate(model, X_val, device, args.beta)
            row.update({f"val_{k}": v for k, v in ev.items() if k != "kl_dim"})
            print(f"{epoch:5d} {beta:5.2f} {tot['loss']:10.1f} {tot['recon']:9.1f} {tot['kl']:7.1f} | "
                  f"{ev['recon']:9.1f} {ev['kl']:7.1f} {ev['mse']:7.4f} {ev['mse_few']:7.4f} "
                  f"{ev['active']:6d} {time.time() - t0:5.0f}", flush=True)
            state = dict(model=model.state_dict(), config=model.config, args=vars(args),
                         epoch=epoch, val=ev, history=history + [row])
            if warm == 1.0 and ev["loss"] < best:
                best = ev["loss"]
                torch.save(state, CKPT_DIR / f"{name}.pt")
            torch.save(state, CKPT_DIR / f"{name}_last.pt")
        history.append(row)

    if not (CKPT_DIR / f"{name}.pt").exists():  # run too short to finish the warm-up
        torch.save(state, CKPT_DIR / f"{name}.pt")
    (CKPT_DIR / f"{name}_history.json").write_text(json.dumps(history, indent=1))
    print(f"done in {time.time() - t0:.0f} s, best checkpoint {CKPT_DIR / (name + '.pt')}")

    if not args.no_figures:
        import vae_figures

        vae_figures.make_figures(CKPT_DIR / f"{name}.pt", device=device)


if __name__ == "__main__":
    main()
