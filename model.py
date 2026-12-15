"""Font-level convolutional VAE.

One latent vector z per font. The encoder reads any subset of a font's 52
glyphs (a set encoder: the same CNN on every glyph, plus the letter's
embedding, then a masked mean over the glyphs it is given). The decoder gets z
and a letter id and draws that letter in the font's style.

    q(z | glyphs S of a font) = N(mu(S), diag sigma^2(S))
    p(glyph_l | z, l)          = Bernoulli(decoder(z, l))     per pixel

Because the encoder is a mean over glyphs, the same network encodes a font from
all 52 letters or from only a few (Q3, few-shot). Training with random subsets
(see train_vae.py, --partial) teaches it to do the latter well.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LETTERS = 52


def conv_block(c_in, c_out):
    """64 -> 32 -> ... : stride-2 conv, batch norm, leaky ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2))


def deconv_block(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2))


class GlyphEncoder(nn.Module):
    """64 x 64 glyph + letter id -> feature vector."""

    def __init__(self, width, feat, emb):
        super().__init__()
        w = width
        self.conv = nn.Sequential(conv_block(1, w), conv_block(w, 2 * w),       # 32, 16
                                  conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w))  # 8, 4
        self.fc = nn.Sequential(nn.Linear(8 * w * 16 + emb, feat), nn.LeakyReLU(0.2),
                                nn.Linear(feat, feat), nn.LeakyReLU(0.2))

    def forward(self, x, e):
        h = self.conv(x).flatten(1)
        return self.fc(torch.cat([h, e], 1))


class GlyphDecoder(nn.Module):
    """z + letter id -> logits of a 64 x 64 glyph."""

    def __init__(self, width, z_dim, emb):
        super().__init__()
        w = width
        self.w = w
        self.fc = nn.Sequential(nn.Linear(z_dim + emb, 512), nn.LeakyReLU(0.2),
                                nn.Linear(512, 8 * w * 16), nn.LeakyReLU(0.2))
        self.deconv = nn.Sequential(deconv_block(8 * w, 4 * w), deconv_block(4 * w, 2 * w),  # 8, 16
                                    deconv_block(2 * w, w),                                   # 32
                                    nn.ConvTranspose2d(w, 1, 4, 2, 1))                        # 64

    def forward(self, z, e):
        h = self.fc(torch.cat([z, e], 1)).view(-1, 8 * self.w, 4, 4)
        return self.deconv(h)


class FontVAE(nn.Module):
    def __init__(self, z_dim=32, width=32, feat=256, emb=32):
        super().__init__()
        self.config = dict(z_dim=z_dim, width=width, feat=feat, emb=emb)
        self.z_dim = z_dim
        self.enc_emb = nn.Embedding(N_LETTERS, emb)
        self.dec_emb = nn.Embedding(N_LETTERS, emb)
        self.glyph_enc = GlyphEncoder(width, feat, emb)
        self.head = nn.Sequential(nn.Linear(feat, feat), nn.LeakyReLU(0.2), nn.Linear(feat, 2 * z_dim))
        self.dec = GlyphDecoder(width, z_dim, emb)

    def letter_ids(self, batch, device):
        return torch.arange(N_LETTERS, device=device).repeat(batch)

    def encode(self, x, mask=None):
        """x: (B, 52, 64, 64) in [0, 1]. mask: (B, 52) bool, True = glyph is given
        to the encoder (None = all). Masked glyphs may hold anything (e.g. zeros).
        Returns mu, logvar of shape (B, z_dim)."""
        B = x.shape[0]
        ids = self.letter_ids(B, x.device)
        h = self.glyph_enc(x.reshape(B * N_LETTERS, 1, *x.shape[-2:]), self.enc_emb(ids))
        h = h.view(B, N_LETTERS, -1)
        if mask is None:
            pooled = h.mean(1)
        else:
            m = mask.to(h.dtype).unsqueeze(-1)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mu, logvar = self.head(pooled).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z, letters=None):
        """z: (B, z_dim). Returns logits (B, 52, 64, 64), or (B, len(letters), ...)
        for a list of letter indices."""
        B = z.shape[0]
        if letters is None:
            ids = self.letter_ids(B, z.device)
            L = N_LETTERS
        else:
            ids = torch.as_tensor(letters, device=z.device).repeat(B)
            L = len(letters)
        zz = z.unsqueeze(1).expand(B, L, z.shape[1]).reshape(B * L, -1)
        out = self.dec(zz, self.dec_emb(ids))
        return out.view(B, L, *out.shape[-2:])

    def forward(self, x, mask=None):
        mu, logvar = self.encode(x, mask)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def vae_loss(logits, x, mu, logvar, beta):
    """Per-font averages: reconstruction = Bernoulli negative log-likelihood summed
    over the 52 x 64 x 64 pixels, KL = KL(q(z|x) || N(0, I)) summed over z.
    Returns total, recon, kl, kl_per_dim (averaged over the batch)."""
    B = x.shape[0]
    # = F.binary_cross_entropy_with_logits(logits, x, reduction="sum"), written out
    # because its log-sigmoid falls back to the CPU on DirectML
    recon = (F.relu(logits) - logits * x + torch.log1p(torch.exp(-logits.abs()))).sum() / B
    kl_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).mean(0)
    kl = kl_dim.sum()
    return recon + beta * kl, recon, kl, kl_dim
