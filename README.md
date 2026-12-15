# A Continuous Space of Typefaces Learned from Open Fonts

Machine Learning II, Fall 2026, project 28. A variational autoencoder learns a
continuous latent space of typefaces from letters rendered from Google Fonts, and
is compared with PCA and factor analysis.

## Research questions (from the catalog)

- **Q1.** Train a convolutional VAE on rendered letters from hundreds of font families.
  Which latent directions correspond to weight, slant and serifs, and how does the KL
  weight β change their interpretability?
- **Q2.** Compare the VAE latent space with PCA and factor analysis of the same glyph
  images. What does the nonlinear model capture that the linear ones cannot?
- **Q3.** Can a model conditioned on a few letters of an unseen font generate the rest
  of the alphabet in the same style, and how would you evaluate that?

## Quick start

```bash
pip install -r requirements.txt
python baseline_pca.py          # PCA baseline and figures, about 15 s
python baseline_fa.py           # factor analysis baseline, about 5 min
python train_vae.py --epochs 40 --width 16 --batch 8 --kl-warmup 5 --device cpu \
       --name cpu_quick_z32_b1_s0  # small VAE on CPU, about 8 min, then its figures
```

The full experiments need a GPU (about 5 h on an RX 6600 XT, about 8.5 min per
run, see Hardware):

```bash
python sweep.py --device dml                    # beta x seeds, 21 runs of 100 epochs
python sweep.py --group ablation --device dml   # 12 ablation runs
python sweep.py --summary                       # beta table, results/sweep.csv, figures
python sweep.py --summary --group ablation      # results/ablation.csv
python analyze_latents.py --figure checkpoints/vae_z32_b1_s0.pt checkpoints/vae_z32_b64_s0.pt   # Q1 / Q2
python eval_fewshot.py --groups vae_z32_b1 vae_z32_b1_nopartial vae_z32_b1_fewshot vae_z8_b1 vae_z32_b16   # Q3
```

The rendered data set `data/glyphs64.npz` (about 10 MB) is not in the repository.
Build it first, before any other script (downloads about 350 MB of fonts from the
official [google/fonts](https://github.com/google/fonts) repository at a fixed
commit, about one minute):

```bash
python prepare_data.py
```

## Data

| Property | Value |
|---|---|
| Source | [google/fonts](https://github.com/google/fonts), folder `ofl/` (SIL Open Font License), commit `97b86ff6f3` |
| Families | 400, sampled with seed 0 from the 2,025 in `ofl/`, Latin support and all 52 letters required |
| Fonts | 666 (400 regular, 187 bold, 79 italic) |
| Images | 52 letters per font (A–Z, a–z), 64 × 64, grayscale, ink = 255 |
| Split | by family, 70 / 15 / 15: 456 train, 103 val, 107 test fonts |
| Labels (evaluation only) | Google Fonts category, weight (400 / 700), italic flag |

Rendering: every font is scaled so that the cap height of "H" is half the image
height, all letters share one baseline (72 % from the top) and are centred
horizontally, with 4× supersampling. Letters that would leave the image (long
swashes, very wide letters) are scaled down individually; this affects 226 of
34,632 glyphs. Bold comes from the `-Bold` file or the `wght` axis of variable
fonts at 700.

`data/glyphs64.npz` contains `images` (fonts × 52 × 64 × 64, uint8) and one array
per column of `data/fonts.csv`. Load it with `common.load_dataset(split="train")`.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | downloads the fonts and renders the data set |
| `common.py` | alphabet, `load_dataset`, `get_device` (CUDA, DirectML or CPU) |
| `baseline_pca.py` | data overview figure, glyph- and font-level PCA baseline |
| `baseline_fa.py` | factor analysis next to PCA: glyph-level reconstruction table, font-level FA with varimax vs labels |
| `model.py` | `FontVAE`: set encoder (one z per font from any subset of its glyphs) and a letter-conditioned decoder |
| `train_vae.py` | trains it (`--beta --z-dim --seed --epochs --device ...`), saves `checkpoints/<name>.pt`, then calls `vae_figures.py` |
| `vae_figures.py` | for a checkpoint: val/test MSE next to font-level PCA, few-shot MSE, label correlations, reconstruction and traversal figures |
| `sweep.py` | trains the β × seeds sweep and the ablation runs (resumable), summarises both |
| `analyze_latents.py` | Q1/Q2: linear probes, single-dim correlations and MIG for every run vs PCA / FA; attribute-vector traversals |
| `eval_fewshot.py` | Q3: generate the alphabet of test fonts from k given letters; VAE vs PCA, nearest font, mean font |
| `results/` | small CSV files with every number in the tables below |
| `report_figures.py` | every figure (`report/figures/`) and result table (`report/tables/*.tex`) of the written report, from `results/` and `checkpoints/` |
| `report/` | the written report in LaTeX (`main.tex`, `refs.bib`) |
| `make_submission.py` | builds the upload package in `submission/`: report PDF, LaTeX source zip (checked to compile on its own), code zip, slides |

## Results so far

All errors are mean squared error per pixel (pixels in [0, 1]) on the **test**
fonts, models fitted on the training fonts only.

### Linear baselines: PCA and factor analysis (`baseline_pca.py`, `baseline_fa.py`)

Glyph level (one 64 × 64 letter image = one sample, d numbers per glyph):

| d | 2 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| PCA | 0.0329 | 0.0213 | 0.0159 | 0.0107 | 0.0068 | 0.0039 |
| FA, posterior mean E[z\|x] | 0.0401 | 0.0290 | 0.0222 | 0.0185 | 0.0169 | 0.0169 |
| FA, projection on its subspace | 0.0385 | 0.0260 | 0.0200 | 0.0156 | 0.0125 | 0.0082 |

PCA is the best linear reconstruction by construction. FA is worse for two
reasons, which the two rows separate: its subspace is chosen to explain
correlations rather than variance, and its posterior mean shrinks towards the
mean for pixels it treats as noisy. The shrinkage part stops improving after
d = 64. (`--max-d 256` also runs d = 256; it is slow.)

Font level (one font = one sample, all 52 letters): with 8 components, the best
correlation of a single component with labels the models never see (train fonts):

| label | PCA | FA + varimax |
|---|---|---|
| bold | 0.45 (PC1) | 0.44 (F2) |
| italic | 0.57 (PC6) | **0.73** (F5) |
| serif | 0.72 (PC4) | **0.77** (F4) |
| handwriting | 0.43 (PC1) | 0.46 (F1) |

FA on 212,992 pixels with 456 fonts is ill-posed (near-constant border pixels
get almost zero noise variance and take over the fit), so it is fitted on the
first 64 font-level PCA scores (77 % of the variance) and the loadings are
varimax-rotated back in pixel space. Rotation makes slant and serifs each sit on
one factor, see `figures/fa_baseline.png` (b). "bold" stays weak for every
model because the label is relative to the family: the regular style of a heavy
display face is heavier than the bold of a thin one.

### Font-level VAE (`model.py`, `train_vae.py`)

One z per font. The encoder runs the same CNN on every glyph it is given (plus
the letter's embedding) and averages; the decoder gets z and a letter id and
draws that letter (Bernoulli pixels). During training the encoder sees only a
random subset of k ~ U{1..52} glyphs half of the time but must reconstruct all
52, so the same network does few-shot generation (Q3).

| run | device | time | test MSE (all 52 given) | test MSE on 48 unseen letters, only "Hang" given | font-level PCA, same d |
|---|---|---|---|---|---|
| `cpu_quick_z32_b1_s0`: width 16, 40 epochs | CPU | ≈ 8 min (alone) | 0.0132 | 0.0173 | 0.0096 |
| `vae_z32_b1_s0`: width 32, 100 epochs | RX 6600 XT (DirectML) | ≈ 10 min alone (15 min while the CPU run shared the machine) | **0.0097** | 0.0133 | 0.0096 |

Both use z = 32, β = 1, seed 0, and pick the checkpoint with the best validation
loss. After 100 epochs the VAE matches font-level PCA with 32 components and is
still improving. The same network also builds a font from 4 letters (see Q3
below for how that compares with a Bayesian use of PCA). Figures: `figures/<run>_recon.png` (validation fonts:
original, reconstruction, few-shot from "Hang") and `figures/<run>_traversal.png`
(one latent dim at a time, and a straight line in z from the lightest to the
heaviest validation font).

The loss has occasional spikes (KL jumps for one or two epochs, then recovers),
even with gradient clipping (`--clip`); `--lr 5e-4` is the next thing to try if
they get worse in longer runs.

### β sweep (Q1, `sweep.py`)

z = 32, 100 epochs, seeds 0–2, mean ± std over seeds (`results/sweep.csv`,
`figures/sweep_beta.png`). "Dims in use" counts latent dims whose average KL on
the validation fonts is above the threshold.

| β | test MSE | test MSE, unseen letters from "Hang" | val KL (nats) | dims KL > 0.1 | dims KL > 0.5 |
|---|---|---|---|---|---|
| 0.5 | 0.0101 ± 0.0001 | 0.0136 ± 0.0004 | 114 ± 11 | 32 | 32 |
| 1 | 0.0100 ± 0.0002 | 0.0134 ± 0.0005 | 87 ± 3 | 32 | 32 |
| 2 | 0.0100 ± 0.0002 | 0.0134 ± 0.0001 | 68 ± 2 | 32 | 32 |
| 4 | 0.0099 ± 0.0002 | 0.0133 ± 0.0003 | 51 ± 2 | 32 | 29.7 |
| 8 | 0.0102 ± 0.0002 | 0.0133 ± 0.0002 | 34 ± 1 | 31.7 | 16.0 |
| 16 | 0.0103 ± 0.0001 | **0.0130 ± 0.0001** | 21 ± 1 | 15.3 | 9.3 |
| 64 | 0.0111 ± 0.0002 | 0.0132 ± 0.0005 | 10 ± 0.3 | 8.3 | 5.7 |

Up to β = 8 the reconstruction hardly changes: the reconstruction term is summed
over 52 × 4,096 pixels and is far larger than the KL, so a moderate β barely
moves the balance. From β = 16 the model switches dims off: at β = 64 it uses
about 6–8 of 32 and the error grows by only about 10 %. Few-shot error does not
suffer at all (best at β = 16): a tighter, simpler code generalises at least as
well from 4 letters.

### What the latent space encodes (Q1 / Q2, `analyze_latents.py`)

For every run and for PCA / FA-varimax fitted on the same font-level data
(`results/q1_latents.csv`, `figures/q1_summary.png`): logistic-regression probes
on z (fitted on train fonts, AUC on the 210 val + test fonts), the best |r| of
one dim with each label, and MIG (mutual information gap, 10 quantile bins, mean
over the 4 labels). Means over seeds:

| model | AUC bold | AUC italic | AUC serif | AUC handwriting | MIG |
|---|---|---|---|---|---|
| PCA, d = 32 | 0.94 | 1.00 | 0.99 | 0.97 | 0.17 |
| FA + varimax, d = 32 | 0.94 | 1.00 | 0.99 | 0.96 | **0.22** |
| VAE β = 1 | 0.92 | 1.00 | 0.98 | 0.93 | 0.06 |
| VAE β = 4 | 0.92 | 1.00 | 0.98 | 0.95 | 0.11 |
| VAE β = 16 | 0.93 | 1.00 | 0.98 | 0.94 | 0.06 |
| VAE β = 64 | 0.92 | 1.00 | 0.98 | 0.88 | 0.15 |

- **The information is there in every model**: all four labels are linearly
  decodable from z with AUC 0.88–1.00, about as well as from PCA or FA.
- **It is not axis-aligned in the VAE**: MIG stays below the rotated linear
  models at every β. β = 64 brings it up to 0.15 but not to FA's 0.22. So in
  this data set, β alone does not give one-dim-per-attribute codes; a varimax
  rotation of a linear model does that better.
- **Directions still work, and look cleaner than in PCA**: moving a font along
  the attribute vector (mean z of italic fonts − mean z of upright ones, etc.)
  gives clean bold, italic and script letterforms in the VAE; PCA moves the same
  way but with ghosting and double edges, most visibly towards handwriting
  (`figures/q1_directions_vae_z32_b1_s0.png`, `..._b64_s0.png`). The difference
  is the decoder, not the code: PCA can only add images linearly.

### Few-shot generation (Q3, `eval_fewshot.py`)

Test fonts, k letters given, error on the letters that were not given; mean over
5 random letter sets per k, VAE rows also over 3 seeds (± is the std over seeds,
`results/q3_fewshot.csv`, `figures/q3_fewshot.png`, `figures/q3_examples.png`).
"PCA-d" is font-level PCA used as a Bayesian model: the posterior mean of its d
scores given only the observed pixels (prior = explained variance, noise =
PCA's residual variance), then decoded to all 52 letters.

| method | k = 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| mean training font | 0.0235 | 0.0236 | 0.0235 | 0.0235 | 0.0234 | 0.0237 |
| nearest training font (on the given letters) | 0.0196 | 0.0186 | 0.0164 | 0.0158 | 0.0152 | 0.0153 |
| PCA-32 | 0.0146 | 0.0132 | 0.0114 | 0.0107 | 0.0101 | 0.0100 |
| PCA-128 | **0.0137** | **0.0122** | **0.0105** | **0.0098** | **0.0090** | **0.0088** |
| VAE β = 1 | 0.0201 | 0.0163 | 0.0132 | 0.0116 | 0.0106 | 0.0103 |
| VAE β = 16 | 0.0201 | 0.0159 | 0.0132 | 0.0118 | 0.0108 | 0.0107 |
| VAE β = 1, z = 8 | 0.0200 | 0.0163 | 0.0134 | 0.0117 | 0.0107 | 0.0106 |
| VAE β = 1, few-shot training | 0.0150 | 0.0136 | 0.0122 | 0.0116 | 0.0112 | 0.0112 |
| VAE β = 1, no partial training | 0.0536 | 0.0463 | 0.0316 | 0.0213 | 0.0151 | 0.0122 |

Ink IoU gives the same ranking (PCA-128 0.69 → 0.77, VAE β = 1 0.60 → 0.73,
few-shot VAE 0.66 → 0.71, nearest font 0.68 → 0.72).

- **Yes, the alphabet can be generated from a few letters**: from 2 letters on,
  every VAE trained with partial glyph sets beats both the mean font and the
  nearest training font, and the error keeps falling with k.
- **But Bayesian PCA is better on pixel error at every k**, even with the same 32
  numbers. Conditioning a linear-Gaussian model on observed pixels is exact;
  the VAE has to get there through an encoder trained on random subsets.
- **Training on small subsets closes the gap at k = 1** (0.0201 → 0.0150, PCA-32
  0.0146) but costs accuracy at k ≥ 8: one encoder has to serve every k.
- In the pictures (`figures/q3_examples.png`) VAE and PCA-128 look much alike:
  right style, blurry, and both fail on a thin script face, where the nearest
  font is sharp but the wrong style.

### Ablation (`sweep.py --group ablation`)

All at β = 1, seeds 0–2 (`results/ablation.csv`):

| variant | test MSE (all 52) | test MSE, unseen letters from "Hang" | val KL |
|---|---|---|---|
| baseline: z = 32, half of the batches use a random subset k ~ U{1..52} | 0.0100 ± 0.0002 | 0.0134 ± 0.0005 | 87 |
| no partial-glyph training (`--partial 0`) | **0.0097 ± 0.0002** | 0.0385 ± 0.0034 | 89 |
| few-shot training (`--partial 0.9 --k-dist loguniform`) | 0.0110 ± 0.0003 | **0.0120 ± 0.0005** | 72 |
| z = 8 | 0.0102 ± 0.0000 | 0.0134 ± 0.0008 | 43 |
| z = 64 | 0.0100 ± 0.0001 | 0.0135 ± 0.0004 | 123 |

- Partial-glyph training is what makes few-shot work: without it the encoder has
  never seen 4 letters alone and the error on unseen letters triples.
- Training mostly on small subsets helps few-shot further (0.0134 → 0.0120) at a
  small cost when all 52 letters are given.
- The latent size barely matters: z = 8 is almost as good as 32, z = 64 adds
  nothing. Eight numbers already describe most of what distinguishes these fonts.

### Settings for the longer GPU runs (Kaggle / Colab / the RX 6600 XT)

```bash
python train_vae.py --beta 1 --z-dim 32 --seed 0 --epochs 300 --width 32 --batch 16 \
       --kl-warmup 20 --eval-every 10 --device cuda   # or --device dml on Windows/AMD
```

On the RX 6600 XT this is about 5.5 s per epoch (≈ 30 min for 300 epochs); a
Kaggle T4/P100 should be faster. For the sweep, loop over `--beta 0.5 1 2 4 8` ×
`--seed 0 1 2`; the default `--name` (`vae_z32_b<beta>_s<seed>`) keeps the
checkpoints apart. `python vae_figures.py checkpoints/<name>.pt` redraws figures
and numbers for any checkpoint (e.g. one downloaded from Kaggle).

## Report

The written report is `report/main.tex`. After the experiments above:

```bash
python report_figures.py        # figures and tables of the report (about 2 min on CPU)
python make_submission.py       # report PDF + source zip + code zip + slides in submission/
```

`make_submission.py` needs a LaTeX engine: [Tectonic](https://tectonic-typesetting.github.io)
(one executable, fetches the packages it needs) or `latexmk` from TeX Live / MiKTeX.

## Hardware

The baselines run on a laptop CPU in a few minutes. The VAE runs on CPU, on any
CUDA GPU (Kaggle, Colab) or on an AMD/Intel GPU on Windows via DirectML;
`common.get_device()` (and `--device auto`) picks the best one.

DirectML needs torch 2.4.x, so keep it in its own virtual environment (`.venv/`
is git-ignored) and the normal install elsewhere:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch-directml numpy scikit-learn matplotlib pillow fonttools requests
.venv\Scripts\python train_vae.py --device dml ...
```

## Next steps

1. Longer runs (300 epochs) of the best settings (β = 1 and 16, and the few-shot
   training), to see how much the VAE still gains over PCA.
2. A perceptual metric next to MSE (MSE favours blurry averages).
3. A human evaluation of generated fonts.
